"""LLM transport abstraction.

The pipeline is LLM-agnostic: callers shell out to any command that takes a
prompt on stdin (or as a positional argument) and emits a JSON object on
stdout. This works with:

  - opencode run -m <model>
  - claude -p
  - gemini-cli
  - ollama run <model>
  - any custom wrapper script

Configuration:
  - CLI flag: --llm-cmd "opencode run -m claude-opus-4-7"
  - Env var:  BREATHWORK_LLM_CMD="opencode run -m claude-opus-4-7"

For tests, pass an InMemoryTransport directly.

Robustness:
  - JSON extraction handles fenced output (closed or unclosed), prose before
    or after the object, trailing commas, and mid-output truncation.
  - Transient failures (empty stdout, timeout) are retried with exponential
    backoff.
  - On any failure, the full prompt + stdout + stderr is written to
    ``failure_log_dir`` (when configured) so post-mortem doesn't require a
    code change to re-run.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

log = logging.getLogger(__name__)


# ── Errors ──────────────────────────────────────────────────────────


class TransportError(RuntimeError):
    """Base class for any LLM transport failure."""


class TransportNotFoundError(TransportError):
    """The configured LLM command is not on PATH."""


class TransportExitError(TransportError):
    """The LLM subprocess exited non-zero."""


class TransportTimeoutError(TransportError):
    """The LLM subprocess did not finish before timeout."""


class TransportEmptyOutputError(TransportError):
    """The LLM subprocess exited 0 but wrote nothing to stdout."""


class TransportParseError(TransportError):
    """The LLM stdout was not parseable as a JSON object after all repairs."""


# Errors that are usually transient and worth retrying.
#
# TransportParseError is included because the failure mode we hit in
# production was the model occasionally emitting non-ASCII glyphs mid-value
# (e.g. Hebrew characters where a number should be). The corruption is
# stochastic: the same prompt parses cleanly on a re-roll. Retrying costs
# a re-tokenization but salvages otherwise-dead clips.
_RETRYABLE = (TransportEmptyOutputError, TransportTimeoutError, TransportParseError)


# ── Protocol ────────────────────────────────────────────────────────


class LLMTransport(Protocol):
    """Anything callable as transport.call(prompt: str) -> dict[str, Any]."""

    def call(self, prompt: str) -> dict[str, Any]: ...


# ── Subprocess transport ────────────────────────────────────────────


class SubprocessTransport:
    """Run a shell command and parse JSON from stdout.

    Two prompt delivery modes:

      ``"stdin"`` (default)
        Pipe the prompt to stdin. Works with ``claude -p``, ``ollama run``,
        and any command that reads its prompt from stdin.

      ``"arg"``
        Append the prompt as the last positional argument. Required for
        ``opencode run`` which takes its message as ``opencode run [message..]``
        and does **not** read stdin.

    Transient failures (empty stdout, timeout) are retried up to
    ``max_retries`` times with exponential backoff (``retry_delay * 2**n``).
    Non-zero exits and parse failures are not retried — they almost always
    repeat with the same prompt.

    When ``failure_log_dir`` is set, every failure writes one log file with
    the command, prompt, stdout, stderr, and error message — the path is
    appended to the raised exception so the user can jump straight to it.
    """

    def __init__(
        self,
        command: list[str] | str,
        *,
        timeout_seconds: int = 600,
        env: dict[str, str] | None = None,
        model_label: str = "",
        prompt_mode: str = "stdin",
        max_retries: int = 2,
        retry_delay: float = 1.0,
        failure_log_dir: str | Path | None = None,
    ) -> None:
        if isinstance(command, str):
            command = shlex.split(command)
        if not command:
            raise ValueError("SubprocessTransport command is empty")
        if prompt_mode not in ("stdin", "arg"):
            raise ValueError(f"prompt_mode must be 'stdin' or 'arg', got {prompt_mode!r}")
        self.command = command
        self.timeout_seconds = timeout_seconds
        self.env = env
        self.model_label = model_label or " ".join(command)
        self.prompt_mode = prompt_mode
        self.max_retries = max(0, max_retries)
        self.retry_delay = max(0.0, retry_delay)
        self.failure_log_dir = Path(failure_log_dir) if failure_log_dir else None

    def call(self, prompt: str) -> dict[str, Any]:
        last_exc: TransportError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._call_once(prompt, attempt=attempt)
            except _RETRYABLE as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                delay = self.retry_delay * (2 ** attempt)
                log.warning(
                    "LLM transient failure (attempt %d/%d, retrying in %.1fs): %s",
                    attempt + 1, self.max_retries + 1, delay, type(exc).__name__,
                )
                time.sleep(delay)
        assert last_exc is not None  # unreachable
        raise last_exc

    def _call_once(self, prompt: str, *, attempt: int) -> dict[str, Any]:
        cmd = list(self.command)
        stdin_input: str | None = None
        if self.prompt_mode == "arg":
            cmd.append(prompt)
        else:
            stdin_input = prompt

        run_env = {**os.environ, **(self.env or {})} if self.env else None

        try:
            result = subprocess.run(
                cmd,
                input=stdin_input,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
                env=run_env,
            )
        except FileNotFoundError as exc:
            raise TransportNotFoundError(
                f"LLM command not found: {self.command[0]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise self._fail(
                TransportTimeoutError,
                f"LLM command timed out after {self.timeout_seconds}s "
                f"(attempt {attempt + 1}): {' '.join(self.command)}",
                prompt=prompt,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                attempt=attempt,
            ) from exc

        if result.returncode != 0:
            raise self._fail(
                TransportExitError,
                f"LLM command exited {result.returncode} (attempt {attempt + 1})\n"
                f"cmd: {' '.join(self.command)}\n"
                f"stderr: {result.stderr.strip()[:500]}",
                prompt=prompt,
                stdout=result.stdout,
                stderr=result.stderr,
                attempt=attempt,
            )

        try:
            return _parse_json_blob(result.stdout)
        except (TransportEmptyOutputError, TransportParseError) as exc:
            raise self._fail(
                type(exc),
                str(exc),
                prompt=prompt,
                stdout=result.stdout,
                stderr=result.stderr,
                attempt=attempt,
            ) from exc

    def _fail(
        self,
        exc_cls: type[TransportError],
        message: str,
        *,
        prompt: str,
        stdout: str | bytes,
        stderr: str | bytes,
        attempt: int,
    ) -> TransportError:
        """Build the exception with an appended forensic log path (if any)."""
        log_path = self._dump_failure(
            prompt=prompt,
            stdout=_as_text(stdout),
            stderr=_as_text(stderr),
            message=message,
            error_cls=exc_cls.__name__,
            attempt=attempt,
        )
        if log_path is not None:
            message = f"{message}\n(failure log: {log_path})"
        return exc_cls(message)

    def _dump_failure(
        self,
        *,
        prompt: str,
        stdout: str,
        stderr: str,
        message: str,
        error_cls: str,
        attempt: int,
    ) -> Path | None:
        if self.failure_log_dir is None:
            return None
        try:
            self.failure_log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            seq = uuid.uuid4().hex[:8]
            path = self.failure_log_dir / f"{ts}-{seq}.log"
            with path.open("w", encoding="utf-8") as f:
                f.write(f"# LLM failure log\n")
                f.write(f"# time:     {ts}\n")
                f.write(f"# attempt:  {attempt + 1} of {self.max_retries + 1}\n")
                f.write(f"# error:    {error_cls}\n")
                f.write(f"# model:    {self.model_label}\n")
                f.write(f"# cmd:      {' '.join(self.command)}\n")
                f.write(f"# prompt_mode: {self.prompt_mode}\n")
                f.write(f"\n─── error ───\n{message}\n")
                f.write(f"\n─── prompt ({len(prompt)} bytes) ───\n{prompt}\n")
                f.write(f"\n─── stdout ({len(stdout)} bytes) ───\n{stdout}\n")
                f.write(f"\n─── stderr ({len(stderr)} bytes) ───\n{stderr}\n")
            return path
        except OSError as exc:
            log.warning("Could not write failure log to %s: %s", self.failure_log_dir, exc)
            return None


def _as_text(s: str | bytes) -> str:
    if isinstance(s, bytes):
        return s.decode("utf-8", errors="replace")
    return s


# ── In-memory transport for tests ───────────────────────────────────


class InMemoryTransport:
    """Test transport: returns a canned response (callable or dict)."""

    def __init__(
        self,
        response: dict[str, Any] | Callable[[str], dict[str, Any]],
        model_label: str = "in-memory",
    ) -> None:
        self._response = response
        self.model_label = model_label
        self.last_prompt: str | None = None

    def call(self, prompt: str) -> dict[str, Any]:
        self.last_prompt = prompt
        if callable(self._response):
            return self._response(prompt)
        return self._response


# ── Factory ─────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_LLM_CMD = f"python3 {_PROJECT_ROOT / 'scripts' / 'llm_direct.py'}"


def _detect_prompt_mode(command: list[str]) -> str:
    """Auto-detect prompt delivery mode from the command.

    ``opencode run`` takes its message as a positional argument and does not
    read stdin, so it needs ``"arg"`` mode.  Everything else defaults to
    ``"stdin"``.
    """
    if command and os.path.basename(command[0]).startswith("opencode"):
        return "arg"
    return "stdin"


def _check_opencode_safety(command: list[str]) -> str | None:
    """Return a warning if an ``opencode run`` command is missing ``--pure``.

    Without ``--pure``, the user's default agent (any non-``build`` agent in
    ``~/.config/opencode/opencode.json``) executes its tool plugins. In
    non-interactive ``opencode run``, any tool guarded by an ``ask``
    permission hangs forever — the symptom we hit in production was empty
    stdout after several minutes per call.

    Returns ``None`` if the command looks safe, otherwise a warning string.
    """
    if not command or os.path.basename(command[0]) != "opencode":
        return None
    if "run" not in command:
        return None
    if "--pure" in command or "--agent" in command:
        return None
    return (
        "opencode invocation is missing both --pure and --agent. "
        "If a non-completion agent is set as opencode's default_agent, "
        "calls may hang or return empty stdout. "
        "Add '--pure' to bypass plugin execution, or '--agent build'."
    )


def transport_from_args(
    llm_cmd: str | None = None,
    *,
    env_var: str = "BREATHWORK_LLM_CMD",
    timeout_seconds: int = 600,
    use_default: bool = False,
    prompt_mode: str | None = None,
    max_retries: int = 2,
    retry_delay: float = 1.0,
    failure_log_dir: str | Path | None = None,
) -> SubprocessTransport:
    """Resolve a transport from CLI flag, env var, or built-in default.

    With ``use_default=True``, falls back to a built-in command instead of
    raising — intended for web-initiated workflows where the env var may
    not be set.

    ``prompt_mode`` controls how the prompt is delivered: ``"stdin"`` pipes
    the prompt to stdin, ``"arg"`` appends it as a positional argument.
    When ``None`` (default), the mode is auto-detected from the command
    (``opencode`` → ``"arg"``, everything else → ``"stdin"``).

    ``failure_log_dir``, when set, is the directory where per-failure forensic
    logs are written (prompt + stdout + stderr + error).
    """
    cmd = llm_cmd or os.environ.get(env_var)
    if not cmd and use_default:
        cmd = _DEFAULT_LLM_CMD
    if not cmd:
        raise TransportError(
            f"No LLM command configured. Pass --llm-cmd or set {env_var}.\n"
            f"Example: --llm-cmd 'opencode run -m claude-opus-4-7'"
        )
    parsed_cmd = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    if prompt_mode is None:
        prompt_mode = _detect_prompt_mode(parsed_cmd)
    warning = _check_opencode_safety(parsed_cmd)
    if warning:
        log.warning(warning)
    return SubprocessTransport(
        parsed_cmd,
        timeout_seconds=timeout_seconds,
        model_label=cmd,
        prompt_mode=prompt_mode,
        max_retries=max_retries,
        retry_delay=retry_delay,
        failure_log_dir=failure_log_dir,
    )


# ── JSON extraction ─────────────────────────────────────────────────
#
# Strategy: produce a small list of candidate strings, try to parse each
# (with a trailing-comma repair pass), and return the first that yields a
# dict.  Candidates are:
#
#   1. The original output, stripped of whitespace.
#   2. The same, with markdown ```...``` fences removed (closed or unclosed).
#   3. For each of the above: the first complete {...} object located by a
#      bracket-balance scanner (tolerant of prose around the JSON).
#   4. For each of the above: a truncation-repaired variant that closes any
#      unterminated string and unbalanced brackets at the cut point.
#
# This means an LLM response can have prose before/after, be wrapped in
# fences (even ones missing their close), or be cut off mid-object, and we
# still surface the object whenever a meaningful repair exists.

_FENCE_RE = re.compile(
    r"\A\s*```(?:[A-Za-z0-9_+\-]*)\s*\n(?P<body>.*?)(?:\n\s*```|\Z)",
    re.DOTALL,
)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _strip_fences(text: str) -> str:
    """Remove a leading ``` fence (closed or unclosed). Returns text unchanged
    if no fence is present at the start.
    """
    m = _FENCE_RE.match(text)
    if not m:
        return text
    return m.group("body").strip()


def _scan_first_object(text: str) -> tuple[int, int, bool]:
    """Bracket-balance scan from the first ``{``.

    Returns ``(start, end, complete)``:
      * ``start``: index of opening ``{`` (-1 if none).
      * ``end``: exclusive end index — the position one past the matching
        ``}`` if ``complete``, else ``len(text)`` (truncated).
      * ``complete``: True if the object closed cleanly before EOF.
    """
    start = text.find("{")
    if start < 0:
        return (-1, -1, False)

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if in_string:
            if c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return (start, i + 1, True)
    return (start, len(text), False)


def _repair_truncated(text: str) -> str | None:
    """Best-effort repair for text that was cut off mid-JSON.

    Walks from the first ``{`` tracking bracket stack and string state, then
    at EOF:
      * closes an unterminated string with ``"``;
      * drops a dangling trailing comma;
      * closes all open brackets in LIFO order.

    Returns the repaired string, or ``None`` if there is no ``{`` to anchor.
    The caller still has to run :func:`json.loads` on the result — repair
    can fix the structure but not, e.g., a string truncated mid-escape
    sequence.
    """
    start = text.find("{")
    if start < 0:
        return None

    body = text[start:]
    stack: list[str] = []
    in_string = False
    escape = False
    for c in body:
        if escape:
            escape = False
            continue
        if in_string:
            if c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c == "{":
            stack.append("}")
        elif c == "[":
            stack.append("]")
        elif c == "}":
            if stack and stack[-1] == "}":
                stack.pop()
        elif c == "]":
            if stack and stack[-1] == "]":
                stack.pop()

    repair = body
    if in_string:
        repair += '"'
    repair = repair.rstrip()
    if repair.endswith(","):
        repair = repair[:-1].rstrip()
    while stack:
        repair += stack.pop()
    return repair


def _try_loads(candidate: str) -> dict[str, Any] | None:
    """Try ``json.loads`` directly; if that fails, retry after stripping
    trailing commas before ``}`` / ``]`` (a common LLM tic). Returns the
    parsed dict, or ``None`` if neither attempt produced a dict.
    """
    if not candidate:
        return None
    attempts = [candidate]
    repaired = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if repaired != candidate:
        attempts.append(repaired)
    for attempt in attempts:
        try:
            obj = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _parse_json_blob(text: str) -> dict[str, Any]:
    """Extract the first JSON object from ``text``.

    Handles:
      * clean JSON,
      * fenced JSON (closed or unclosed fence),
      * JSON surrounded by prose,
      * trailing commas before ``}`` or ``]``,
      * mid-object truncation (closes unterminated string + brackets).

    Raises:
      :class:`TransportEmptyOutputError` if the stdout was blank.
      :class:`TransportParseError` if no repair produced a parseable object.
    """
    stripped = text.strip()
    if not stripped:
        raise TransportEmptyOutputError("LLM command returned empty stdout")

    # Build candidate variants. Each candidate is a string the JSON parser
    # will be invoked on. We dedupe in the order we add them.
    bases: list[str] = []
    for base in (stripped, _strip_fences(stripped)):
        if base and base not in bases:
            bases.append(base)

    candidates: list[str] = []
    for base in bases:
        candidates.append(base)
        start, end, complete = _scan_first_object(base)
        if complete and (slice_ := base[start:end]) not in candidates:
            candidates.append(slice_)
        repaired = _repair_truncated(base)
        if repaired and repaired not in candidates:
            candidates.append(repaired)

    for candidate in candidates:
        obj = _try_loads(candidate)
        if obj is not None:
            return obj

    raise TransportParseError(
        f"LLM output is not parseable as JSON.\nhead: {stripped[:400]}"
    )
