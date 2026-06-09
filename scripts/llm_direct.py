#!/usr/bin/env python3
"""Direct OpenAI-compatible chat-completion CLI for breathwork ingest.

Reads a prompt from stdin (or argv tail), sends it to an OpenAI-compatible
``/chat/completions`` endpoint, prints the assistant's text content to
stdout. Designed to be invoked from ``BREATHWORK_LLM_CMD`` exactly like
``opencode run`` or ``claude -p`` — same contract: prompt in, JSON out, exit
0 on success.

Why this exists
---------------
``opencode run`` wraps every call in the user's default agent + MCP startup
+ a session SQLite DB. Under parallel ingest this produces empty stdout for
large prompts because the agent's system prompt makes the model emit
tool-use messages with no extractable text. Bypassing opencode removes all
that. Every invocation is a single fresh HTTPS request — no shared state,
no agents, perfectly parallel-safe.

Configuration (env vars, with sensible fallbacks)
-------------------------------------------------
- ``BREATHWORK_LLM_BASE_URL`` — defaults to ``https://api.ppq.ai/v1``.
- ``BREATHWORK_LLM_API_KEY`` — if unset, read from
  ``~/.config/opencode/opencode.json`` ``provider.<provider>.options.apiKey``.
- ``BREATHWORK_LLM_PROVIDER`` — which opencode provider block to read the
  key from. Defaults to ``ppq``.
- ``BREATHWORK_LLM_MODEL`` — defaults to ``deepseek/deepseek-v4-flash``.
- ``BREATHWORK_LLM_TIMEOUT`` — request timeout in seconds (default 600).
- ``BREATHWORK_LLM_TEMPERATURE`` — float (default 0.2).
- ``BREATHWORK_LLM_MAX_TOKENS`` — int (default 8192). The breathwork JSON
  output for a long session can run several thousand tokens.
- ``BREATHWORK_LLM_DEBUG`` — if set, print the response envelope to stderr.

Exit codes
----------
- 0: success, JSON object printed to stdout.
- 1: bad usage / config (no API key, etc.).
- 2: HTTP error from the provider (4xx, 5xx).
- 3: network error / timeout.
- 4: provider response has no extractable text content.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


_DEFAULT_BASE_URL = "https://api.ppq.ai/v1"
_DEFAULT_MODEL = "deepseek/deepseek-v4-flash"
_DEFAULT_PROVIDER = "ppq"
_DEFAULT_TIMEOUT_SECONDS = 600
_DEFAULT_TEMPERATURE = 0.2
# 32k is generous enough for reasoning models (deepseek-v4-flash, o1-style)
# that spend several thousand tokens on hidden chain-of-thought before
# producing content. For non-reasoning models the budget is unused.
_DEFAULT_MAX_TOKENS = 32768
_OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"


def _resolve_api_key() -> str:
    """Read the API key from env or from opencode.json."""
    key = os.environ.get("BREATHWORK_LLM_API_KEY")
    if key:
        return key
    provider = os.environ.get("BREATHWORK_LLM_PROVIDER", _DEFAULT_PROVIDER)
    if not _OPENCODE_CONFIG.exists():
        raise SystemExit(
            "BREATHWORK_LLM_API_KEY is unset and no opencode config "
            f"found at {_OPENCODE_CONFIG} to read the key from."
        )
    try:
        cfg = json.loads(_OPENCODE_CONFIG.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot parse {_OPENCODE_CONFIG}: {exc}")
    try:
        return cfg["provider"][provider]["options"]["apiKey"]
    except KeyError:
        raise SystemExit(
            f"Provider {provider!r} not found (or missing options.apiKey) "
            f"in {_OPENCODE_CONFIG}. Set BREATHWORK_LLM_API_KEY directly."
        )


def _read_prompt(argv: list[str]) -> str:
    """Prompt comes from argv if present, else stdin."""
    if len(argv) > 1:
        return " ".join(argv[1:])
    return sys.stdin.read()


def call(
    prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_seconds: int,
    temperature: float,
    max_tokens: int,
) -> str:
    """Send the prompt, return the assistant's text content.

    Raises ``RuntimeError`` for network/HTTP errors. Raises ``ValueError`` if
    the provider response has no extractable text content (so the caller can
    distinguish "API failed" from "API returned, but model produced nothing
    usable").
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    # OpenAI-compatible "force JSON" constraint. When the provider supports
    # it, the model is constrained to emit valid JSON — eliminates the random
    # unicode-corruption-mid-value glitch we saw on deepseek-v4-flash. Off
    # by default for providers that 400 on unknown fields; enable via env.
    if os.environ.get("BREATHWORK_LLM_JSON_MODE", "1") == "1":
        body["response_format"] = {"type": "json_object"}
    payload = json.dumps(body).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        # Read the body for diagnostics — providers usually return JSON errors.
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
        except Exception:
            pass
        raise RuntimeError(
            f"HTTP {exc.code} from {url}: {exc.reason}\n{detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error to {url}: {exc.reason}") from exc

    try:
        data = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Provider returned non-JSON ({len(body_bytes)} bytes): "
            f"{body_bytes[:200]!r}"
        ) from exc

    if os.environ.get("BREATHWORK_LLM_DEBUG"):
        usage = data.get("usage", {})
        finish = (data.get("choices", [{}])[0] or {}).get("finish_reason")
        print(
            f"[llm_direct] usage={usage} finish_reason={finish}",
            file=sys.stderr,
        )

    choices = data.get("choices") or []
    if not choices:
        raise ValueError(
            f"Provider response has no choices: {json.dumps(data)[:400]}"
        )
    message = (choices[0] or {}).get("message", {})
    content = message.get("content")
    if not content:
        # Some providers stream reasoning + content separately. Fall back
        # to reasoning if content is empty.
        content = message.get("reasoning_content") or ""
    if not content.strip():
        finish = choices[0].get("finish_reason", "?")
        usage = data.get("usage", {}) or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        completion = usage.get("completion_tokens", 0)
        hint = ""
        if finish == "length" and reasoning and reasoning >= completion * 0.9:
            hint = (
                f"\nhint: reasoning_tokens={reasoning} consumed the entire "
                f"max_tokens={max_tokens} budget — model produced no visible "
                f"content. Raise BREATHWORK_LLM_MAX_TOKENS, or switch to a "
                f"non-reasoning model (e.g. deepseek/deepseek-chat)."
            )
        raise ValueError(
            f"Provider returned empty content "
            f"(finish_reason={finish}, usage={usage}){hint}"
        )
    return content


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    prompt = _read_prompt(argv).strip()
    if not prompt:
        print("usage: llm_direct.py [PROMPT...]  (or pipe prompt to stdin)",
              file=sys.stderr)
        return 1

    try:
        api_key = _resolve_api_key()
    except SystemExit as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    base_url = os.environ.get("BREATHWORK_LLM_BASE_URL", _DEFAULT_BASE_URL)
    model = os.environ.get("BREATHWORK_LLM_MODEL", _DEFAULT_MODEL)
    timeout = int(os.environ.get("BREATHWORK_LLM_TIMEOUT", _DEFAULT_TIMEOUT_SECONDS))
    temperature = float(os.environ.get("BREATHWORK_LLM_TEMPERATURE", _DEFAULT_TEMPERATURE))
    max_tokens = int(os.environ.get("BREATHWORK_LLM_MAX_TOKENS", _DEFAULT_MAX_TOKENS))

    try:
        content = call(
            prompt,
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "HTTP" in str(exc) else 3
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4

    sys.stdout.write(content)
    if not content.endswith("\n"):
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
