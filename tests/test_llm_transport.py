"""SubprocessTransport happy-path + JSON extraction edge cases."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from llm_transport import (
    InMemoryTransport,
    SubprocessTransport,
    TransportEmptyOutputError,
    TransportError,
    TransportExitError,
    TransportNotFoundError,
    TransportParseError,
    TransportTimeoutError,
    _check_opencode_safety,
    _parse_json_blob,
    _repair_truncated,
    _scan_first_object,
    _strip_fences,
    transport_from_args,
)


def test_in_memory_transport_returns_canned_response():
    canned = {"hello": "world"}
    t = InMemoryTransport(canned)
    assert t.call("anything") == canned
    assert t.last_prompt == "anything"


def test_in_memory_transport_accepts_callable():
    t = InMemoryTransport(lambda prompt: {"echo": prompt[:5]})
    assert t.call("HELLO WORLD") == {"echo": "HELLO"}


def test_parse_clean_json():
    assert _parse_json_blob('{"a": 1}') == {"a": 1}


def test_parse_fenced_json():
    text = '```json\n{"a": 1, "b": [2,3]}\n```'
    assert _parse_json_blob(text) == {"a": 1, "b": [2, 3]}


def test_parse_loose_json_with_prose():
    text = 'Here is the analysis:\n{"a": 1}\nThanks!'
    assert _parse_json_blob(text) == {"a": 1}


def test_empty_output_raises_specific_subclass():
    with pytest.raises(TransportEmptyOutputError):
        _parse_json_blob("   ")


def test_no_json_at_all_raises_parse_error():
    with pytest.raises(TransportParseError):
        _parse_json_blob("just prose, no braces")


def test_parse_unclosed_fence():
    """Fence opened but never closed (truncation mid-output)."""
    text = '```json\n{"a": 1, "b": [2, 3]}\n'
    assert _parse_json_blob(text) == {"a": 1, "b": [2, 3]}


def test_parse_object_with_trailing_prose():
    """A complete object followed by extra prose still parses."""
    text = '{"a": 1}\nFollowed by an apology I should not have written.'
    assert _parse_json_blob(text) == {"a": 1}


def test_parse_trailing_comma_repaired():
    text = '{"a": 1, "b": [2, 3,], }'
    assert _parse_json_blob(text) == {"a": 1, "b": [2, 3]}


def test_parse_truncated_mid_array():
    """Cut off after a complete inner value — repair closes brackets."""
    text = '{"a": 1, "items": [{"x": 1}, {"x": 2}'
    assert _parse_json_blob(text) == {"a": 1, "items": [{"x": 1}, {"x": 2}]}


def test_parse_truncated_mid_string():
    """Cut off inside a string — repair closes the string and the object."""
    text = '{"a": 1, "note": "the quick brown'
    out = _parse_json_blob(text)
    assert out["a"] == 1
    assert out["note"].startswith("the quick brown")


def test_parse_truncated_mid_string_inside_fence():
    """The original Issue 2 shape: fenced + truncated mid-string value."""
    text = (
        "```json\n"
        '{"technique_family": "freeform",\n'
        ' "audio_anchors": {"method": "energy"},\n'
        ' "canonical_notation": "[Active(3P)~329s|Hold(IN)~105s + ['
    )
    out = _parse_json_blob(text)
    assert out["technique_family"] == "freeform"
    assert out["audio_anchors"] == {"method": "energy"}
    assert out["canonical_notation"].startswith("[Active(3P)")


def test_parse_object_after_thinking_block():
    """Some models prepend a free-form thinking/reasoning section."""
    text = (
        "Thinking through this...\n"
        "The session is 25 minutes long.\n"
        '{"answer": 42}'
    )
    assert _parse_json_blob(text) == {"answer": 42}


def test_strip_fences_handles_language_tag_and_unclosed():
    assert _strip_fences("```json\n{}\n```") == "{}"
    assert _strip_fences("```yaml\n{}\n```") == "{}"
    assert _strip_fences("```\n{}\n") == "{}"  # unclosed
    assert _strip_fences("no fence here") == "no fence here"


def test_scan_first_object_complete():
    text = 'prose {"a": 1, "b": {"c": 2}} more prose'
    start, end, complete = _scan_first_object(text)
    assert complete is True
    assert text[start:end] == '{"a": 1, "b": {"c": 2}}'


def test_scan_first_object_handles_braces_inside_strings():
    """A ``}`` inside a string must not close the object."""
    text = '{"a": "this has } and { in it", "b": 2}'
    start, end, complete = _scan_first_object(text)
    assert complete is True
    assert text[start:end] == text


def test_scan_first_object_truncated():
    text = '{"a": 1, "b": ['
    start, end, complete = _scan_first_object(text)
    assert complete is False
    assert start == 0


def test_repair_truncated_handles_escaped_quote_at_cut():
    """A backslash-escaped quote inside the unterminated string must not be
    treated as a closing quote.
    """
    text = '{"note": "she said \\"hi'
    out = _parse_json_blob(text)
    assert out["note"].startswith('she said')


def test_repair_truncated_returns_none_without_braces():
    assert _repair_truncated("nothing here") is None


def test_transport_from_args_uses_flag():
    t = transport_from_args("echo {}")
    assert isinstance(t, SubprocessTransport)
    assert t.command == ["echo", "{}"]


def test_transport_from_args_uses_env(monkeypatch):
    monkeypatch.setenv("BREATHWORK_LLM_CMD", "echo {}")
    t = transport_from_args(None)
    assert t.command == ["echo", "{}"]


def test_transport_from_args_errors_without_config(monkeypatch):
    monkeypatch.delenv("BREATHWORK_LLM_CMD", raising=False)
    with pytest.raises(TransportError):
        transport_from_args(None)


def test_subprocess_transport_with_echo_script():
    """End-to-end subprocess call: a tiny Python script that echoes a JSON object."""
    canned = {"technique_family": "wim_hof_style", "sections": []}
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(
            "import sys, json\n"
            "sys.stdin.read()\n"
            f"sys.stdout.write(json.dumps({canned!r}))\n"
        )
        script = f.name

    try:
        t = SubprocessTransport([sys.executable, script], timeout_seconds=30)
        assert t.call("any prompt") == canned
    finally:
        os.unlink(script)


def test_subprocess_transport_nonzero_exit_raises():
    t = SubprocessTransport(
        [sys.executable, "-c", "import sys; sys.exit(1)"],
        timeout_seconds=10, max_retries=0,
    )
    with pytest.raises(TransportExitError):
        t.call("prompt")


def test_subprocess_transport_command_not_found():
    t = SubprocessTransport(["this_command_does_not_exist_xyz_123"], timeout_seconds=10)
    with pytest.raises(TransportNotFoundError):
        t.call("prompt")


def _write_stateful_script(tmp_path, body: str) -> str:
    """Write a python script that uses a counter file to vary its output
    across runs, simulating a flaky LLM. ``body`` may reference ``attempt``
    (zero-indexed) and is appended flush-left.
    """
    script = tmp_path / "flaky.py"
    counter = tmp_path / "counter"
    counter.write_text("0")
    header = (
        "import os, sys, json\n"
        f"p = {str(counter)!r}\n"
        "n = int(open(p).read())\n"
        "open(p, 'w').write(str(n + 1))\n"
        "sys.stdin.read()\n"
        "attempt = n\n"
    )
    script.write_text(header + textwrap.dedent(body).strip() + "\n")
    return str(script)


def test_subprocess_retries_on_empty_stdout(tmp_path):
    """First call returns empty stdout (exit 0), second returns valid JSON."""
    script = _write_stateful_script(tmp_path, body=textwrap.dedent("""
        if attempt == 0:
            sys.exit(0)  # empty stdout, exit 0 — transient
        else:
            sys.stdout.write(json.dumps({"ok": True, "attempt": attempt}))
    """).strip())
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=2, retry_delay=0.0,
    )
    assert t.call("prompt") == {"ok": True, "attempt": 1}


def test_subprocess_does_not_retry_parse_error(tmp_path):
    """Parse failures are deterministic — same prompt would parse-fail again
    so retrying just wastes tokens. The transport must give up immediately.
    """
    script = _write_stateful_script(tmp_path, body=textwrap.dedent("""
        sys.stdout.write("not json at all")
    """).strip())
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=5, retry_delay=0.0,
    )
    with pytest.raises(TransportParseError):
        t.call("prompt")
    # Counter should be exactly 1 — no retries.
    counter = Path(script).parent / "counter"
    assert counter.read_text() == "1"


def test_subprocess_does_not_retry_exit_error(tmp_path):
    """Non-zero exit usually means a permanent prompt issue, not a hiccup."""
    script = _write_stateful_script(tmp_path, body=textwrap.dedent("""
        sys.exit(7)
    """).strip())
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=5, retry_delay=0.0,
    )
    with pytest.raises(TransportExitError):
        t.call("prompt")
    counter = Path(script).parent / "counter"
    assert counter.read_text() == "1"


def test_subprocess_retries_exhausted_raises_last_error(tmp_path):
    script = _write_stateful_script(tmp_path, body=textwrap.dedent("""
        sys.exit(0)  # always empty stdout
    """).strip())
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=2, retry_delay=0.0,
    )
    with pytest.raises(TransportEmptyOutputError):
        t.call("prompt")
    counter = Path(script).parent / "counter"
    assert counter.read_text() == "3"  # 1 initial + 2 retries


def test_subprocess_writes_failure_log(tmp_path):
    """On failure, the full prompt + stdout + stderr lands in failure_log_dir."""
    script = _write_stateful_script(tmp_path, body=textwrap.dedent("""
        sys.stdout.write("BAD STDOUT")
        sys.stderr.write("BAD STDERR")
        sys.exit(0)  # parse will fail
    """).strip())
    log_dir = tmp_path / "failures"
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=0, retry_delay=0.0,
        failure_log_dir=log_dir,
    )
    prompt = "this is the prompt body — SECRET MARKER"
    with pytest.raises(TransportParseError) as ei:
        t.call(prompt)

    logs = list(log_dir.iterdir())
    assert len(logs) == 1
    body = logs[0].read_text()
    assert "SECRET MARKER" in body
    assert "BAD STDOUT" in body
    assert "BAD STDERR" in body
    assert "TransportParseError" in body
    # Error message must point to the log file.
    assert str(logs[0]) in str(ei.value)


def test_subprocess_writes_failure_log_for_nonzero_exit(tmp_path):
    script = _write_stateful_script(tmp_path, body=textwrap.dedent("""
        sys.stderr.write("real error here")
        sys.exit(42)
    """).strip())
    log_dir = tmp_path / "failures"
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=0, failure_log_dir=log_dir,
    )
    with pytest.raises(TransportExitError):
        t.call("p")
    logs = list(log_dir.iterdir())
    assert len(logs) == 1
    assert "real error here" in logs[0].read_text()


def test_check_opencode_safety_warns_without_pure_or_agent():
    """An ``opencode run`` command without --pure or --agent is risky if the
    user has a tool-using default agent. The helper should flag it.
    """
    assert _check_opencode_safety(["opencode", "run", "-m", "x"]) is not None


def test_check_opencode_safety_silent_with_pure():
    assert _check_opencode_safety(["opencode", "run", "--pure", "-m", "x"]) is None


def test_check_opencode_safety_silent_with_agent():
    assert _check_opencode_safety(["opencode", "run", "--agent", "build", "-m", "x"]) is None


def test_check_opencode_safety_ignores_non_opencode():
    assert _check_opencode_safety(["claude", "-p"]) is None
    assert _check_opencode_safety(["ollama", "run", "llama3"]) is None


def test_failure_log_dir_optional(tmp_path):
    """No failure_log_dir → no logs, no errors raised by the logging itself."""
    script = _write_stateful_script(tmp_path, body='sys.exit(1)')
    t = SubprocessTransport(
        [sys.executable, script], timeout_seconds=10,
        max_retries=0,  # no failure_log_dir
    )
    with pytest.raises(TransportExitError):
        t.call("p")
