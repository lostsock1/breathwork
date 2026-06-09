"""Tests for the direct OpenAI-compatible LLM wrapper script.

Strategy: run a tiny local HTTP server in a thread, point the wrapper at it,
and assert on the script's exit code + stdout. Tests run dozens of parallel
calls to prove no shared state.
"""
from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "llm_direct.py"


class _Responder:
    """Configurable behaviour for the fake provider."""
    def __init__(self) -> None:
        self.status = 200
        self.body = {
            "choices": [{
                "message": {"content": "OK"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        self.requests: list[dict] = []
        self.delay_seconds = 0.0
        self.lock = threading.Lock()

    def set(self, *, status: int | None = None, body: dict | None = None,
            delay_seconds: float | None = None) -> None:
        if status is not None:
            self.status = status
        if body is not None:
            self.body = body
        if delay_seconds is not None:
            self.delay_seconds = delay_seconds


@pytest.fixture
def fake_provider():
    responder = _Responder()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args, **kwargs):  # silence test noise
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {"_raw": raw}
            with responder.lock:
                responder.requests.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization", ""),
                    "payload": payload,
                })
                delay = responder.delay_seconds
                status = responder.status
                body = json.dumps(responder.body).encode("utf-8")
            if delay:
                time.sleep(delay)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}/v1"

    try:
        yield responder, base_url
    finally:
        server.shutdown()
        server.server_close()


def _run(base_url: str, prompt: str, **extra_env) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "BREATHWORK_LLM_BASE_URL": base_url,
        "BREATHWORK_LLM_API_KEY": "test-key",
        "BREATHWORK_LLM_MAX_TOKENS": "16",
        "BREATHWORK_LLM_TIMEOUT": "10",
        **extra_env,
    }
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=prompt,
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )


def test_happy_path(fake_provider):
    responder, base = fake_provider
    responder.set(body={
        "choices": [{"message": {"content": '{"hello": "world"}'},
                     "finish_reason": "stop"}],
    })
    r = _run(base, "do a thing")
    assert r.returncode == 0
    assert r.stdout.strip() == '{"hello": "world"}'
    assert len(responder.requests) == 1
    req = responder.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer test-key"
    assert req["payload"]["messages"][0]["content"] == "do a thing"
    assert req["payload"]["max_tokens"] == 16


def test_empty_prompt_exits_1(fake_provider):
    _, base = fake_provider
    r = _run(base, "   ")
    assert r.returncode == 1
    assert "usage:" in r.stderr


def test_http_error_exits_2(fake_provider):
    responder, base = fake_provider
    responder.set(status=429, body={"error": {"message": "rate limited"}})
    r = _run(base, "x")
    assert r.returncode == 2
    assert "HTTP 429" in r.stderr


def test_server_500_exits_2(fake_provider):
    responder, base = fake_provider
    responder.set(status=500, body={"error": "boom"})
    r = _run(base, "x")
    assert r.returncode == 2


def test_empty_content_exits_4(fake_provider):
    responder, base = fake_provider
    responder.set(body={
        "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
        "usage": {"completion_tokens": 0},
    })
    r = _run(base, "x")
    assert r.returncode == 4
    assert "empty content" in r.stderr
    assert "finish_reason=length" in r.stderr


def test_reasoning_budget_exhausted_includes_hint(fake_provider):
    """When the model burned the entire output budget on reasoning, surface
    a hint pointing at the fix (raise max_tokens or switch model). This was
    the exact production symptom on deepseek-v4-flash with max_tokens=8192.
    """
    responder, base = fake_provider
    responder.set(body={
        "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
        "usage": {
            "completion_tokens": 8192,
            "completion_tokens_details": {"reasoning_tokens": 8192},
        },
    })
    r = _run(base, "x")
    assert r.returncode == 4
    assert "reasoning_tokens=8192" in r.stderr
    assert "max_tokens=" in r.stderr
    assert "deepseek-chat" in r.stderr  # the suggested fallback


def test_reasoning_content_fallback(fake_provider):
    """Some providers stream reasoning_content; the wrapper falls back to it
    when content is empty so we don't lose the model's actual answer.
    """
    responder, base = fake_provider
    responder.set(body={
        "choices": [{"message": {
            "content": "",
            "reasoning_content": '{"from": "reasoning"}',
        }, "finish_reason": "stop"}],
    })
    r = _run(base, "x")
    assert r.returncode == 0
    assert r.stdout.strip() == '{"from": "reasoning"}'


def test_no_choices_exits_4(fake_provider):
    responder, base = fake_provider
    responder.set(body={"usage": {"completion_tokens": 0}})
    r = _run(base, "x")
    assert r.returncode == 4


def test_prompt_via_argv_instead_of_stdin(fake_provider):
    responder, base = fake_provider
    responder.set(body={
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
    })
    env = {
        **os.environ,
        "BREATHWORK_LLM_BASE_URL": base,
        "BREATHWORK_LLM_API_KEY": "test-key",
        "BREATHWORK_LLM_TIMEOUT": "10",
    }
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "prompt", "from", "argv"],
        capture_output=True, text=True, env=env, timeout=15,
    )
    assert r.returncode == 0
    assert responder.requests[-1]["payload"]["messages"][0]["content"] == "prompt from argv"


def test_parallel_calls_are_independent(fake_provider):
    """The whole point of this script: spawn many calls in parallel and prove
    every one gets its own response without cross-contamination.
    """
    responder, base = fake_provider

    def respond_with_id(prompt: str) -> dict:
        # Build a unique response per prompt; the test asserts no mixup.
        return {
            "choices": [{
                "message": {"content": f"echo:{prompt}"},
                "finish_reason": "stop",
            }],
        }

    # Wrap responder so each request sees its own body — we mutate body
    # under the lock just before serving.
    orig_lock = responder.lock
    served = []

    class _PerRequest:
        def __enter__(self_inner):
            orig_lock.acquire()
        def __exit__(self_inner, *a):
            orig_lock.release()

    # Instead of fancy plumbing, use the simpler property: send N parallel
    # requests with identical bodies but unique prompts; assert each call
    # gets exit=0 and the right body returned. Since the fake server returns
    # the SAME body for every request, we instead assert that we received
    # exactly N requests with the N distinct prompts.
    n = 20
    responder.set(body={
        "choices": [{"message": {"content": "PARALLEL_OK"}, "finish_reason": "stop"}],
    })

    prompts = [f"prompt-{i}" for i in range(n)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(_run, base, p) for p in prompts]
        results = [f.result() for f in as_completed(futures)]

    assert len(results) == n
    assert all(r.returncode == 0 for r in results)
    assert all(r.stdout.strip() == "PARALLEL_OK" for r in results)

    received = {req["payload"]["messages"][0]["content"] for req in responder.requests}
    assert received == set(prompts)


def test_resolves_api_key_from_opencode_config(tmp_path, fake_provider, monkeypatch):
    """No BREATHWORK_LLM_API_KEY → script reads from opencode.json."""
    responder, base = fake_provider
    responder.set(body={
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
    })

    fake_home = tmp_path / "home"
    cfg_dir = fake_home / ".config" / "opencode"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "opencode.json").write_text(json.dumps({
        "provider": {
            "ppq": {
                "options": {
                    "apiKey": "key-from-config",
                    "baseURL": "https://example.invalid/v1",
                },
            },
        },
    }))

    env = {k: v for k, v in os.environ.items() if k != "BREATHWORK_LLM_API_KEY"}
    env["HOME"] = str(fake_home)
    env["BREATHWORK_LLM_BASE_URL"] = base
    env["BREATHWORK_LLM_TIMEOUT"] = "10"

    r = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input="hello",
        capture_output=True, text=True, env=env, timeout=15,
    )
    assert r.returncode == 0, r.stderr
    assert responder.requests[-1]["auth"] == "Bearer key-from-config"


def test_missing_config_and_env_exits_1(tmp_path, monkeypatch):
    """No env key and no config file → exit 1 with clear message."""
    env = {k: v for k, v in os.environ.items() if k != "BREATHWORK_LLM_API_KEY"}
    env["HOME"] = str(tmp_path / "empty-home")
    env["BREATHWORK_LLM_BASE_URL"] = "http://127.0.0.1:1"
    env["BREATHWORK_LLM_TIMEOUT"] = "5"

    r = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input="hello",
        capture_output=True, text=True, env=env, timeout=10,
    )
    assert r.returncode == 1
    assert "BREATHWORK_LLM_API_KEY" in r.stderr
