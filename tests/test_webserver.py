"""Integration test: webserver routes against an in-memory DB.

Spins up the ThreadingHTTPServer in a background thread, hits the routes
with urllib, asserts shape + audio Range support.
"""

from __future__ import annotations

import json
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from conftest import example_analysis_json

from db import BreathworkDatabase
from domain import FilePair, PairStatus, sha256_file
from llm_analyst import LLMAnalyst
from llm_transport import InMemoryTransport
from webserver import ViewerRepository, make_server


def _seed_db(tmp_path: Path) -> tuple[Path, int, int, Path]:
    """Create a DB with one session + minimal audio file. Returns (db_path,
    session_id, file_pair_id, audio_path)."""
    audio = tmp_path / "fake.mp3"
    audio.write_bytes(b"\x00" * 8192)  # 8KB stand-in for Range tests
    vtt = tmp_path / "fake.vtt"
    vtt.write_text("WEBVTT\n")

    pair = FilePair(
        basename="fake",
        audio_path=audio,
        vtt_path=vtt,
        audio_hash=sha256_file(audio),
        vtt_hash=sha256_file(vtt),
    )

    db_path = tmp_path / "test.sqlite"
    db = BreathworkDatabase(db_path)
    db.init_schema()
    db.init_default_techniques()
    file_pair_id = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration_seconds=397.5)

    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="test")
    analysis = analyst.analyze("vtt", 397.5)
    session_id = db.replace_session(file_pair_id, pair.basename, analysis)
    db.close()
    return db_path, session_id, file_pair_id, audio


def _pick_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def server(tmp_path):
    db_path, session_id, file_pair_id, audio_path = _seed_db(tmp_path)
    repo = ViewerRepository(db_path)
    port = _pick_port()
    srv = make_server(repo, host="127.0.0.1", port=port)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    # Give it a moment to bind.
    time.sleep(0.05)
    yield (f"http://127.0.0.1:{port}", session_id, file_pair_id, audio_path)
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=2)


def _get(url: str, headers: dict | None = None) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.status, dict(exc.headers), exc.read()


def test_index_serves_html(server):
    base, *_ = server
    status, headers, body = _get(f"{base}/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"<title>Breathwork</title>" in body


def test_static_asset_serves_css(server):
    base, *_ = server
    status, headers, body = _get(f"{base}/static/style.css")
    assert status == 200
    assert headers["Content-Type"].startswith("text/css")
    assert b":root" in body


def test_sessions_list(server):
    base, session_id, *_ = server
    status, _, body = _get(f"{base}/api/sessions")
    assert status == 200
    payload = json.loads(body)
    assert len(payload) == 1
    assert payload[0]["id"] == session_id
    assert payload[0]["technique_family"] == "wim_hof_style"


def test_session_bundle_includes_sections_and_rhythm(server):
    base, session_id, *_ = server
    status, _, body = _get(f"{base}/api/session/{session_id}")
    assert status == 200
    payload = json.loads(body)
    assert payload["session"]["technique_family"] == "wim_hof_style"
    assert isinstance(payload["sections"], list)
    assert len(payload["sections"]) >= 18
    assert isinstance(payload["sections"][0]["modifiers"], list)
    assert isinstance(payload["round_pattern"], list)
    assert isinstance(payload["validations"], list)
    assert isinstance(payload["terms"], list)
    # JSON columns round-trip + raw _json key was removed.
    assert "comfortable seated position" in payload["session"]["posture_cues"]
    assert "posture_cues_json" not in payload["session"]


def test_session_not_found(server):
    base, *_ = server
    status, _, body = _get(f"{base}/api/session/9999")
    assert status == 404


def test_waveform_returns_empty_array_without_features(server):
    base, session_id, *_ = server
    status, _, body = _get(f"{base}/api/session/{session_id}/waveform?buckets=100")
    assert status == 200
    payload = json.loads(body)
    assert payload["buckets"] == 0 or len(payload["rms"]) == payload["buckets"]


def test_audio_full_response(server):
    base, _, file_pair_id, _ = server
    status, headers, body = _get(f"{base}/api/audio/{file_pair_id}")
    assert status == 200
    assert headers["Content-Type"] == "audio/mpeg"
    assert headers["Accept-Ranges"] == "bytes"
    assert int(headers["Content-Length"]) == 8192
    assert len(body) == 8192


def test_audio_range_response(server):
    base, _, file_pair_id, _ = server
    status, headers, body = _get(
        f"{base}/api/audio/{file_pair_id}",
        headers={"Range": "bytes=1024-2047"},
    )
    assert status == 206
    assert headers["Content-Range"] == "bytes 1024-2047/8192"
    assert int(headers["Content-Length"]) == 1024
    assert len(body) == 1024


def test_audio_range_open_ended(server):
    base, _, file_pair_id, _ = server
    status, headers, body = _get(
        f"{base}/api/audio/{file_pair_id}",
        headers={"Range": "bytes=4096-"},
    )
    assert status == 206
    assert headers["Content-Range"] == "bytes 4096-8191/8192"
    assert len(body) == 4096


def test_audio_range_invalid(server):
    base, _, file_pair_id, _ = server
    status, headers, _ = _get(
        f"{base}/api/audio/{file_pair_id}",
        headers={"Range": "bytes=99999-100000"},
    )
    assert status == 416
    assert headers["Content-Range"] == "bytes */8192"


def test_audio_not_found(server):
    base, *_ = server
    status, _, _ = _get(f"{base}/api/audio/9999")
    assert status == 404
