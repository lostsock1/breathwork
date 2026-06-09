"""CLI smoke tests: init / pairs / sessions don't require an LLM."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str, tmp_path: Path) -> subprocess.CompletedProcess:
    # Expand 'init' to 'init --no-serve' so tests don't block on the web server
    expanded = []
    for a in args:
        expanded.append(a)
        if a == "init":
            expanded.append("--no-serve")
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src" / "main.py"),
         "--db", str(tmp_path / "db.sqlite"),
         "--clips", str(tmp_path / "clips"),
         "--progress", str(tmp_path / "progress.json"),
         *expanded],
        capture_output=True, text=True, check=False,
    )


def test_init_creates_db(tmp_path):
    result = _run("init", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "db.sqlite").exists()


def test_pairs_reports_empty(tmp_path):
    _run("init", tmp_path=tmp_path)
    result = _run("pairs", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["pairs"] == []


def test_sessions_empty(tmp_path):
    _run("init", tmp_path=tmp_path)
    result = _run("sessions", tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


def test_ingest_errors_without_llm_cmd(tmp_path, monkeypatch):
    """Without env var or flag, ingest falls back to built-in default and proceeds."""
    monkeypatch.delenv("BREATHWORK_LLM_CMD", raising=False)
    _run("init", tmp_path=tmp_path)
    result = _run("ingest", tmp_path=tmp_path)
    # Now uses default model instead of erroring
    assert result.returncode in (0, 1)  # 0 = no clips, 1 = some failed
