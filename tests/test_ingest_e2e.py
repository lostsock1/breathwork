"""End-to-end ingest: real audio + in-memory LLM transport, full DB persistence."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from conftest import example_analysis_json

from audio import AudioAnalyzer
from db import BreathworkDatabase
from ingest import Ingestor
from llm_transport import InMemoryTransport


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg/ffprobe not installed")
def test_full_pipeline_on_example_clip(tmp_path):
    """Run end-to-end against the bundled example clip with a canned LLM response."""
    src_clips = Path(__file__).resolve().parents[1] / "clips"
    mp3 = src_clips / "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).mp3"
    vtt = src_clips / "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).vtt"
    if not (mp3.exists() and vtt.exists()):
        pytest.skip("example clip not available")

    # Copy into a tmp clips dir so we don't pollute the real one with progress.json.
    clips = tmp_path / "clips"
    clips.mkdir()
    shutil.copy(mp3, clips / mp3.name)
    shutil.copy(vtt, clips / vtt.name)

    db = BreathworkDatabase(tmp_path / "db.sqlite")
    db.init_schema()
    db.init_default_techniques()

    transport = InMemoryTransport(example_analysis_json(), model_label="canned")
    ingestor = Ingestor(db, clips, tmp_path / "progress.json", transport)
    result = ingestor.ingest()

    assert result["processed"] == 1, result
    assert result["failed"] == 0

    sessions = db.list_sessions()
    assert len(sessions) == 1
    session = sessions[0]
    assert session["technique_family"] == "wim_hof_style"
    assert session["intended_rounds"] == 3
    assert session["llm_model"] == "canned"

    sections = db.list_sections(session["id"])
    # Sections are sequential and gap-free.
    for prev, nxt in zip(sections, sections[1:]):
        assert prev["end_time"] == nxt["start_time"], (
            f"gap between {prev['sort_order']} and {nxt['sort_order']}"
        )

    # Retention sections each have an intended_duration of 30s.
    retentions = [s for s in sections if s["section_type"] == "round_retention"]
    assert len(retentions) == 3
    for r in retentions:
        assert r["intended_duration"] == 30.0

    # At least one audio validation per retention section.
    validations = db.list_validations(session["id"])
    retention_validations = [
        v for v in validations if v["check_kind"] == "retention_duration"
    ]
    assert len(retention_validations) >= 3

    # Rhythm analysis populated.
    rhythm = db.get_rhythm_analysis(session["id"])
    assert rhythm is not None
    assert rhythm["session_metrics"]["round_count"] == 3

    # Terms auto-populated as pending.
    pending = db.pending_terms()
    pending_terms = {p["term"] for p in pending}
    assert "active breath" in pending_terms
    assert "breath retention" in pending_terms

    db.close()


def test_pipeline_skips_unchanged_pair(tmp_path):
    """Second run of ingest should skip the pair (no new LLM call)."""
    if not _has_ffmpeg():
        pytest.skip("ffmpeg not available")

    src_clips = Path(__file__).resolve().parents[1] / "clips"
    mp3 = src_clips / "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).mp3"
    vtt = src_clips / "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).vtt"
    if not (mp3.exists() and vtt.exists()):
        pytest.skip("example clip not available")

    clips = tmp_path / "clips"
    clips.mkdir()
    shutil.copy(mp3, clips / mp3.name)
    shutil.copy(vtt, clips / vtt.name)

    db = BreathworkDatabase(tmp_path / "db.sqlite")
    db.init_schema()
    db.init_default_techniques()

    # Count calls to the transport.
    call_count = {"n": 0}

    def counting_transport(prompt: str) -> dict:
        call_count["n"] += 1
        return example_analysis_json()

    transport = InMemoryTransport(counting_transport, model_label="canned")
    ingestor = Ingestor(db, clips, tmp_path / "progress.json", transport)

    r1 = ingestor.ingest()
    assert r1["processed"] == 1
    assert call_count["n"] == 1

    # Re-run: should skip.
    transport2 = InMemoryTransport(counting_transport, model_label="canned")
    ingestor2 = Ingestor(db, clips, tmp_path / "progress.json", transport2)
    r2 = ingestor2.ingest()
    assert r2["skipped"] == 1, r2
    assert r2["processed"] == 0
    assert call_count["n"] == 1  # no second LLM call

    db.close()
