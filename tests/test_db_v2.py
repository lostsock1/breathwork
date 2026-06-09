"""DB v2 schema round-trip tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import example_analysis_json

from db import BreathworkDatabase
from domain import (
    AudioCycle,
    AudioPhase,
    AudioValidation,
    AudioWindowFeature,
    FilePair,
    PairStatus,
    PhaseRhythm,
    RhythmAnalysis,
    RoundRhythm,
    SessionRhythmMetrics,
    ValidationFlag,
    ValidationKind,
)
from llm_analyst import LLMAnalyst
from llm_transport import InMemoryTransport


def _pair(tmp_path: Path) -> FilePair:
    audio = tmp_path / "x.mp3"
    vtt = tmp_path / "x.vtt"
    audio.write_bytes(b"\x00\x01")
    vtt.write_text("WEBVTT\n")
    from domain import sha256_file
    return FilePair(
        basename="x",
        audio_path=audio,
        vtt_path=vtt,
        audio_hash=sha256_file(audio),
        vtt_hash=sha256_file(vtt),
    )


def test_schema_init(tmp_path):
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()
    counts = db.counts()
    assert counts["techniques"] > 10
    assert counts["sessions"] == 0
    db.close()


def test_session_round_trip(tmp_path):
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()

    pair = _pair(tmp_path)
    file_pair_id = db.upsert_file_pair(
        pair, PairStatus.PARSED, audio_duration_seconds=397.5
    )

    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="test-model")
    analysis = analyst.analyze("vtt", 397.5)
    session_id = db.replace_session(file_pair_id, pair.basename, analysis)

    session = db.get_session(session_id)
    assert session["technique_family"] == "wim_hof_style"
    assert session["intended_rounds"] == 3
    assert session["basename"] == "x"
    assert session["llm_model"] == "test-model"
    assert session["llm_prompt_hash"]
    assert session["llm_confidence"] == analysis.confidence

    posture = json.loads(session["posture_cues_json"])
    assert "comfortable seated position" in posture

    sections = db.list_sections(session_id)
    assert len(sections) == 19
    assert sections[0]["section_type"] == "intro"

    round_pattern = db.list_round_pattern(session_id)
    assert len(round_pattern) == 5
    bh = next(p for p in round_pattern if p["phase"] == "bottom_hold")
    assert bh["duration_seconds"] == 30.0

    terms = db.list_session_terms(session_id)
    assert any(t["term"] == "breath retention" for t in terms)
    db.close()


def test_session_replace_clears_children(tmp_path):
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()

    pair = _pair(tmp_path)
    file_pair_id = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration_seconds=100.0)

    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="m1")
    analysis = analyst.analyze("vtt", 100.0)

    session_id_1 = db.replace_session(file_pair_id, pair.basename, analysis)
    initial_sections = len(db.list_sections(session_id_1))
    assert initial_sections > 0

    # Re-run with a fresh analyst (different model_label) — should replace cleanly.
    analyst2 = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="m2")
    analysis2 = analyst2.analyze("vtt", 100.0)
    session_id_2 = db.replace_session(file_pair_id, pair.basename, analysis2)

    assert session_id_2 != session_id_1
    assert len(db.list_sections(session_id_2)) == initial_sections
    # Old session sections gone.
    assert db.list_sections(session_id_1) == []
    db.close()


def test_audio_features_and_cycles_storage(tmp_path):
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()

    pair = _pair(tmp_path)
    file_pair_id = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration_seconds=10.0)

    features = [
        AudioWindowFeature(
            window_start=0.0, window_end=0.1,
            rms_energy=0.05, peak_energy=0.07,
            zero_crossing_rate=0.1, spectral_centroid=500.0,
            is_silence=False,
        ),
        AudioWindowFeature(
            window_start=0.1, window_end=0.2,
            rms_energy=0.001, peak_energy=0.002,
            zero_crossing_rate=0.05, spectral_centroid=200.0,
            is_silence=True,
        ),
    ]
    db.replace_audio_features(file_pair_id, features)

    cycles = [AudioCycle(
        round_index=0,
        phases=[
            AudioPhase(phase="inhale", start_time=0.0, end_time=1.0,
                       mean_energy=0.05, mean_zcr=0.1, spectral_centroid=500.0,
                       energy_direction="rising"),
            AudioPhase(phase="exhale", start_time=1.0, end_time=2.0,
                       mean_energy=0.04, mean_zcr=0.1, spectral_centroid=400.0,
                       energy_direction="falling"),
        ],
        total_duration=2.0, tempo_bpm=30.0, confidence=0.9, evidence={},
    )]
    db.replace_audio_cycles(file_pair_id, cycles)

    stored = db.list_audio_cycles(file_pair_id)
    assert len(stored) == 2
    assert stored[0]["phase"] == "inhale"
    assert stored[1]["phase"] == "exhale"
    db.close()


def test_validations_storage(tmp_path):
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()

    pair = _pair(tmp_path)
    file_pair_id = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration_seconds=100.0)

    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="test")
    analysis = analyst.analyze("vtt", 100.0)
    session_id = db.replace_session(file_pair_id, pair.basename, analysis)

    validations = [
        AudioValidation(
            section_index=3,
            check_kind=ValidationKind.RETENTION_DURATION,
            expected={"duration_seconds": 30.0},
            observed={"longest_quiet_span_seconds": 29.5},
            match_score=0.97,
            flags=[ValidationFlag.MATCH],
        ),
    ]
    db.replace_validations(session_id, validations)

    stored = db.list_validations(session_id)
    assert len(stored) == 1
    assert stored[0]["check_kind"] == "retention_duration"
    assert json.loads(stored[0]["flags_json"]) == ["match"]
    db.close()


def test_rhythm_storage(tmp_path):
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()

    pair = _pair(tmp_path)
    file_pair_id = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration_seconds=400.0)
    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="test")
    analysis = analyst.analyze("vtt", 400.0)
    session_id = db.replace_session(file_pair_id, pair.basename, analysis)

    rhythm = RhythmAnalysis(
        session_id=session_id,
        phase_rhythms=[
            PhaseRhythm(phase="inhale", intended_duration=0.0, actual_duration=1.2),
        ],
        round_rhythms=[
            RoundRhythm(round_index=1, active_duration=50.0, retention_duration=30.0,
                        recovery_duration=10.0, breath_count_observed=30,
                        breath_count_intended=None, active_bpm=36.0),
        ],
        session_metrics=SessionRhythmMetrics(
            overall_bpm=20.0, round_count=3, round_durations=[90.0, 92.0, 88.0],
            round_consistency=2.5, acceleration="steady",
            phase_ratio="~30:30:0", intended_total_duration=180.0, actual_total_duration=270.0,
        ),
        section_breakdown={"round_active": {"count": 3, "total_duration_s": 150.0}},
        confidence_score=0.85,
        evidence={"section_count": 19},
    )
    db.upsert_rhythm_analysis(rhythm)

    stored = db.get_rhythm_analysis(session_id)
    assert stored is not None
    assert stored["confidence_score"] == 0.85
    assert stored["session_metrics"]["round_count"] == 3
    assert stored["round_rhythms"][0]["active_bpm"] == 36.0
    db.close()


def test_upsert_file_pair_returns_correct_id_after_unrelated_inserts(tmp_path):
    """Regression: upsert_file_pair used to return cur.lastrowid, which on the
    ON CONFLICT DO UPDATE branch is the connection's last INSERT rowid — that
    leaks across statements (e.g. a sessions insert), so the second persist
    returns a foreign rowid and replace_session hits FOREIGN KEY constraint
    failed.

    This test models the production sequence: two distinct pairs, persist the
    first one (which inserts a session row), then re-upsert the second pair
    and confirm the returned id still matches.
    """
    db = BreathworkDatabase(tmp_path / "test.sqlite")
    db.init_schema()
    db.init_default_techniques()
    from domain import sha256_file

    def make_pair(name: str) -> FilePair:
        audio = tmp_path / f"{name}.mp3"
        vtt = tmp_path / f"{name}.vtt"
        audio.write_bytes(name.encode())  # unique content → unique hash
        vtt.write_text(f"WEBVTT\n{name}")
        return FilePair(
            basename=name,
            audio_path=audio,
            vtt_path=vtt,
            audio_hash=sha256_file(audio),
            vtt_hash=sha256_file(vtt),
        )

    pair_a = make_pair("alpha")
    pair_b = make_pair("beta")
    id_a = db.upsert_file_pair(pair_a, PairStatus.PARSED, audio_duration_seconds=100.0)
    id_b = db.upsert_file_pair(pair_b, PairStatus.PARSED, audio_duration_seconds=200.0)
    assert id_a != id_b

    # Persist a session for pair A — this advances the connection's
    # sqlite3_last_insert_rowid() into the sessions table.
    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="t")
    analysis = analyst.analyze("vtt", 100.0)
    db.replace_session(id_a, pair_a.basename, analysis)

    # Now re-upsert pair B (UPDATE branch fires) and verify the returned id
    # is pair B's real file_pairs.id, NOT the previous sessions.id.
    returned_id_b = db.upsert_file_pair(
        pair_b, PairStatus.PARSED, audio_duration_seconds=200.0
    )
    assert returned_id_b == id_b, (
        f"upsert returned stale lastrowid {returned_id_b}, expected {id_b}"
    )

    # And the downstream insert must succeed (this is what was crashing in prod).
    db.replace_session(returned_id_b, pair_b.basename, analysis)
    db.close()
