"""Tests for the LLM analyst's post-LLM snap-to-joint-boundary pass."""

from __future__ import annotations

from conftest import example_analysis_json

from domain import ValidationFlag, ValidationKind
from joint_boundaries import BoundaryConfidence, JointBoundary
from llm_analyst import LLMAnalyst
from llm_transport import InMemoryTransport
from narrator_cues import CueKind, NarratorCue


def _high(time: float, kind: str = CueKind.COUNTDOWN_END_ROUND_OPEN) -> JointBoundary:
    return JointBoundary(
        time=time,
        confidence=BoundaryConfidence.HIGH,
        cue_kinds=(kind,),
        audio_evidence="silence_start",
        raw_text="test",
    )


def _med(time: float, kind: str = CueKind.SIGH_OUT) -> JointBoundary:
    return JointBoundary(
        time=time,
        confidence=BoundaryConfidence.MEDIUM,
        cue_kinds=(kind,),
        audio_evidence=None,
        raw_text="test",
    )


def _cue(time: float, kind: str) -> NarratorCue:
    return NarratorCue(
        time=time, kind=kind, raw_text="test", word_span=(0, 1), confidence=1.0,
    )


# ── Silent snap ────────────────────────────────────────────────────


def test_boundary_within_silent_tolerance_snaps_silently():
    """Boundaries within SNAP_SILENT_TOLERANCE (0.3s) snap with no
    validation emitted."""
    raw = example_analysis_json()
    # Tweak round 1's section start to be 0.1s off from 80.0
    raw["sections"][2]["start_time"] = 80.1
    raw["sections"][1]["end_time"] = 80.1

    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")

    result = analyst.analyze_full(
        "vtt", 397.5,
        joint_boundaries=[_high(80.0)],
        narrator_cues=[_cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
    )
    assert result.analysis.sections[2].start_time == 80.0
    assert result.analysis.sections[1].end_time == 80.0
    drift_validations = [
        v for v in result.boundary_validations
        if v.check_kind == ValidationKind.BOUNDARY_NARRATOR_DRIFT
    ]
    assert drift_validations == []
    assert result.snap_stats["boundaries_snapped_silent"] >= 1


# ── Drift snap (with validation) ──────────────────────────────────


def test_boundary_drift_emits_validation():
    """Boundaries 0.3s-3s off from a HIGH joint boundary snap AND emit
    a BOUNDARY_NARRATOR_DRIFT validation."""
    raw = example_analysis_json()
    # Force round 1's start to 64.72 (the actual drift seen in session 6)
    raw["sections"][2]["start_time"] = 64.72  # 15s before 80.0
    raw["sections"][1]["end_time"] = 64.72

    # Add an intermediate section type so the drift is within tolerance.
    # Use a HIGH joint boundary at 67.0 to test the 3s-tolerance edge.
    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")

    result = analyst.analyze_full(
        "vtt", 397.5,
        joint_boundaries=[_high(67.0)],
        narrator_cues=[_cue(67.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
    )
    # The 2.28s drift (64.72 -> 67.0) is within SNAP_DRIFT_TOLERANCE
    drift_validations = [
        v for v in result.boundary_validations
        if v.check_kind == ValidationKind.BOUNDARY_NARRATOR_DRIFT
    ]
    assert len(drift_validations) == 1
    v = drift_validations[0]
    assert v.expected["joint_boundary_time"] == 67.0
    assert abs(v.observed["llm_boundary_time"] - 64.72) < 0.01
    assert ValidationFlag.MISMATCH in v.flags or ValidationFlag.MARGINAL in v.flags
    assert result.analysis.sections[2].start_time == 67.0


# ── Missing boundary ──────────────────────────────────────────────


def test_missing_high_boundary_emits_validation():
    """A HIGH joint boundary with no semantically-compatible LLM section
    boundary nearby fires BOUNDARY_MISSING."""
    raw = example_analysis_json()
    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")

    # CLOSING_CUE accepts only later-type CLOSING. The example has closing
    # starting at 378.0, so a HIGH closing-cue at 200.0 is semantically
    # unmatchable to any LLM boundary (no closing section starts near 200).
    bnd = JointBoundary(
        time=200.0,
        confidence=BoundaryConfidence.HIGH,
        cue_kinds=(CueKind.CLOSING_CUE,),
        audio_evidence="speech_start",
        raw_text="test",
    )
    result = analyst.analyze_full(
        "vtt", 397.5,
        joint_boundaries=[bnd],
        narrator_cues=[_cue(200.0, CueKind.CLOSING_CUE)],
    )
    missing = [
        v for v in result.boundary_validations
        if v.check_kind == ValidationKind.BOUNDARY_MISSING
    ]
    assert len(missing) == 1
    assert missing[0].expected["joint_boundary_time"] == 200.0


# ── Unsupported boundary ──────────────────────────────────────────


def test_unsupported_boundary_with_no_evidence_emits_validation():
    """An LLM boundary with no narrator cue or joint boundary nearby fires
    BOUNDARY_UNSUPPORTED."""
    raw = example_analysis_json()
    # Move one boundary to an unsupported time.
    raw["sections"][7]["start_time"] = 199.0  # boundary at 199 — no cue nearby
    raw["sections"][6]["end_time"] = 199.0

    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")

    # No joint boundaries or cues anywhere near 199
    result = analyst.analyze_full(
        "vtt", 397.5,
        joint_boundaries=[_high(80.0)],
        narrator_cues=[_cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
    )
    unsupported = [
        v for v in result.boundary_validations
        if v.check_kind == ValidationKind.BOUNDARY_UNSUPPORTED
    ]
    assert len(unsupported) >= 1


# ── Duration mismatch ─────────────────────────────────────────────


def test_narrator_duration_vs_audio_mismatch():
    """When a section's intended_duration (narrator) differs by >5s from
    the snapped section duration, emit NARRATOR_DURATION_VS_AUDIO."""
    raw = example_analysis_json()
    # Round 1 retention is at sections[3], intended_duration=30, actual is
    # 110.6→148.3 = 37.7s. Make it agree with narrator (no mismatch).
    raw["sections"][3]["end_time"] = 140.6  # 30s exactly
    raw["sections"][4]["start_time"] = 140.6

    # Round 2 retention sections[9] (intended_duration=30), actual is
    # 230→262 = 32s. Tighten to 23s to force a mismatch.
    raw["sections"][9]["end_time"] = 253.0   # 23s
    raw["sections"][10]["start_time"] = 253.0

    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze_full("vtt", 397.5)

    mismatches = [
        v for v in result.boundary_validations
        if v.check_kind == ValidationKind.NARRATOR_DURATION_VS_AUDIO
    ]
    assert len(mismatches) >= 1
    # The R2 retention should show ~23s observed vs 30s expected
    r2 = [v for v in mismatches if v.expected.get("narrator_stated_duration_seconds") == 30.0]
    assert len(r2) >= 1


# ── Round-number matching ──────────────────────────────────────


def _minimal_session(sections: list[dict]) -> dict:
    """Build a minimal LLM response with the given sections."""
    return {
        "technique_family": "wim_hof_style",
        "technique_name": "test", "canonical_notation": "",
        "intent": "energizing", "intended_rounds": 3,
        "intended_round_pattern": [],
        "sections": sections,
        "posture_cues": [], "safety_notes": [], "contraindications": [],
        "closing_message": "", "terms_used": [],
        "confidence": 0.9, "confidence_rationale": "",
    }


def test_round_starts_force_snap_by_round_number_at_any_distance():
    """A COUNTDOWN_END_ROUND_OPEN joint boundary unambiguously names the
    start of round_active N. Match by round number, not distance —
    the LLM's placement of round_active N is irrelevant when the
    narrator has explicitly named the boundary.
    """
    # LLM puts R2 and R3 round_active starts 20-40s past where the
    # narrator's countdown actually ends.
    raw = _minimal_session([
        {"index": 0, "section_type": "intro", "round_index": None,
         "start_time": 0.0, "end_time": 60.0, "confidence": 1.0},
        {"index": 1, "section_type": "round_active", "round_index": 1,
         "start_time": 60.0, "end_time": 100.0, "confidence": 1.0},
        {"index": 2, "section_type": "transition", "round_index": None,
         "start_time": 100.0, "end_time": 220.0, "confidence": 1.0},
        {"index": 3, "section_type": "round_active", "round_index": 2,
         "start_time": 220.0, "end_time": 260.0, "confidence": 1.0},  # 40s late
        {"index": 4, "section_type": "transition", "round_index": None,
         "start_time": 260.0, "end_time": 340.0, "confidence": 1.0},
        {"index": 5, "section_type": "round_active", "round_index": 3,
         "start_time": 340.0, "end_time": 380.0, "confidence": 1.0},  # 40s late
        {"index": 6, "section_type": "closing", "round_index": None,
         "start_time": 380.0, "end_time": 397.5, "confidence": 1.0},
    ])
    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")

    joint_bounds = [
        JointBoundary(
            time=180.0, confidence=BoundaryConfidence.HIGH,
            cue_kinds=(CueKind.COUNTDOWN_END_ROUND_OPEN,),
            audio_evidence="speech_end", raw_text="round 2", round_index=2,
        ),
        JointBoundary(
            time=300.0, confidence=BoundaryConfidence.HIGH,
            cue_kinds=(CueKind.COUNTDOWN_END_FINAL_ROUND,),
            audio_evidence="speech_end", raw_text="final round", round_index=-1,
        ),
    ]
    result = analyst.analyze_full(
        "vtt", 397.5,
        joint_boundaries=joint_bounds,
        narrator_cues=[
            _cue(180.0, CueKind.COUNTDOWN_END_ROUND_OPEN),
            _cue(300.0, CueKind.COUNTDOWN_END_FINAL_ROUND),
        ],
    )
    round_actives = [s for s in result.analysis.sections if s.section_type == "round_active"]
    assert round_actives[1].start_time == 180.0, (
        f"R2 should force-snap to 180.0 by round_index, got {round_actives[1].start_time}"
    )
    assert round_actives[2].start_time == 300.0, (
        f"R3 should force-snap to 300.0 by round_index (final), got {round_actives[2].start_time}"
    )


def test_round_open_pairs_in_chronological_order():
    """The Nth round_open joint boundary pairs with the Nth round_active."""
    raw = example_analysis_json()
    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")

    # Three round-open boundaries, no final-round signal.
    joint_bounds = [
        JointBoundary(
            time=t,
            confidence=BoundaryConfidence.HIGH,
            cue_kinds=(CueKind.COUNTDOWN_END_ROUND_OPEN,),
            audio_evidence="speech_end",
            raw_text=f"round at {t}",
        )
        for t in (60.0, 180.0, 305.0)
    ]
    cues = [_cue(t, CueKind.COUNTDOWN_END_ROUND_OPEN) for t in (60.0, 180.0, 305.0)]
    result = analyst.analyze_full(
        "vtt", 397.5,
        joint_boundaries=joint_bounds,
        narrator_cues=cues,
    )
    round_actives = [s for s in result.analysis.sections if s.section_type == "round_active"]
    assert round_actives[0].start_time == 60.0
    assert round_actives[1].start_time == 180.0
    assert round_actives[2].start_time == 305.0


# ── Backwards-compat: analyze() without evidence still works ─────


def test_analyze_without_evidence_still_works():
    """When called without cues/boundaries, analyze() runs its own
    deterministic extraction from the (empty) VTT and produces a result."""
    transport = InMemoryTransport(example_analysis_json())
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nhello\n", 397.5)
    assert result.technique_family == "wim_hof_style"
    assert len(result.sections) > 0
