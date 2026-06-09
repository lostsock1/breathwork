"""Direct unit tests for the boundary_snap module.

These tests exercise snap() without any LLM transport — pure function
from (sections, joint_boundaries, narrator_cues, duration) to SnapResult.
"""

from __future__ import annotations

import pytest

from boundary_snap import (
    SNAP_DRIFT_TOLERANCE,
    SNAP_SILENT_TOLERANCE,
    SnapResult,
    snap,
)
from domain import (
    SectionType,
    SessionSection,
    ValidationFlag,
    ValidationKind,
)
from joint_boundaries import BoundaryConfidence, JointBoundary
from narrator_cues import CueKind, NarratorCue


# ── Helpers ─────────────────────────────────────────────────────────


def _section(
    index: int,
    section_type: str,
    start: float,
    end: float,
    *,
    round_index: int | None = None,
    intended_duration: float | None = None,
    intended_breath_count: int | None = None,
    confidence: float = 0.9,
) -> SessionSection:
    return SessionSection(
        index=index,
        section_type=section_type,
        round_index=round_index,
        start_time=start,
        end_time=end,
        intended_duration=intended_duration,
        intended_breath_count=intended_breath_count,
        modifiers=[],
        narrative_summary="",
        quoted_cues=[],
        confidence=confidence,
    )


def _high(
    time: float,
    kind: str = CueKind.COUNTDOWN_END_ROUND_OPEN,
    *,
    round_index: int | None = None,
) -> JointBoundary:
    return JointBoundary(
        time=time,
        confidence=BoundaryConfidence.HIGH,
        cue_kinds=(kind,),
        audio_evidence="silence_start",
        raw_text="test",
        round_index=round_index,
    )


def _med(
    time: float,
    kind: str = CueKind.SIGH_OUT,
) -> JointBoundary:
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


def _three_round_sections() -> list[SessionSection]:
    """A standard 3-round Wim Hof-style session (19 sections)."""
    return [
        _section(0, "intro", 0.0, 10.0),
        _section(1, "technique_description", 10.0, 60.0),
        # Round 1
        _section(2, "round_active", 60.0, 110.0, round_index=1),
        _section(3, "round_retention", 110.0, 140.0, round_index=1, intended_duration=30.0),
        _section(4, "round_exhale", 140.0, 150.0, round_index=1),
        _section(5, "round_recovery_breath", 150.0, 160.0, round_index=1),
        # Round 2
        _section(6, "transition", 160.0, 180.0),
        _section(7, "round_active", 180.0, 230.0, round_index=2),
        _section(8, "round_retention", 230.0, 260.0, round_index=2, intended_duration=30.0),
        _section(9, "round_exhale", 260.0, 270.0, round_index=2),
        _section(10, "round_recovery_breath", 270.0, 280.0, round_index=2),
        # Round 3
        _section(11, "transition", 280.0, 300.0),
        _section(12, "round_active", 300.0, 335.0, round_index=3),
        _section(13, "round_retention", 335.0, 365.0, round_index=3, intended_duration=30.0),
        _section(14, "round_exhale", 365.0, 372.0, round_index=3),
        _section(15, "round_recovery_breath", 372.0, 378.0, round_index=3),
        # Closing
        _section(16, "closing", 378.0, 397.5),
    ]


# ── Empty / edge cases ──────────────────────────────────────────────


def test_empty_sections_returns_empty():
    result = snap([], [_high(80.0)], [_cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN)], 100.0)
    assert result.snapped_sections == []
    assert result.validations == []
    assert result.stats["boundaries_snapped_silent"] == 0


def test_no_joint_boundaries_no_snapping():
    sections = _three_round_sections()
    result = snap(sections, [], [], 397.5)
    # No snapping occurs, but no unsupported validations either because
    # there are no boundaries to check against.
    assert result.stats["boundaries_snapped_silent"] == 0
    assert result.stats["boundaries_snapped_with_drift"] == 0
    assert len(result.snapped_sections) == len(sections)


def test_single_section_no_interior_boundaries():
    sections = [_section(0, "intro", 0.0, 100.0)]
    result = snap(sections, [_high(50.0)], [_cue(50.0, CueKind.INTRO_CUE)], 100.0)
    # No interior boundaries to snap (only one section).
    assert result.stats["boundaries_snapped_silent"] == 0
    # The HIGH boundary is unclaimed → missing.
    assert result.stats["missing_boundaries"] == 1


# ── Silent snap ─────────────────────────────────────────────────────


def test_silent_snap_within_tolerance():
    """Boundaries within SNAP_SILENT_TOLERANCE snap with no validation."""
    sections = _three_round_sections()
    # Move section[2] start from 60.0 to 60.1 (0.1s drift)
    sections = list(sections)
    sections[1] = _section(1, "technique_description", 10.0, 60.1)
    sections[2] = _section(2, "round_active", 60.1, 110.0, round_index=1)

    result = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    assert result.snapped_sections[2].start_time == 60.0
    assert result.snapped_sections[1].end_time == 60.0
    drift_validations = [
        v for v in result.validations
        if v.check_kind == ValidationKind.BOUNDARY_NARRATOR_DRIFT
    ]
    assert drift_validations == []
    assert result.stats["boundaries_snapped_silent"] >= 1


def test_silent_snap_exact_match():
    """Boundary already at the joint boundary time — no change."""
    sections = _three_round_sections()
    result = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    assert result.snapped_sections[2].start_time == 60.0
    assert result.stats["boundaries_snapped_silent"] >= 1


# ── Drift snap ──────────────────────────────────────────────────────


def test_drift_snap_emits_validation():
    """Boundaries 0.3s-3s off snap AND emit BOUNDARY_NARRATOR_DRIFT."""
    sections = _three_round_sections()
    sections = list(sections)
    # Move round_active start from 60.0 to 58.0 (2s drift)
    sections[1] = _section(1, "technique_description", 10.0, 58.0)
    sections[2] = _section(2, "round_active", 58.0, 110.0, round_index=1)

    result = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    assert result.snapped_sections[2].start_time == 60.0
    drift_validations = [
        v for v in result.validations
        if v.check_kind == ValidationKind.BOUNDARY_NARRATOR_DRIFT
    ]
    assert len(drift_validations) == 1
    v = drift_validations[0]
    assert v.expected["joint_boundary_time"] == 60.0
    assert abs(v.observed["drift_seconds"]) > 0
    assert result.stats["boundaries_snapped_with_drift"] >= 1


def test_drift_beyond_tolerance_not_snapped():
    """Boundaries beyond SNAP_DRIFT_TOLERANCE are not snapped by the
    regular pass (may be caught by extended pass for HIGH boundaries)."""
    sections = _three_round_sections()
    sections = list(sections)
    # Move round_active start from 60.0 to 50.0 (10s drift — beyond 3s tolerance)
    sections[1] = _section(1, "technique_description", 10.0, 50.0)
    sections[2] = _section(2, "round_active", 50.0, 110.0, round_index=1)

    result = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    # 10s drift is beyond SNAP_DRIFT_TOLERANCE (3s) but within
    # SNAP_EXTENDED_TOLERANCE (25s) for HIGH boundaries with unique candidate.
    # The extended pass should catch this.
    assert result.snapped_sections[2].start_time == 60.0


# ── Missing boundary ────────────────────────────────────────────────


def test_missing_high_boundary_emits_validation():
    """A HIGH joint boundary with no compatible LLM section boundary fires
    BOUNDARY_MISSING."""
    sections = _three_round_sections()
    # CLOSING_CUE only accepts closing sections. Place a HIGH closing cue
    # at 200.0 — no closing section starts near 200.
    bnd = _high(200.0, CueKind.CLOSING_CUE)
    result = snap(sections, [bnd], [_cue(200.0, CueKind.CLOSING_CUE)], 397.5)
    missing = [
        v for v in result.validations
        if v.check_kind == ValidationKind.BOUNDARY_MISSING
    ]
    assert len(missing) == 1
    assert missing[0].expected["joint_boundary_time"] == 200.0
    assert result.stats["missing_boundaries"] == 1


def test_medium_boundary_not_flagged_missing():
    """Only HIGH boundaries fire BOUNDARY_MISSING. MEDIUM unclaimed
    boundaries are silently ignored."""
    sections = _three_round_sections()
    bnd = _med(200.0, CueKind.CLOSING_CUE)
    result = snap(sections, [bnd], [_cue(200.0, CueKind.CLOSING_CUE)], 397.5)
    missing = [
        v for v in result.validations
        if v.check_kind == ValidationKind.BOUNDARY_MISSING
    ]
    assert len(missing) == 0


# ── Unsupported boundary ────────────────────────────────────────────


def test_unsupported_boundary_emits_validation():
    """An LLM boundary with no evidence nearby fires BOUNDARY_UNSUPPORTED."""
    sections = _three_round_sections()
    sections = list(sections)
    # Move a boundary to an unsupported time (no cue nearby).
    sections[6] = _section(6, "transition", 160.0, 199.0)
    sections[7] = _section(7, "round_active", 199.0, 230.0, round_index=2)

    result = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    unsupported = [
        v for v in result.validations
        if v.check_kind == ValidationKind.BOUNDARY_UNSUPPORTED
    ]
    assert len(unsupported) >= 1


# ── Duration mismatch ───────────────────────────────────────────────


def test_duration_mismatch_emits_validation():
    """Section intended_duration differs by >5s from actual → flag."""
    sections = _three_round_sections()
    sections = list(sections)
    # R2 retention: intended=30s, make actual=20s (10s mismatch)
    sections[8] = _section(8, "round_retention", 230.0, 250.0, round_index=2, intended_duration=30.0)
    sections[9] = _section(9, "round_exhale", 250.0, 270.0, round_index=2)

    result = snap(sections, [], [], 397.5)
    mismatches = [
        v for v in result.validations
        if v.check_kind == ValidationKind.NARRATOR_DURATION_VS_AUDIO
    ]
    assert len(mismatches) >= 1
    r2 = [v for v in mismatches if v.expected.get("narrator_stated_duration_seconds") == 30.0]
    assert len(r2) == 1
    assert r2[0].observed["snapped_section_duration_seconds"] == 20.0


def test_duration_match_no_validation():
    """Section intended_duration matches actual → no validation."""
    sections = _three_round_sections()
    # All retentions have intended_duration=30 and actual=30 → no mismatch.
    result = snap(sections, [], [], 397.5)
    mismatches = [
        v for v in result.validations
        if v.check_kind == ValidationKind.NARRATOR_DURATION_VS_AUDIO
    ]
    assert len(mismatches) == 0


# ── Round-number matching ───────────────────────────────────────────


def test_round_number_matching_overrides_distance():
    """Round-number match snaps by round_index, not distance."""
    sections = [
        _section(0, "intro", 0.0, 60.0),
        _section(1, "round_active", 60.0, 100.0, round_index=1),
        _section(2, "transition", 100.0, 220.0),
        _section(3, "round_active", 220.0, 260.0, round_index=2),  # LLM says 220
        _section(4, "transition", 260.0, 340.0),
        _section(5, "round_active", 340.0, 380.0, round_index=3),
        _section(6, "closing", 380.0, 397.5),
    ]
    # Narrator says R2 starts at 180, final at 300 — far from LLM's 220/340.
    joint_bounds = [
        _high(180.0, CueKind.COUNTDOWN_END_ROUND_OPEN, round_index=2),
        _high(300.0, CueKind.COUNTDOWN_END_FINAL_ROUND, round_index=-1),
    ]
    cues = [
        _cue(180.0, CueKind.COUNTDOWN_END_ROUND_OPEN),
        _cue(300.0, CueKind.COUNTDOWN_END_FINAL_ROUND),
    ]
    result = snap(sections, joint_bounds, cues, 397.5)
    round_actives = [s for s in result.snapped_sections if s.section_type == "round_active"]
    assert round_actives[1].start_time == 180.0
    assert round_actives[2].start_time == 300.0


def test_chronological_pairing_fallback():
    """Without round numbers, Nth boundary pairs with Nth round_active."""
    sections = _three_round_sections()
    joint_bounds = [
        _high(t, CueKind.COUNTDOWN_END_ROUND_OPEN)
        for t in (60.0, 180.0, 300.0)
    ]
    cues = [_cue(t, CueKind.COUNTDOWN_END_ROUND_OPEN) for t in (60.0, 180.0, 300.0)]
    result = snap(sections, joint_bounds, cues, 397.5)
    round_actives = [s for s in result.snapped_sections if s.section_type == "round_active"]
    assert round_actives[0].start_time == 60.0
    assert round_actives[1].start_time == 180.0
    assert round_actives[2].start_time == 300.0


# ── Semantic constraints ────────────────────────────────────────────


def test_semantic_constraint_prevents_wrong_snap():
    """A countdown_end_round_open cue should NOT snap to a closing section
    boundary — the semantic constraint prevents it."""
    sections = [
        _section(0, "intro", 0.0, 60.0),
        _section(1, "round_active", 60.0, 100.0, round_index=1),
        _section(2, "closing", 100.0, 200.0),
    ]
    # A countdown cue at 100.0 — only accepts round_active/round_active_double.
    # The boundary at 100.0 is between round_active and closing.
    # The RIGHT-SIDE section is closing — countdown_end_round_open does NOT
    # accept closing. So this should NOT snap.
    result = snap(
        sections,
        [_high(100.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        [_cue(100.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        200.0,
    )
    # The boundary should be flagged as missing (unclaimed HIGH), not snapped.
    assert result.stats["boundaries_snapped_silent"] == 0
    assert result.stats["missing_boundaries"] == 1


def test_sigh_out_accepts_retention():
    """A sigh_out cue accepts round_retention as a later section type."""
    sections = [
        _section(0, "intro", 0.0, 60.0),
        _section(1, "round_active", 60.0, 100.0, round_index=1),
        _section(2, "round_retention", 100.0, 130.0, round_index=1, intended_duration=30.0),
        _section(3, "closing", 130.0, 200.0),
    ]
    result = snap(
        sections,
        [_high(100.0, CueKind.SIGH_OUT)],
        [_cue(100.0, CueKind.SIGH_OUT)],
        200.0,
    )
    # sigh_out accepts round_retention — should snap silently.
    assert result.snapped_sections[2].start_time == 100.0
    assert result.stats["boundaries_snapped_silent"] >= 1


# ── Configurable tolerances ─────────────────────────────────────────


def test_custom_silent_tolerance():
    """Override silent_tolerance to widen the silent zone."""
    sections = _three_round_sections()
    sections = list(sections)
    # 1.0s drift — beyond default 0.3s silent tolerance.
    sections[1] = _section(1, "technique_description", 10.0, 59.0)
    sections[2] = _section(2, "round_active", 59.0, 110.0, round_index=1)

    # With default tolerance: drift validation emitted.
    result_default = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    assert result_default.stats["boundaries_snapped_with_drift"] >= 1

    # With widened tolerance: silent snap, no drift validation.
    result_wide = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
        silent_tolerance=2.0,
    )
    assert result_wide.stats["boundaries_snapped_silent"] >= 1
    drift = [v for v in result_wide.validations if v.check_kind == ValidationKind.BOUNDARY_NARRATOR_DRIFT]
    assert drift == []


# ── Sections share boundaries after snap ────────────────────────────


def test_adjacent_sections_share_boundary():
    """After snapping, adjacent sections share the boundary exactly."""
    sections = _three_round_sections()
    sections = list(sections)
    # Introduce a 2s gap between sections 1 and 2.
    sections[1] = _section(1, "technique_description", 10.0, 58.0)
    sections[2] = _section(2, "round_active", 60.0, 110.0, round_index=1)

    result = snap(
        sections,
        [_high(60.0)],
        [_cue(60.0, CueKind.COUNTDOWN_END_ROUND_OPEN)],
        397.5,
    )
    # After snap, section[1].end == section[2].start == 60.0
    assert result.snapped_sections[1].end_time == result.snapped_sections[2].start_time


# ── SnapResult type ─────────────────────────────────────────────────


def test_snap_result_is_frozen():
    """SnapResult is immutable."""
    result = snap([], [], [], 0.0)
    with pytest.raises(AttributeError):
        result.snapped_sections = []  # type: ignore
