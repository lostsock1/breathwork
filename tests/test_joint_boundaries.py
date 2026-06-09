"""Tests for narrator-cue + audio-anchor reconciliation."""

from __future__ import annotations

from audio_anchors import AudioAnchors
from joint_boundaries import (
    BoundaryConfidence,
    JointBoundary,
    format_boundaries_for_prompt,
    reconcile,
)
from narrator_cues import CueKind, NarratorCue


def _cue(time: float, kind: str, **kw) -> NarratorCue:
    return NarratorCue(
        time=time,
        kind=kind,
        raw_text=kw.get("raw_text", ""),
        word_span=kw.get("word_span", (0, 1)),
        confidence=kw.get("confidence", 1.0),
        value=kw.get("value"),
    )


# ── Confidence tiers ────────────────────────────────────────────────


def test_high_confidence_when_audio_corroborates():
    """A round-open countdown WITH a coincident audio edge yields a
    HIGH-confidence joint boundary snapped to the audio edge."""
    cues = [_cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN, value=1)]
    # Audio shows speech ending at 80.0 and silence beginning at 80.1
    # (both are the same boundary; reconciler picks whichever is closer).
    anchors = AudioAnchors(
        speech_spans=[(78.0, 80.0)],
        silence_gaps=[(80.1, 92.5)],
        energy_shifts=[],
    )
    boundaries, stats = reconcile(cues, anchors)
    assert len(boundaries) == 1
    b = boundaries[0]
    assert b.confidence == BoundaryConfidence.HIGH
    # Snapped to nearest audio edge — either speech_end (80.0) or silence_start (80.1)
    assert b.time in (80.0, 80.1)
    assert b.audio_evidence in ("speech_end", "silence_start")
    assert stats.high_confidence == 1


def test_strong_cue_kinds_are_HIGH_even_without_audio():
    """Round-opening countdowns, sigh-out, inhale, intro, technique-desc,
    and closing are HIGH on their own — audio analysis often can't detect
    a silence edge during active breathing or behind background music."""
    for kind in (CueKind.COUNTDOWN_END_ROUND_OPEN, CueKind.COUNTDOWN_END_FINAL_ROUND,
                 CueKind.SIGH_OUT, CueKind.INHALE_CUE, CueKind.INTRO_CUE,
                 CueKind.TECHNIQUE_DESCRIPTION_CUE, CueKind.CLOSING_CUE):
        boundaries, _ = reconcile([_cue(80.0, kind, value=1)], anchors=None)
        assert len(boundaries) == 1
        assert boundaries[0].confidence == BoundaryConfidence.HIGH, (
            f"{kind} should be HIGH without audio, got {boundaries[0].confidence}"
        )


def test_low_confidence_for_generic_countdown_without_audio():
    cues = [_cue(80.0, CueKind.COUNTDOWN_GENERIC, confidence=0.6)]
    boundaries, _ = reconcile(cues, anchors=None)
    assert len(boundaries) == 1
    assert boundaries[0].confidence == BoundaryConfidence.LOW


# ── Cue-kind filtering ──────────────────────────────────────────────


def test_informational_cues_do_NOT_become_boundaries():
    """DURATION_CALLOUT, BREATH_COUNT_CALLOUT, etc. inform the
    LLM but don't define section edges on their own.
    HOLD_CUE and COUNTDOWN_END_DOUBLE_SPEED DO become boundaries."""
    cues = [
        _cue(50.0, CueKind.DURATION_CALLOUT, value=30.0),
        _cue(60.0, CueKind.BREATH_COUNT_CALLOUT, value=5),
        _cue(70.0, CueKind.HOLD_CUE),
        _cue(75.0, CueKind.DOUBLE_SPEED_ANNOUNCEMENT),
        _cue(80.0, CueKind.ROUND_ANNOUNCEMENT, value=2),
        _cue(85.0, CueKind.COUNTDOWN_END_DOUBLE_SPEED),
    ]
    boundaries, _ = reconcile(cues, anchors=None)
    # HOLD_CUE and COUNTDOWN_END_DOUBLE_SPEED are now boundary cues
    assert len(boundaries) == 2
    assert boundaries[0].cue_kinds == ("hold_cue",)
    assert boundaries[0].time == 70.0
    assert boundaries[1].cue_kinds == ("countdown_end_double_speed",)
    assert boundaries[1].time == 85.0


def test_boundary_cues_emit_boundaries():
    cues = [
        _cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN, value=1),
        _cue(120.0, CueKind.SIGH_OUT),
        _cue(150.0, CueKind.INHALE_CUE),
        _cue(300.0, CueKind.COUNTDOWN_END_FINAL_ROUND),
        _cue(380.0, CueKind.CLOSING_CUE),
    ]
    boundaries, _ = reconcile(cues, anchors=None)
    times = sorted(b.time for b in boundaries)
    assert times == [80.0, 120.0, 150.0, 300.0, 380.0]


# ── Deduplication ──────────────────────────────────────────────────


def test_dedup_collapses_nearby_cues():
    """If two boundary cues fall within 1.5s of each other, they collapse
    into a single boundary that captures both cue kinds."""
    cues = [
        _cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN, value=1, raw_text="round one"),
        _cue(80.5, CueKind.INHALE_CUE, raw_text="take an inhale"),
    ]
    boundaries, stats = reconcile(cues, anchors=None)
    assert len(boundaries) == 1
    b = boundaries[0]
    assert set(b.cue_kinds) == {
        CueKind.COUNTDOWN_END_ROUND_OPEN,
        CueKind.INHALE_CUE,
    }
    assert stats.deduplicated == 1


def test_dedup_preserves_highest_confidence_time():
    """When a cue corroborates with a SEMANTICALLY COMPATIBLE audio edge,
    the boundary snaps to the audio time and upgrades to HIGH."""
    cues = [
        _cue(80.0, CueKind.COUNTDOWN_GENERIC, confidence=0.6),
    ]
    # Countdown-end cues snap to speech_end / silence_start / energy_drop.
    anchors = AudioAnchors(
        speech_spans=[],
        silence_gaps=[],
        energy_shifts=[(80.5, "drop")],
    )
    bnd, _ = reconcile(cues, anchors)
    assert len(bnd) == 1
    assert bnd[0].time == 80.5
    assert bnd[0].confidence == BoundaryConfidence.HIGH


# ── Tolerance behavior ─────────────────────────────────────────────


def test_audio_too_far_does_NOT_snap_time():
    """An audio edge >1.5s from a strong cue should not move the cue's time.
    The cue stays HIGH (strong narrator cue) but the boundary remains at
    the cue's original time, with no audio_evidence attached."""
    cues = [_cue(80.0, CueKind.COUNTDOWN_END_ROUND_OPEN, value=1)]
    anchors = AudioAnchors(
        speech_spans=[],
        silence_gaps=[(85.0, 95.0)],   # 5s away from cue
        energy_shifts=[],
    )
    bnd, _ = reconcile(cues, anchors)
    assert bnd[0].time == 80.0          # not snapped
    assert bnd[0].audio_evidence is None
    assert bnd[0].confidence == BoundaryConfidence.HIGH   # strong cue


def test_non_strong_cue_uses_audio_to_upgrade_confidence():
    """A non-strong cue (e.g. RELAX_CUE) upgrades from MEDIUM/LOW to HIGH
    only when an audio edge corroborates within tolerance."""
    cues = [_cue(80.0, CueKind.RELAX_CUE)]
    far_anchors = AudioAnchors(
        speech_spans=[],
        silence_gaps=[(85.0, 95.0)],
        energy_shifts=[],
    )
    near_anchors = AudioAnchors(
        speech_spans=[],
        silence_gaps=[(80.5, 95.0)],
        energy_shifts=[],
    )
    # RELAX_CUE is informational and excluded from boundaries by
    # _NON_BOUNDARY_KINDS, so reconcile returns []. Use a different
    # non-strong boundary cue: COUNTDOWN_GENERIC.
    generic_cues = [_cue(80.0, CueKind.COUNTDOWN_GENERIC, confidence=0.6)]
    bnd_far, _ = reconcile(generic_cues, far_anchors)
    bnd_near, _ = reconcile(generic_cues, near_anchors)
    assert bnd_far[0].confidence == BoundaryConfidence.LOW
    assert bnd_near[0].confidence == BoundaryConfidence.HIGH


# ── Edge cases ─────────────────────────────────────────────────────


def test_no_cues_returns_empty():
    bnd, stats = reconcile([], anchors=None)
    assert bnd == []
    assert stats.cue_count == 0


def test_audio_only_no_cues_returns_empty():
    """We never invent boundaries from audio alone — narrator must speak."""
    anchors = AudioAnchors(
        speech_spans=[],
        silence_gaps=[(100.0, 200.0)],
        energy_shifts=[(150.0, "drop")],
    )
    bnd, _ = reconcile([], anchors)
    assert bnd == []


def test_format_for_prompt_handles_empty():
    assert format_boundaries_for_prompt([]) == "No joint boundaries reconciled."


def test_format_for_prompt_renders_evidence():
    bnd = [JointBoundary(
        time=80.0,
        confidence=BoundaryConfidence.HIGH,
        cue_kinds=(CueKind.COUNTDOWN_END_ROUND_OPEN,),
        audio_evidence="silence_start",
        raw_text="round number one ... three two one",
    )]
    text = format_boundaries_for_prompt(bnd)
    assert "HIGH" in text
    assert "silence_start" in text
    assert "80.00" in text
    assert "countdown_end_round_open" in text
