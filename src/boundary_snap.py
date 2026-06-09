"""Boundary snapper: snap LLM section boundaries to joint boundaries.

This is the deterministic post-processing pass that runs after the LLM
returns its section analysis. It reconciles the LLM's section boundaries
against the narrator-authoritative joint boundaries:

  1. Round-number matching (highest priority): the narrator's countdown
     "round N in three, two, one" unambiguously names the start of
     round_active N. Match by round number, not distance.
  2. Constraint-aware distance matching: each joint boundary may only
     snap to an LLM boundary whose RIGHT-SIDE section type is in the
     cue's semantic accepts set. Lowest-drift pairs claim first.
  3. Extended-tolerance pass: for HIGH joint boundaries still unclaimed,
     look within 25s for a UNIQUE semantically-compatible candidate.
     Catches catastrophic drifts (e.g. 15s off).
  4. Emit validations: drift, missing, unsupported, duration mismatch.

The snapper is stateless — a pure function from (sections, joint_boundaries,
narrator_cues, duration) to SnapResult. No LLM transport, no database, no
side effects. Testable in isolation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from domain import (
    AudioValidation,
    SectionType,
    SessionSection,
    ValidationFlag,
    ValidationKind,
)
from joint_boundaries import BoundaryConfidence, JointBoundary
from narrator_cues import CueKind, NarratorCue

log = logging.getLogger(__name__)


# ── Tolerance defaults ──────────────────────────────────────────────

SNAP_SILENT_TOLERANCE = 0.3
SNAP_DRIFT_TOLERANCE = 3.0
SNAP_EXTENDED_TOLERANCE = 25.0
MISSING_BOUNDARY_TOLERANCE = 3.0


# ── Semantic constraint map ─────────────────────────────────────────
#
# Each cue kind names which section types may appear AFTER the boundary
# it anchors. The snapper uses this to disambiguate when a single joint
# boundary sits between two LLM boundaries — only the boundary whose
# RIGHT-SIDE section type matches the cue is eligible. This prevents
# section collapse from greedy distance-based snapping.

_CUE_KIND_TO_LATER_SECTION_TYPES: dict[str, frozenset[str]] = {
    "intro_cue": frozenset({SectionType.INTRO}),
    "technique_description_cue": frozenset({SectionType.TECHNIQUE_DESCRIPTION}),
    "countdown_end_round_open": frozenset({SectionType.ROUND_ACTIVE, SectionType.ROUND_ACTIVE_DOUBLE}),
    "countdown_end_final_round": frozenset({SectionType.ROUND_ACTIVE, SectionType.ROUND_ACTIVE_DOUBLE}),
    "countdown_end_double_speed": frozenset({SectionType.ROUND_ACTIVE_DOUBLE}),
    "sigh_out": frozenset({
        SectionType.ROUND_RETENTION,
        SectionType.POST_HOLD_REST,
        SectionType.TRANSITION,
        SectionType.ROUND_ACTIVE,
        SectionType.ROUND_ACTIVE_DOUBLE,
        SectionType.CLOSING,
    }),
    "inhale_cue": frozenset({SectionType.ROUND_RECOVERY_BREATH}),
    "closing_cue": frozenset({SectionType.CLOSING}),
    "countdown_generic": frozenset(SectionType.ALL),
}


def _accepts(cue_kinds: tuple[str, ...], later_section_type: str) -> bool:
    """True if any of the cue_kinds is semantically valid for the given
    later-section-type. Unknown kinds default to permissive."""
    if not cue_kinds:
        return True
    for k in cue_kinds:
        allowed = _CUE_KIND_TO_LATER_SECTION_TYPES.get(k)
        if allowed is None:
            return True   # unknown kind → permissive
        if later_section_type in allowed:
            return True
    return False


# ── Result type ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class SnapResult:
    """Output of the boundary snap pass."""
    snapped_sections: list[SessionSection]
    validations: list[AudioValidation]
    stats: dict[str, Any]


# ── Public API ──────────────────────────────────────────────────────


def snap(
    sections: list[SessionSection],
    joint_boundaries: list[JointBoundary],
    narrator_cues: list[NarratorCue],
    duration_seconds: float,
    *,
    silent_tolerance: float = SNAP_SILENT_TOLERANCE,
    drift_tolerance: float = SNAP_DRIFT_TOLERANCE,
    extended_tolerance: float = SNAP_EXTENDED_TOLERANCE,
    missing_tolerance: float = MISSING_BOUNDARY_TOLERANCE,
) -> SnapResult:
    """Snap LLM section boundaries to HIGH/MED joint boundaries.

    Uses a SEMANTIC-AWARE constraint:
      A joint boundary may only snap to an interior LLM boundary
      whose RIGHT-SIDE section type is in the cue's `accepts` set.
      This prevents section collapse from greedy distance-based
      matching when one joint boundary sits between two LLM boundaries.

    Each interior LLM boundary may be claimed by AT MOST ONE joint
    boundary (the closest semantically-valid match). Each joint
    boundary likewise claims at most one LLM boundary.

    Emits:
      - BOUNDARY_NARRATOR_DRIFT — snapped boundary with drift > silent_tolerance
      - BOUNDARY_MISSING — HIGH joint boundary unclaimed by any LLM boundary
      - BOUNDARY_UNSUPPORTED — interior LLM boundary with no evidence nearby
      - NARRATOR_DURATION_VS_AUDIO — section duration disagrees with narrator
    """
    stats: dict[str, Any] = {
        "boundaries_snapped_silent": 0,
        "boundaries_snapped_with_drift": 0,
        "missing_boundaries": 0,
        "unsupported_boundaries": 0,
        "duration_mismatches": 0,
    }

    if not sections:
        return SnapResult(snapped_sections=[], validations=[], stats=stats)

    n = len(sections)
    validations: list[AudioValidation] = []

    # interior_boundary_idx i refers to the boundary between
    # section[i-1] and section[i], for i in 1..n-1
    original_times = [sections[i].start_time for i in range(n)]

    high_boundaries = [
        jb for jb in joint_boundaries
        if jb.confidence == BoundaryConfidence.HIGH
    ]
    med_boundaries = [
        jb for jb in joint_boundaries
        if jb.confidence == BoundaryConfidence.MEDIUM
    ]
    any_boundary_times = [jb.time for jb in joint_boundaries]
    any_cue_times = [c.time for c in narrator_cues]

    # ─ Constraint-aware matching ─
    # For each interior LLM boundary, find the best joint boundary
    # whose cue kinds accept the RIGHT-SIDE section type and whose
    # time is within tolerance. Each joint boundary used once.
    assigned: dict[int, tuple[JointBoundary, str]] = {}  # i -> (jb, conf_tier)

    def _try_assign(tier_boundaries: list[JointBoundary], tier_name: str) -> None:
        used: set[int] = set()  # indices into tier_boundaries
        # Sort interior boundaries by drift to nearest semantically-valid
        # candidate; lowest-drift first claims its boundary.
        candidates: list[tuple[float, int, int]] = []  # (drift, i, jb_idx)
        for i in range(1, n):
            if i in assigned:
                continue
            right_type = sections[i].section_type
            for ji, jb in enumerate(tier_boundaries):
                if not _accepts(jb.cue_kinds, right_type):
                    continue
                drift = abs(original_times[i] - jb.time)
                if drift > drift_tolerance:
                    continue
                candidates.append((drift, i, ji))
        candidates.sort(key=lambda c: c[0])
        for drift, i, ji in candidates:
            if i in assigned or ji in used:
                continue
            assigned[i] = (tier_boundaries[ji], tier_name)
            used.add(ji)

    # ─ Round-number matching pass (highest priority) ─
    # The narrator's "round number N" countdown unambiguously names
    # the start of round_active N. Match the Nth round-open countdown
    # to the Nth round_active in chronological order; the final-round
    # countdown matches the last round_active. The LLM's chosen time
    # is irrelevant — narrator-named boundaries are truth.
    for i, jb in _match_round_openers_to_actives(high_boundaries, sections):
        if i in assigned:
            continue
        prior_start = original_times[i - 1] if i > 0 else float("-inf")
        next_start = (
            original_times[i + 1] if i + 1 < n
            else sections[-1].end_time
        )
        if not (prior_start < jb.time < next_start):
            continue
        assigned[i] = (jb, BoundaryConfidence.HIGH)

    _try_assign(high_boundaries, BoundaryConfidence.HIGH)
    _try_assign(med_boundaries, BoundaryConfidence.MEDIUM)

    # ─ Extended-tolerance pass for HIGH boundaries ─
    # For each HIGH joint boundary that didn't claim any LLM boundary
    # in the regular pass, look within extended_tolerance for the
    # UNIQUE semantically-compatible LLM boundary. If exactly one
    # candidate exists AND the snap would not violate ordering with
    # adjacent sections, snap it. This catches catastrophic drifts
    # (e.g. round_active placed 15s before the countdown ends) while
    # preserving the LLM's relative ordering of sections.
    claimed_jb_ids = {id(jb) for jb, _ in assigned.values()}
    for jb in high_boundaries:
        if id(jb) in claimed_jb_ids:
            continue
        candidates: list[int] = []
        for i in range(1, n):
            if i in assigned:
                continue
            if not _accepts(jb.cue_kinds, sections[i].section_type):
                continue
            if abs(original_times[i] - jb.time) > extended_tolerance:
                continue
            # Order-preservation guard: snap target must stay strictly
            # between section[i-1].original_start and section[i+1].original_start.
            prior_start = original_times[i - 1]
            next_start = (
                original_times[i + 1] if i + 1 < n
                else sections[-1].end_time
            )
            if not (prior_start < jb.time < next_start):
                continue
            candidates.append(i)
        if len(candidates) == 1:
            i = candidates[0]
            assigned[i] = (jb, BoundaryConfidence.HIGH)
            claimed_jb_ids.add(id(jb))

    new_starts = list(original_times)
    new_ends = [sections[i].end_time for i in range(n)]

    for i in range(1, n):
        llm_time = original_times[i]
        if i in assigned:
            jb, tier = assigned[i]
            new_time = jb.time
            delta = abs(llm_time - new_time)
            new_starts[i] = new_time
            new_ends[i - 1] = new_time
            if delta <= silent_tolerance:
                stats["boundaries_snapped_silent"] += 1
            else:
                stats["boundaries_snapped_with_drift"] += 1
                validations.append(_drift_validation(
                    i - 1, i, llm_time, new_time, jb, tier,
                ))
        else:
            # No joint boundary claimed this LLM boundary. Is there ANY
            # evidence (cue or anchor) near it? If not, it's unsupported.
            if not _has_evidence_within(
                llm_time, any_boundary_times, drift_tolerance,
            ) and not _has_evidence_within(
                llm_time, any_cue_times, drift_tolerance,
            ):
                validations.append(_unsupported(i - 1, i, llm_time))
                stats["unsupported_boundaries"] += 1

    # ─ Missing boundaries ─
    # A HIGH joint boundary is "missing" if no LLM boundary claimed it.
    claimed_boundary_ids = {id(jb) for jb, _ in assigned.values()}
    for jb in high_boundaries:
        if id(jb) in claimed_boundary_ids:
            continue
        validations.append(_missing_validation(jb))
        stats["missing_boundaries"] += 1

    # ─ Rebuild sections with snapped boundaries ─
    snapped_sections: list[SessionSection] = []
    for i, s in enumerate(sections):
        start = round(new_starts[i], 3)
        end = round(new_ends[i], 3)
        if i + 1 < n:
            end = round(new_starts[i + 1], 3)  # share boundary
        if end < start:
            end = start
        snapped_sections.append(SessionSection(
            index=i,
            section_type=s.section_type,
            round_index=s.round_index,
            start_time=start,
            end_time=end,
            intended_duration=s.intended_duration,
            intended_breath_count=s.intended_breath_count,
            modifiers=s.modifiers,
            narrative_summary=s.narrative_summary,
            quoted_cues=s.quoted_cues,
            confidence=s.confidence,
        ))

    # ─ Narrator-vs-audio duration mismatches ─
    # For each section with intended_duration set, compare to the
    # section's actual duration_seconds (after snapping). If they
    # diverge by > 5s, flag it.
    for s in snapped_sections:
        if s.intended_duration is None or s.intended_duration <= 0:
            continue
        actual = s.duration_seconds
        delta = abs(actual - s.intended_duration)
        if delta > 5.0:
            stats["duration_mismatches"] += 1
            validations.append(AudioValidation(
                section_index=s.index,
                check_kind=ValidationKind.NARRATOR_DURATION_VS_AUDIO,
                expected={"narrator_stated_duration_seconds": s.intended_duration},
                observed={"snapped_section_duration_seconds": round(actual, 3)},
                match_score=round(max(0.0, 1.0 - delta / max(s.intended_duration, 1.0)), 4),
                flags=[
                    ValidationFlag.MISMATCH if delta > 10.0
                    else ValidationFlag.MARGINAL
                ],
            ))

    log.info(
        "snap pass: silent=%d drift=%d missing=%d unsupported=%d duration_mismatches=%d",
        stats["boundaries_snapped_silent"],
        stats["boundaries_snapped_with_drift"],
        stats["missing_boundaries"],
        stats["unsupported_boundaries"],
        stats["duration_mismatches"],
    )

    return SnapResult(
        snapped_sections=snapped_sections,
        validations=validations,
        stats=stats,
    )


# ── Snap helpers ────────────────────────────────────────────────────


def _has_evidence_within(target: float, times: list[float], tolerance: float) -> bool:
    if not times:
        return False
    return any(abs(t - target) <= tolerance for t in times)


def _match_round_openers_to_actives(
    boundaries: list[JointBoundary],
    sections: list[SessionSection],
) -> list[tuple[int, JointBoundary]]:
    """Pair round-opening joint boundaries to round_active sections.

    Strategy (in order of preference):
      1. Round-number match: boundary.round_index == section.round_index
         pairs them directly, regardless of distance.
      2. COUNTDOWN_END_FINAL_ROUND (round_index = -1) pairs with the LAST
         round_active.
      3. Positional fallback: remaining unmatched round-open boundaries
         pair with remaining round_active sections in chronological order.
    """
    sorted_b = sorted(boundaries, key=lambda b: b.time)
    round_open_b = [
        b for b in sorted_b
        if CueKind.COUNTDOWN_END_ROUND_OPEN in b.cue_kinds
    ]
    final_round_b = next(
        (b for b in sorted_b if CueKind.COUNTDOWN_END_FINAL_ROUND in b.cue_kinds),
        None,
    )

    round_actives = [
        (i, s) for i, s in enumerate(sections)
        if s.section_type in (SectionType.ROUND_ACTIVE, SectionType.ROUND_ACTIVE_DOUBLE)
    ]
    if not round_actives:
        return []

    pairs: list[tuple[int, JointBoundary]] = []
    claimed_section_idxs: set[int] = set()
    claimed_boundary_ids: set[int] = set()

    # 1. Round-number direct match
    for sec_idx, section in round_actives:
        if section.round_index is None:
            continue
        for jb in round_open_b:
            if id(jb) in claimed_boundary_ids:
                continue
            if jb.round_index == section.round_index:
                pairs.append((sec_idx, jb))
                claimed_section_idxs.add(sec_idx)
                claimed_boundary_ids.add(id(jb))
                break

    # 2. Final-round claims last round_active
    if final_round_b is not None and id(final_round_b) not in claimed_boundary_ids:
        last_sec_idx = round_actives[-1][0]
        if last_sec_idx not in claimed_section_idxs:
            pairs.append((last_sec_idx, final_round_b))
            claimed_section_idxs.add(last_sec_idx)
            claimed_boundary_ids.add(id(final_round_b))

    # 3. Positional fallback: pair remaining round-opens with remaining
    # round_actives in chronological order.
    remaining_b = [b for b in round_open_b if id(b) not in claimed_boundary_ids]
    remaining_secs = [
        sec_idx for sec_idx, _ in round_actives
        if sec_idx not in claimed_section_idxs
    ]
    for sec_idx, jb in zip(remaining_secs, remaining_b):
        pairs.append((sec_idx, jb))

    return pairs


# ── Validation constructors ─────────────────────────────────────────


def _drift_validation(
    left_idx: int,
    right_idx: int,
    llm_time: float,
    snap_time: float,
    boundary: JointBoundary,
    confidence_tier: str,
) -> AudioValidation:
    drift = round(llm_time - snap_time, 3)
    return AudioValidation(
        section_index=right_idx,  # the section whose START moved
        check_kind=ValidationKind.BOUNDARY_NARRATOR_DRIFT,
        expected={
            "joint_boundary_time": round(boundary.time, 3),
            "joint_confidence": boundary.confidence,
            "cue_kinds": list(boundary.cue_kinds),
            "audio_evidence": boundary.audio_evidence,
            "snapped_to": round(snap_time, 3),
            "prior_section_index": left_idx,
        },
        observed={
            "llm_boundary_time": round(llm_time, 3),
            "drift_seconds": drift,
        },
        match_score=round(max(0.0, 1.0 - abs(drift) / SNAP_DRIFT_TOLERANCE), 4),
        flags=[
            ValidationFlag.MARGINAL if abs(drift) <= 1.5 else ValidationFlag.MISMATCH
        ],
    )


def _missing_validation(boundary: JointBoundary) -> AudioValidation:
    return AudioValidation(
        section_index=-1,
        check_kind=ValidationKind.BOUNDARY_MISSING,
        expected={
            "joint_boundary_time": round(boundary.time, 3),
            "joint_confidence": boundary.confidence,
            "cue_kinds": list(boundary.cue_kinds),
            "audio_evidence": boundary.audio_evidence,
            "raw_text": boundary.raw_text,
        },
        observed={
            "nearest_llm_boundary_within_tolerance": None,
            "tolerance_seconds": MISSING_BOUNDARY_TOLERANCE,
        },
        match_score=0.0,
        flags=[ValidationFlag.MISMATCH],
    )


def _unsupported(left_idx: int, right_idx: int, llm_time: float) -> AudioValidation:
    return AudioValidation(
        section_index=right_idx,
        check_kind=ValidationKind.BOUNDARY_UNSUPPORTED,
        expected={
            "narrator_cue_within_tolerance": True,
            "tolerance_seconds": SNAP_DRIFT_TOLERANCE,
            "prior_section_index": left_idx,
        },
        observed={
            "llm_boundary_time": round(llm_time, 3),
            "evidence_found": False,
        },
        match_score=0.0,
        flags=[ValidationFlag.MISMATCH],
    )
