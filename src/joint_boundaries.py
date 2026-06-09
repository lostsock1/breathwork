"""Joint boundary reconciler: narrator cues + audio anchors -> boundaries.

Each `NarratorCue` proposes a boundary time derived from the VTT. Each audio
anchor (silence edge / energy shift / speech-span edge) proposes a boundary
time derived from the waveform. This module RECONCILES them:

  - For every narrator cue, find the nearest corroborating audio anchor
    within ±`tolerance_seconds`.
  - When both agree, emit a HIGH-confidence `JointBoundary` snapped to the
    audio edge (audio gives sub-100ms precision; narrator gives meaning).
  - When narrator says it but audio doesn't corroborate, emit a MEDIUM-
    confidence JointBoundary at the cue time. The cue is still the truth-
    bearer; the audio is just silent on the matter.
  - When audio shows a strong silence/energy edge but no narrator cue is
    nearby, the reconciler stays silent. We do NOT invent boundaries from
    audio alone — that's exactly the kind of false detection we left
    behind when the LLM became the primary analyst.

The output is a `JointBoundary[]` list, sorted by time, with deduplication
to collapse cues that converge on the same edge.

`JointBoundary` is what `llm_analyst` snaps to after the LLM call, and what
`cross_validator` audits the LLM's sections against.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

from audio_anchors import AudioAnchors
from narrator_cues import CueKind, NarratorCue


# Each cue kind names which audio edge kinds make sense as corroboration.
#
#   "end of speech burst" cues (e.g. countdown_end, sigh_out) should snap
#   only to speech_end or silence_start — that's the same physical event.
#   They should NOT snap to speech_start or silence_end (which marks the
#   BEGINNING of the next speech burst).
#
#   "start of narration" cues (intro, inhale, closing, technique_desc)
#   should snap only to speech_start or silence_end.
#
#   Energy shifts are direction-agnostic — they corroborate either side.
_CUE_EDGE_AFFINITY: dict[str, frozenset[str]] = {
    # End-of-speech cues
    CueKind.COUNTDOWN_END_ROUND_OPEN: frozenset({
        "speech_end", "silence_start", "energy_drop",
    }),
    CueKind.COUNTDOWN_END_FINAL_ROUND: frozenset({
        "speech_end", "silence_start", "energy_drop",
    }),
    CueKind.COUNTDOWN_END_DOUBLE_SPEED: frozenset({
        "speech_end", "silence_start", "energy_drop",
    }),
    CueKind.COUNTDOWN_GENERIC: frozenset({
        "speech_end", "silence_start", "energy_drop",
    }),
    CueKind.SIGH_OUT: frozenset({
        "speech_end", "silence_start", "energy_drop",
    }),
    CueKind.RETENTION_KEYWORD: frozenset({
        "speech_end", "silence_start",
    }),
    # Start-of-narration cues
    CueKind.INHALE_CUE: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    CueKind.HOLD_CUE: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    CueKind.RELAX_CUE: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    CueKind.INTRO_CUE: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    CueKind.TECHNIQUE_DESCRIPTION_CUE: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    CueKind.CLOSING_CUE: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    # Round/double-speed announcements (informational; rarely become joint boundaries)
    CueKind.ROUND_ANNOUNCEMENT: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    CueKind.DOUBLE_SPEED_ANNOUNCEMENT: frozenset({
        "speech_start", "silence_end", "energy_rise",
    }),
    # Callouts (informational; rarely become joint boundaries)
    CueKind.DURATION_CALLOUT: frozenset(),
    CueKind.BREATH_COUNT_CALLOUT: frozenset(),
}


def _affinity(cue_kind: str) -> frozenset[str]:
    """Return compatible audio edge kinds for a cue kind. Defaults to
    all edges if the kind is unknown."""
    return _CUE_EDGE_AFFINITY.get(cue_kind, frozenset({
        "speech_start", "speech_end", "silence_start", "silence_end",
        "energy_rise", "energy_drop",
    }))


# Cue kinds whose `time` marks the END of a speech burst. For these, an
# audio edge BEFORE the cue (beyond BACKWARD_TOLERANCE_SECONDS) is from
# an EARLIER speech burst — not corroboration. Only edges at or after
# the cue time count.
_END_OF_SPEECH_KINDS = frozenset({
    CueKind.COUNTDOWN_END_ROUND_OPEN,
    CueKind.COUNTDOWN_END_FINAL_ROUND,
    CueKind.COUNTDOWN_END_DOUBLE_SPEED,
    CueKind.COUNTDOWN_GENERIC,
    CueKind.SIGH_OUT,
    CueKind.RETENTION_KEYWORD,
})


def _within_directional_tolerance(
    cue_time: float,
    edge_time: float,
    cue_kind: str,
    tolerance: float,
) -> bool:
    """Check whether an audio edge is in a semantically valid direction
    from the cue.

    End-of-speech cues should snap to edges at or after the cue time
    (small backward tolerance allowed for audio-detector lag). Start-of-
    narration cues should snap to edges at or before the cue time
    (small forward tolerance allowed).
    """
    delta = edge_time - cue_time
    if cue_kind in _END_OF_SPEECH_KINDS:
        # Edge should be at or after cue: delta >= 0 (with small backward slack)
        return -BACKWARD_TOLERANCE_SECONDS <= delta <= tolerance
    # Start-of-narration kinds: edge should be at or before cue
    return -tolerance <= delta <= BACKWARD_TOLERANCE_SECONDS


# Default tolerance: how far an audio anchor may be from a narrator cue
# while still counting as corroboration.
DEFAULT_TOLERANCE_SECONDS = 1.5
# Collapse two cues into one joint boundary if they're within this distance.
DEFAULT_DEDUP_SECONDS = 1.5
# For direction-aware snapping: how far an edge may be on the cue's
# "wrong side" without being rejected as belonging to a DIFFERENT speech
# burst. Allows for small audio-detector lag.
BACKWARD_TOLERANCE_SECONDS = 0.3


class BoundaryConfidence:
    """Confidence tier for a joint boundary."""
    HIGH = "high"        # narrator cue + audio corroboration
    MEDIUM = "medium"    # narrator cue alone (no audio nearby, but cue is strong)
    LOW = "low"          # weak / generic countdown without strong audio


@dataclass(frozen=True)
class JointBoundary:
    """One reconciled boundary.

    `time` is the best estimate (snapped to the corroborating audio edge
    when available).
    """
    time: float
    confidence: str               # BoundaryConfidence.*
    cue_kinds: tuple[str, ...]    # all narrator cue kinds that contributed
    audio_evidence: str | None    # "silence_start"|"silence_end"|"energy_rise"|...
    raw_text: str                 # joined cue snippets
    cue_times: tuple[float, ...] = ()    # original cue times before snap
    audio_time: float | None = None      # the audio edge time (if any)
    round_index: int | None = None       # round number, when the contributing
                                          # cue was a round-opening countdown
                                          # (value=N for round N, -1 for final)

    @property
    def is_phase_opener(self) -> bool:
        """True if any contributing cue indicates a section-OPENING boundary."""
        opener_kinds = {
            CueKind.COUNTDOWN_END_ROUND_OPEN,
            CueKind.COUNTDOWN_END_FINAL_ROUND,
            CueKind.INHALE_CUE,          # opens round_recovery_breath
            CueKind.INTRO_CUE,
            CueKind.TECHNIQUE_DESCRIPTION_CUE,
            CueKind.CLOSING_CUE,
        }
        return any(k in opener_kinds for k in self.cue_kinds)


@dataclass
class ReconcileStats:
    cue_count: int = 0
    boundary_count: int = 0
    high_confidence: int = 0
    medium_confidence: int = 0
    low_confidence: int = 0
    audio_corroborated: int = 0
    deduplicated: int = 0


# ── Public API ──────────────────────────────────────────────────────


def reconcile(
    cues: list[NarratorCue],
    anchors: AudioAnchors | None,
    *,
    tolerance_seconds: float = DEFAULT_TOLERANCE_SECONDS,
    dedup_seconds: float = DEFAULT_DEDUP_SECONDS,
) -> tuple[list[JointBoundary], ReconcileStats]:
    """Reconcile narrator cues against audio anchors into joint boundaries."""
    stats = ReconcileStats(cue_count=len(cues))
    if not cues:
        return [], stats

    edges = _flatten_audio_edges(anchors) if anchors else []

    candidates: list[JointBoundary] = []

    for cue in cues:
        # Only certain cue kinds anchor SECTION boundaries; others are
        # informational (DOUBLE_SPEED_ANNOUNCEMENT, DURATION_CALLOUT,
        # BREATH_COUNT_CALLOUT, ROUND_ANNOUNCEMENT, HOLD_CUE).
        if cue.kind in _NON_BOUNDARY_KINDS:
            continue

        snapped_time = cue.time
        audio_kind: str | None = None

        if edges:
            # Filter audio edges to those semantically compatible with this
            # cue kind AND in the right direction (end-of-speech cues only
            # accept forward edges; start-of-narration cues only accept
            # backward edges). This prevents an end-of-countdown cue from
            # snapping backward to the end of an EARLIER speech burst.
            compatible = _affinity(cue.kind)
            edge_subset = [
                e for e in edges
                if e[1] in compatible
                and _within_directional_tolerance(cue.time, e[0], cue.kind, tolerance_seconds)
            ]
            if edge_subset:
                edge_times_subset = [t for t, _ in edge_subset]
                best = _nearest_edge(cue.time, edge_times_subset, tolerance_seconds)
                if best is not None:
                    snapped_time = edge_subset[best][0]
                    audio_kind = edge_subset[best][1]
                    stats.audio_corroborated += 1

        conf = _confidence_for(cue, audio_corroborated=audio_kind is not None)

        round_idx: int | None = None
        if cue.kind in (
            CueKind.COUNTDOWN_END_ROUND_OPEN, CueKind.COUNTDOWN_END_FINAL_ROUND,
        ) and isinstance(cue.value, int):
            round_idx = cue.value

        candidates.append(JointBoundary(
            time=round(snapped_time, 3),
            confidence=conf,
            cue_kinds=(cue.kind,),
            audio_evidence=audio_kind,
            raw_text=cue.raw_text,
            cue_times=(cue.time,),
            audio_time=snapped_time if audio_kind else None,
            round_index=round_idx,
        ))

    # Sort by time, then merge boundaries that are within `dedup_seconds`.
    candidates.sort(key=lambda b: b.time)
    merged = _dedup_boundaries(candidates, dedup_seconds, stats)

    stats.boundary_count = len(merged)
    for b in merged:
        if b.confidence == BoundaryConfidence.HIGH:
            stats.high_confidence += 1
        elif b.confidence == BoundaryConfidence.MEDIUM:
            stats.medium_confidence += 1
        else:
            stats.low_confidence += 1

    return merged, stats


def format_boundaries_for_prompt(boundaries: list[JointBoundary]) -> str:
    """Compact rendering for inclusion in the LLM prompt.

    Format:
      [80.00 HIGH audio=silence_end]   countdown_end_round_open  'round number one ... one'
    """
    if not boundaries:
        return "No joint boundaries reconciled."
    lines: list[str] = []
    for b in boundaries:
        audio_part = f" audio={b.audio_evidence}" if b.audio_evidence else ""
        kinds = "+".join(b.cue_kinds)
        snippet = b.raw_text.replace("\n", " ").strip()
        if len(snippet) > 80:
            snippet = snippet[:77] + "..."
        lines.append(
            f"  [{b.time:7.2f} {b.confidence.upper():6s}{audio_part}]  "
            f"{kinds}  '{snippet}'"
        )
    return "\n".join(lines)


# ── Internals ───────────────────────────────────────────────────────


# Cue kinds that do NOT, on their own, mark a section boundary.
# They still flow through to the LLM as evidence but don't appear as
# joint boundaries.
_NON_BOUNDARY_KINDS = frozenset([
    CueKind.DURATION_CALLOUT,
    CueKind.BREATH_COUNT_CALLOUT,
    CueKind.ROUND_ANNOUNCEMENT,          # announcement without countdown — informational
    CueKind.DOUBLE_SPEED_ANNOUNCEMENT,   # tempo shift announcement, not boundary
    # COUNTDOWN_END_DOUBLE_SPEED is now a boundary — marks the start of
    # double-speed breathing as a distinct section (round_active_double).
    # HOLD_CUE removed from non-boundary kinds: "last one all the way in and hold"
    # marks a real phase transition (active breathing → top hold + squeeze).
    CueKind.RELAX_CUE,                   # often supports retention but doesn't open it alone
    CueKind.RETENTION_KEYWORD,           # supports retention but the actual edge is the silence
])


def _confidence_for(cue: NarratorCue, *, audio_corroborated: bool) -> str:
    """Pick the joint-boundary confidence tier.

    Strong narrator cues stay HIGH even without audio corroboration —
    during active breathing the speech detector can't distinguish forceful
    breath from speech, so there's no silence edge near the spoken-word
    end. The narrator's word is authoritative in those gaps.
    """
    if cue.kind == CueKind.COUNTDOWN_GENERIC and not audio_corroborated:
        return BoundaryConfidence.LOW
    if cue.kind in _STRONG_CUE_KINDS:
        return BoundaryConfidence.HIGH
    if audio_corroborated:
        return BoundaryConfidence.HIGH
    if cue.confidence >= 0.95:
        return BoundaryConfidence.MEDIUM
    if cue.confidence >= 0.8:
        return BoundaryConfidence.MEDIUM
    return BoundaryConfidence.LOW


# Narrator cues that are HIGH confidence on their own — the narrator
# explicitly names a phase boundary that audio analysis can't always see.
_STRONG_CUE_KINDS = frozenset([
    CueKind.COUNTDOWN_END_ROUND_OPEN,
    CueKind.COUNTDOWN_END_FINAL_ROUND,
    CueKind.SIGH_OUT,
    CueKind.INHALE_CUE,
    CueKind.CLOSING_CUE,
    CueKind.INTRO_CUE,
    CueKind.TECHNIQUE_DESCRIPTION_CUE,
])


def _flatten_audio_edges(anchors: AudioAnchors) -> list[tuple[float, str]]:
    """Turn AudioAnchors into a sorted list of (time, edge_kind) candidates.

    Each silence_gap contributes two edges: silence_start and silence_end.
    Each speech_span contributes two edges: speech_start and speech_end.
    Each energy_shift contributes one edge tagged with its direction.
    """
    edges: list[tuple[float, str]] = []
    for s, e in anchors.silence_gaps:
        edges.append((s, "silence_start"))
        edges.append((e, "silence_end"))
    for s, e in anchors.speech_spans:
        edges.append((s, "speech_start"))
        edges.append((e, "speech_end"))
    for t, direction in anchors.energy_shifts:
        edges.append((t, f"energy_{direction}"))
    edges.sort(key=lambda x: x[0])
    return edges


def _nearest_edge(
    target_time: float,
    edge_times: list[float],
    tolerance_seconds: float,
) -> int | None:
    """Index of the nearest edge to `target_time` within tolerance, or None."""
    if not edge_times:
        return None
    pos = bisect.bisect_left(edge_times, target_time)
    candidates: list[tuple[float, int]] = []
    if pos < len(edge_times):
        candidates.append((abs(edge_times[pos] - target_time), pos))
    if pos > 0:
        candidates.append((abs(edge_times[pos - 1] - target_time), pos - 1))
    if not candidates:
        return None
    dist, idx = min(candidates)
    if dist > tolerance_seconds:
        return None
    return idx


def _dedup_boundaries(
    sorted_candidates: list[JointBoundary],
    dedup_seconds: float,
    stats: ReconcileStats,
) -> list[JointBoundary]:
    """Merge candidates closer than `dedup_seconds`, keeping the highest-
    confidence one and unioning the cue evidence."""
    if not sorted_candidates:
        return []
    merged: list[JointBoundary] = []
    cluster: list[JointBoundary] = [sorted_candidates[0]]

    for b in sorted_candidates[1:]:
        if b.time - cluster[-1].time <= dedup_seconds:
            cluster.append(b)
            stats.deduplicated += 1
        else:
            merged.append(_collapse(cluster))
            cluster = [b]
    merged.append(_collapse(cluster))
    return merged


_CONF_RANK = {
    BoundaryConfidence.HIGH: 3,
    BoundaryConfidence.MEDIUM: 2,
    BoundaryConfidence.LOW: 1,
}


def _collapse(cluster: list[JointBoundary]) -> JointBoundary:
    if len(cluster) == 1:
        return cluster[0]
    # Pick the highest-confidence boundary as the anchor for `time`.
    primary = max(cluster, key=lambda b: _CONF_RANK[b.confidence])
    all_kinds: list[str] = []
    cue_times: list[float] = []
    round_idx: int | None = primary.round_index
    for b in cluster:
        for k in b.cue_kinds:
            if k not in all_kinds:
                all_kinds.append(k)
        cue_times.extend(b.cue_times)
        if round_idx is None and b.round_index is not None:
            round_idx = b.round_index
    audio_ev = primary.audio_evidence
    raw_text = " | ".join(dict.fromkeys(b.raw_text for b in cluster if b.raw_text))
    return JointBoundary(
        time=primary.time,
        confidence=primary.confidence,
        cue_kinds=tuple(all_kinds),
        audio_evidence=audio_ev,
        raw_text=raw_text,
        cue_times=tuple(cue_times),
        audio_time=primary.audio_time,
        round_index=round_idx,
    )
