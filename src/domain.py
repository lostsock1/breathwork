"""Domain types for the breathwork analysis pipeline (v2).

Two analysis streams converge here:

  LLM analyst  -> SessionAnalysis (SessionSection[], PhaseSpec[], TermDefinition[])
  Audio        -> AudioAnalysis, AudioWindowFeature, AudioCycle, AudioPhase
  Validator    -> AudioValidation[] (per section)

All dataclasses are frozen. State changes go through repository methods.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ── Status / enum-like constants ────────────────────────────────────


class PairStatus:
    PARSED = "parsed"
    PENDING_REVIEW = "pending_review"
    FAILED = "failed"
    MISSING_PAIR = "missing_pair"
    SKIPPED = "skipped"


class SectionType:
    INTRO = "intro"
    TECHNIQUE_DESCRIPTION = "technique_description"
    ROUND_ACTIVE = "round_active"
    ROUND_ACTIVE_DOUBLE = "round_active_double"
    ROUND_RETENTION = "round_retention"
    ROUND_EXHALE = "round_exhale"
    POST_HOLD_REST = "post_hold_rest"
    ROUND_RECOVERY_BREATH = "round_recovery_breath"
    TRANSITION = "transition"
    CLOSING = "closing"

    ALL = (
        INTRO,
        TECHNIQUE_DESCRIPTION,
        ROUND_ACTIVE,
        ROUND_ACTIVE_DOUBLE,
        ROUND_RETENTION,
        ROUND_EXHALE,
        POST_HOLD_REST,
        ROUND_RECOVERY_BREATH,
        TRANSITION,
        CLOSING,
    )


class PhaseKind:
    INHALE = "inhale"
    EXHALE = "exhale"
    HOLD = "hold"
    BOTTOM_HOLD = "bottom_hold"
    ACTIVE_BREATHING = "active_breathing"
    RECOVERY_BREATH = "recovery_breath"
    REST = "rest"

    ALL = (INHALE, EXHALE, HOLD, BOTTOM_HOLD, ACTIVE_BREATHING, RECOVERY_BREATH, REST)


class TechniqueFamily:
    WIM_HOF_STYLE = "wim_hof_style"
    BOX_BREATHING = "box_breathing"
    FOUR_SEVEN_EIGHT = "4-7-8"
    PRANAYAMA = "pranayama"
    KAPALABHATI = "kapalabhati"
    UJJAYI = "ujjayi"
    COHERENT = "coherent"
    ALTERNATE_NOSTRIL = "alternate_nostril"
    FREEFORM = "freeform"
    OTHER = "other"


class Intent:
    ENERGIZING = "energizing"
    CALMING = "calming"
    BALANCING = "balancing"
    FOCUS = "focus"
    PREPARATION = "preparation"
    OTHER = "other"


class ValidationKind:
    RETENTION_DURATION = "retention_duration"
    ACTIVE_BREATH_COUNT = "active_breath_count"
    RECOVERY_BREATH_CYCLE = "recovery_breath_cycle"
    SILENCE_WINDOW = "silence_window"
    SECTION_ENERGY = "section_energy"
    # Boundary-evidence validations produced by narrator-cue / joint-boundary
    # reconciliation against the LLM's section boundaries.
    BOUNDARY_NARRATOR_DRIFT = "boundary_narrator_drift"
    BOUNDARY_MISSING = "boundary_missing"
    BOUNDARY_UNSUPPORTED = "boundary_unsupported"
    NARRATOR_DURATION_VS_AUDIO = "narrator_duration_vs_audio"


class ValidationFlag:
    MATCH = "match"
    MARGINAL = "marginal"
    MISMATCH = "mismatch"
    NO_AUDIO_EVIDENCE = "no_audio_evidence"


# ── File pair / progress ────────────────────────────────────────────


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True)
class FilePair:
    basename: str
    audio_path: Path
    vtt_path: Path
    audio_hash: str
    vtt_hash: str

    @property
    def pair_hash(self) -> str:
        return f"{self.audio_hash}:{self.vtt_hash}"


@dataclass(frozen=True)
class MissingPair:
    basename: str
    audio_path: Path | None
    vtt_path: Path | None


# ── Audio analysis ──────────────────────────────────────────────────


@dataclass(frozen=True)
class AudioWindowFeature:
    window_start: float
    window_end: float
    rms_energy: float
    peak_energy: float
    zero_crossing_rate: float
    spectral_centroid: float
    is_silence: bool


@dataclass(frozen=True)
class AudioAnalysis:
    duration_seconds: float
    sample_rate: int
    features: list[AudioWindowFeature]
    confidence_score: float
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioPhase:
    phase: str
    start_time: float
    end_time: float
    mean_energy: float
    mean_zcr: float
    spectral_centroid: float
    energy_direction: str  # "rising" | "falling" | "stable"


@dataclass(frozen=True)
class AudioCycle:
    round_index: int
    phases: list[AudioPhase]
    total_duration: float
    tempo_bpm: float
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)


# ── LLM analyst output ──────────────────────────────────────────────


@dataclass(frozen=True)
class PhaseSpec:
    """One phase of the intended round pattern."""
    phase: str
    duration_seconds: float | None
    breath_count: int | None
    modifiers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SessionSection:
    """One contiguous section of the session, classified by the LLM."""
    index: int
    section_type: str
    round_index: int | None
    start_time: float
    end_time: float
    intended_duration: float | None
    intended_breath_count: int | None
    modifiers: list[str]
    narrative_summary: str
    quoted_cues: list[str]
    confidence: float

    @property
    def duration_seconds(self) -> float:
        return round(max(0.0, self.end_time - self.start_time), 3)


@dataclass(frozen=True)
class TermDefinition:
    term: str
    definition: str
    symbol: str | None = None


@dataclass(frozen=True)
class SessionAnalysis:
    """Full LLM-produced analysis of one session."""
    technique_family: str
    technique_name: str
    canonical_notation: str
    intent: str
    intended_rounds: int
    intended_round_pattern: list[PhaseSpec]
    sections: list[SessionSection]
    posture_cues: list[str]
    safety_notes: list[str]
    contraindications: list[str]
    closing_message: str
    terms_used: list[TermDefinition]
    confidence: float
    confidence_rationale: str
    # provenance
    model: str
    prompt_hash: str
    raw_response: str

    @property
    def started_at(self) -> float:
        return self.sections[0].start_time if self.sections else 0.0

    @property
    def ended_at(self) -> float:
        return self.sections[-1].end_time if self.sections else 0.0

    @property
    def duration_seconds(self) -> float:
        return round(max(0.0, self.ended_at - self.started_at), 3)


# ── Cross-validation ────────────────────────────────────────────────


@dataclass(frozen=True)
class AudioValidation:
    """Audio-side check of one LLM-asserted section."""
    section_index: int
    check_kind: str
    expected: dict[str, Any]
    observed: dict[str, Any]
    match_score: float
    flags: list[str]


# ── Rhythm analysis ─────────────────────────────────────────────────


@dataclass(frozen=True)
class PhaseRhythm:
    phase: str
    intended_duration: float
    actual_duration: float

    @property
    def deviation_seconds(self) -> float:
        return round(self.actual_duration - self.intended_duration, 3)

    @property
    def deviation_pct(self) -> float:
        if self.intended_duration == 0:
            return 0.0
        return round(abs(self.deviation_seconds) / self.intended_duration * 100, 2)


@dataclass(frozen=True)
class RoundRhythm:
    round_index: int
    active_duration: float
    retention_duration: float
    recovery_duration: float
    breath_count_observed: int
    breath_count_intended: int | None
    active_bpm: float


@dataclass(frozen=True)
class SessionRhythmMetrics:
    overall_bpm: float
    round_count: int
    round_durations: list[float]
    round_consistency: float
    acceleration: str  # "accelerating" | "decelerating" | "steady" | "variable"
    phase_ratio: str
    intended_total_duration: float
    actual_total_duration: float


@dataclass(frozen=True)
class RhythmAnalysis:
    session_id: int
    phase_rhythms: list[PhaseRhythm]
    round_rhythms: list[RoundRhythm]
    session_metrics: SessionRhythmMetrics
    section_breakdown: dict[str, Any]
    confidence_score: float
    evidence: dict[str, Any] = field(default_factory=dict)
