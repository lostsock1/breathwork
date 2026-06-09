"""Cross-validator: audit LLM-asserted sections against raw audio.

For each section the LLM produced, this checks the audio inside the section's
time window and emits an AudioValidation record with:

  - check_kind: what we measured
  - expected:   what the LLM said
  - observed:   what the audio shows
  - match_score: 0..1
  - flags:      ["match"] | ["marginal"] | ["mismatch"] | ["no_audio_evidence"]

Validation never mutates the SessionAnalysis. It produces evidence that the DB
exposes for downstream confidence weighting.

Speech detection: thresholds are calibrated against the WHOLE-SESSION audio,
not per-section. This lets sub-sections with quieter music (retentions) not
trip a recalibration where "music = loud."

Checks per section type:
  round_retention      -> retention_duration (longest no-speech span)
                          section_speech_ratio (should be low)
  round_active         -> active_breath_count (energy pulses)
                          section_speech_ratio (informational)
  round_recovery_breath-> recovery_breath_cycle
  post_hold_rest       -> silence_window (no-speech ratio)
  others               -> section_speech_ratio
"""

from __future__ import annotations

import numpy as np

from breath_cycle_detector import BreathCycleDetector
from domain import (
    AudioAnalysis,
    AudioCycle,
    AudioValidation,
    AudioWindowFeature,
    SectionType,
    SessionAnalysis,
    SessionSection,
    ValidationFlag,
    ValidationKind,
)
from speech_detector import SpeechDetector


class CrossValidator:
    def __init__(
        self,
        *,
        cycle_detector: BreathCycleDetector | None = None,
        speech_detector: SpeechDetector | None = None,
        retention_tolerance_seconds: float = 7.0,
        active_breath_tolerance_pct: float = 0.35,
        no_speech_ratio_min_for_retention: float = 0.6,
    ) -> None:
        self.cycle_detector = cycle_detector or BreathCycleDetector()
        self.speech = speech_detector or SpeechDetector()
        self.retention_tolerance_seconds = retention_tolerance_seconds
        self.active_breath_tolerance_pct = active_breath_tolerance_pct
        self.no_speech_ratio_min_for_retention = no_speech_ratio_min_for_retention

    def validate(
        self, analysis: SessionAnalysis, audio: AudioAnalysis
    ) -> list[AudioValidation]:
        if not audio.features:
            return []

        thresholds = self.speech.thresholds(audio.features)
        cycles = self.cycle_detector.detect(audio)

        results: list[AudioValidation] = []
        for section in analysis.sections:
            window = _features_in_window(audio.features, section.start_time, section.end_time)
            if not window:
                results.append(_no_audio(section, ValidationKind.SECTION_ENERGY))
                continue
            results.extend(self._validate_section(section, window, cycles, thresholds))
        return results

    def _validate_section(
        self,
        section: SessionSection,
        window: list[AudioWindowFeature],
        cycles: list[AudioCycle],
        thresholds: tuple[float, float],
    ) -> list[AudioValidation]:
        if section.section_type == SectionType.ROUND_RETENTION:
            return [
                self._check_retention_duration(section, window, thresholds),
                self._check_section_speech_ratio(section, window, thresholds, mode="quiet"),
            ]
        if section.section_type in (SectionType.ROUND_ACTIVE, SectionType.ROUND_ACTIVE_DOUBLE):
            return [
                self._check_active_breath_count(section, window, cycles),
                self._check_section_speech_ratio(section, window, thresholds, mode="active"),
            ]
        if section.section_type == SectionType.ROUND_RECOVERY_BREATH:
            return [self._check_recovery_breath(section, window, cycles)]
        if section.section_type == SectionType.POST_HOLD_REST:
            return [self._check_silence_window(section, window, thresholds)]
        return [self._check_section_speech_ratio(section, window, thresholds, mode="any")]

    # ── Specific checks ─────────────────────────────────────────────

    def _check_retention_duration(
        self,
        section: SessionSection,
        window: list[AudioWindowFeature],
        thresholds: tuple[float, float],
    ) -> AudioValidation:
        observed = self.speech.longest_no_speech_span_seconds(window, thresholds=thresholds)
        expected = float(section.intended_duration or section.duration_seconds)

        delta = abs(observed - expected)
        match_score = max(0.0, 1.0 - delta / max(expected, 1.0))

        if delta <= self.retention_tolerance_seconds:
            flag = ValidationFlag.MATCH
        elif delta <= self.retention_tolerance_seconds * 2:
            flag = ValidationFlag.MARGINAL
        else:
            flag = ValidationFlag.MISMATCH

        return AudioValidation(
            section_index=section.index,
            check_kind=ValidationKind.RETENTION_DURATION,
            expected={"duration_seconds": round(expected, 3)},
            observed={
                "longest_no_speech_span_seconds": round(observed, 3),
                "quiet_floor_rms": round(thresholds[0], 6),
                "loud_floor_rms": round(thresholds[1], 6),
            },
            match_score=round(match_score, 4),
            flags=[flag],
        )

    def _check_active_breath_count(
        self,
        section: SessionSection,
        window: list[AudioWindowFeature],
        cycles: list[AudioCycle],
    ) -> AudioValidation:
        observed_inhales = sum(
            1 for c in cycles for p in c.phases
            if p.phase == "inhale" and section.start_time <= p.start_time < section.end_time
        )
        pulses = _energy_pulse_count(window)

        expected = section.intended_breath_count
        if expected is None:
            return AudioValidation(
                section_index=section.index,
                check_kind=ValidationKind.ACTIVE_BREATH_COUNT,
                expected={"breath_count": None},
                observed={"detected_inhales": observed_inhales, "energy_pulses": pulses},
                match_score=0.5,
                flags=[ValidationFlag.NO_AUDIO_EVIDENCE if pulses == 0 else ValidationFlag.MARGINAL],
            )

        delta_pct = abs(observed_inhales - expected) / max(expected, 1)
        if delta_pct <= self.active_breath_tolerance_pct:
            flag = ValidationFlag.MATCH
        elif delta_pct <= self.active_breath_tolerance_pct * 2:
            flag = ValidationFlag.MARGINAL
        else:
            flag = ValidationFlag.MISMATCH

        return AudioValidation(
            section_index=section.index,
            check_kind=ValidationKind.ACTIVE_BREATH_COUNT,
            expected={"breath_count": expected},
            observed={"detected_inhales": observed_inhales, "energy_pulses": pulses},
            match_score=round(max(0.0, 1.0 - delta_pct), 4),
            flags=[flag],
        )

    def _check_recovery_breath(
        self,
        section: SessionSection,
        window: list[AudioWindowFeature],
        cycles: list[AudioCycle],
    ) -> AudioValidation:
        phases_in_window: list[str] = []
        for c in cycles:
            for p in c.phases:
                if section.start_time <= p.start_time < section.end_time:
                    phases_in_window.append(p.phase)

        inhales = phases_in_window.count("inhale")
        exhales = phases_in_window.count("exhale")

        if inhales >= 1 and exhales >= 1:
            flag = ValidationFlag.MATCH
            score = 1.0
        elif inhales + exhales >= 1:
            flag = ValidationFlag.MARGINAL
            score = 0.5
        else:
            flag = ValidationFlag.NO_AUDIO_EVIDENCE
            score = 0.0

        return AudioValidation(
            section_index=section.index,
            check_kind=ValidationKind.RECOVERY_BREATH_CYCLE,
            expected={"inhales": 1, "exhales": 1},
            observed={
                "inhales": inhales,
                "exhales": exhales,
                "phases": phases_in_window,
            },
            match_score=score,
            flags=[flag],
        )

    def _check_silence_window(
        self,
        section: SessionSection,
        window: list[AudioWindowFeature],
        thresholds: tuple[float, float],
    ) -> AudioValidation:
        ratio = self.speech.non_speech_ratio(window, thresholds=thresholds)

        if ratio >= 0.7:
            flag = ValidationFlag.MATCH
        elif ratio >= 0.4:
            flag = ValidationFlag.MARGINAL
        else:
            flag = ValidationFlag.MISMATCH

        return AudioValidation(
            section_index=section.index,
            check_kind=ValidationKind.SILENCE_WINDOW,
            expected={"non_speech_ratio_min": 0.7},
            observed={"non_speech_ratio": round(ratio, 4)},
            match_score=round(min(1.0, ratio / 0.7), 4),
            flags=[flag],
        )

    def _check_section_speech_ratio(
        self,
        section: SessionSection,
        window: list[AudioWindowFeature],
        thresholds: tuple[float, float],
        *,
        mode: str,
    ) -> AudioValidation:
        speech_ratio = self.speech.speech_ratio(window, thresholds=thresholds)
        non_speech_ratio = 1.0 - speech_ratio
        energies = np.array([f.rms_energy for f in window])
        mean_e = float(np.mean(energies))

        if mode == "quiet":
            flag = (ValidationFlag.MATCH if non_speech_ratio >= self.no_speech_ratio_min_for_retention
                    else ValidationFlag.MARGINAL if non_speech_ratio >= 0.4
                    else ValidationFlag.MISMATCH)
            expected = {"non_speech_ratio_min": self.no_speech_ratio_min_for_retention}
        elif mode == "active":
            # Active rounds should have lots of LOUD energy (speech or breath); the
            # speech sub-classification is informational, not a fail condition.
            loud_ratio = _loud_ratio(self.speech, window, thresholds)
            flag = (ValidationFlag.MATCH if loud_ratio > 0.5
                    else ValidationFlag.MARGINAL if loud_ratio > 0.25
                    else ValidationFlag.MISMATCH)
            expected = {"loud_ratio_min": 0.5}
            return AudioValidation(
                section_index=section.index,
                check_kind=ValidationKind.SECTION_ENERGY,
                expected=expected,
                observed={
                    "loud_ratio": round(loud_ratio, 4),
                    "speech_ratio": round(speech_ratio, 4),
                    "mean_rms": round(mean_e, 6),
                },
                match_score=1.0 if flag == ValidationFlag.MATCH else (0.5 if flag == ValidationFlag.MARGINAL else 0.0),
                flags=[flag],
            )
        else:
            flag = ValidationFlag.MATCH
            expected = {}

        return AudioValidation(
            section_index=section.index,
            check_kind=ValidationKind.SECTION_ENERGY,
            expected=expected,
            observed={
                "speech_ratio": round(speech_ratio, 4),
                "non_speech_ratio": round(non_speech_ratio, 4),
                "mean_rms": round(mean_e, 6),
            },
            match_score=1.0 if flag == ValidationFlag.MATCH else (0.5 if flag == ValidationFlag.MARGINAL else 0.0),
            flags=[flag],
        )


# ── Helpers ────────────────────────────────────────────────────────


def _features_in_window(
    features: list[AudioWindowFeature], start: float, end: float
) -> list[AudioWindowFeature]:
    return [f for f in features if f.window_end > start and f.window_start < end]


def _energy_pulse_count(window: list[AudioWindowFeature]) -> int:
    if len(window) < 3:
        return 0
    energies = np.array([f.rms_energy for f in window])
    median = float(np.median(energies))
    above = energies > median
    return int(np.sum(np.diff(above.astype(int)) > 0))


def _loud_ratio(
    detector: SpeechDetector,
    window: list[AudioWindowFeature],
    thresholds: tuple[float, float],
) -> float:
    from speech_detector import LOUD
    labels = detector.classify(window, thresholds=thresholds)
    if not labels:
        return 0.0
    return sum(1 for lab in labels if lab == LOUD) / len(labels)


def _no_audio(section: SessionSection, kind: str) -> AudioValidation:
    return AudioValidation(
        section_index=section.index,
        check_kind=kind,
        expected={},
        observed={"reason": "no_features_in_window"},
        match_score=0.0,
        flags=[ValidationFlag.NO_AUDIO_EVIDENCE],
    )
