"""Extract acoustic anchors from audio features for LLM prompt grounding.

Produces a compact text summary of speech/silence boundaries that the LLM can
use to anchor its section timestamps to real acoustic events. This is NOT
detection — it's evidence the LLM must reconcile with the transcript.

Three kinds of anchors:
  1. SPEECH_SPAN — contiguous narrator speech (LOUD + ZCR bursts)
  2. SILENCE_GAP — contiguous non-speech (retention, active breathing silence)
  3. ENERGY_SHIFT — abrupt energy transitions (phase boundaries)
"""

from __future__ import annotations

from dataclasses import dataclass

from domain import AudioAnalysis, AudioWindowFeature
from speech_detector import SpeechDetector


@dataclass(frozen=True)
class AudioAnchors:
    """Compact acoustic anchor summary for the LLM prompt."""
    speech_spans: list[tuple[float, float]]    # (start, end) of speech regions
    silence_gaps: list[tuple[float, float]]    # (start, end) of non-speech regions > 2s
    energy_shifts: list[tuple[float, str]]     # (time, "rise"|"drop") transitions


def extract_anchors(
    audio: AudioAnalysis,
    *,
    min_silence_gap_seconds: float = 2.0,
    min_speech_gap_seconds: float = 0.3,
    energy_shift_factor: float = 2.5,
    detector: SpeechDetector | None = None,
) -> AudioAnchors:
    """Extract acoustic anchors from pre-analyzed audio features."""
    features = audio.features
    if not features:
        return AudioAnchors([], [], [])

    det = detector or SpeechDetector()
    thresholds = det.thresholds(features)
    labels = det.classify(features, thresholds=thresholds)
    kinds = det.loud_kinds(features, thresholds=thresholds)

    is_speech = [
        labels[i] == "loud" and kinds[i] == "speech"
        for i in range(len(features))
    ]

    speech_spans = _find_spans(features, is_speech, min_speech_gap_seconds)
    silence_gaps = _find_spans(features, [not s for s in is_speech], min_silence_gap_seconds)
    energy_shifts = _find_energy_shifts(features, energy_shift_factor)

    return AudioAnchors(
        speech_spans=speech_spans,
        silence_gaps=silence_gaps,
        energy_shifts=energy_shifts,
    )


def format_anchors(anchors: AudioAnchors) -> str:
    """Format anchors as a compact text block for the LLM prompt."""
    lines: list[str] = []

    if anchors.silence_gaps:
        lines.append("SILENCE GAPS (non-speech regions >= 2s — likely retentions or active breathing):")
        for start, end in anchors.silence_gaps:
            dur = end - start
            lines.append(f"  {start:.1f}s - {end:.1f}s  ({dur:.1f}s)")
        lines.append("")

    if anchors.energy_shifts:
        lines.append("ENERGY SHIFTS (abrupt transitions — likely phase boundaries):")
        for t, direction in anchors.energy_shifts:
            lines.append(f"  {t:.1f}s  {direction}")
        lines.append("")

    if anchors.speech_spans:
        lines.append("SPEECH SPANS (narrator talking):")
        for start, end in anchors.speech_spans:
            dur = end - start
            lines.append(f"  {start:.1f}s - {end:.1f}s  ({dur:.1f}s)")
        lines.append("")

    return "\n".join(lines) if lines else "No significant acoustic features detected."


# ── Helpers ──────────────────────────────────────────────────────────


def _find_spans(
    features: list[AudioWindowFeature],
    flags: list[bool],
    min_duration: float,
) -> list[tuple[float, float]]:
    """Find contiguous spans where flags are True, >= min_duration."""
    spans: list[tuple[float, float]] = []
    if not features or not flags:
        return spans

    start: float | None = None
    last_end: float | None = None

    for i, flag in enumerate(flags):
        if flag:
            if start is None:
                start = features[i].window_start
            last_end = features[i].window_end
        else:
            if start is not None and last_end is not None:
                if last_end - start >= min_duration:
                    spans.append((round(start, 1), round(last_end, 1)))
            start = None
            last_end = None

    # Close final span
    if start is not None and last_end is not None:
        if last_end - start >= min_duration:
            spans.append((round(start, 1), round(last_end, 1)))

    return spans


def _find_energy_shifts(
    features: list[AudioWindowFeature],
    factor: float,
) -> list[tuple[float, str]]:
    """Detect abrupt energy rises/drops using a rolling median comparison."""
    if len(features) < 20:
        return []

    import numpy as np

    energies = np.array([f.rms_energy for f in features])
    window = 20  # 2 seconds of 100ms windows
    shifts: list[tuple[float, str]] = []

    for i in range(window, len(energies) - window):
        before = np.median(energies[i - window:i])
        after = np.median(energies[i:i + window])

        if before > 0 and after > 0:
            ratio = after / before
            if ratio >= factor:
                shifts.append((round(features[i].window_start, 1), "rise"))
            elif ratio <= 1.0 / factor:
                shifts.append((round(features[i].window_start, 1), "drop"))

    # Deduplicate: keep only one shift per 2-second window
    deduped: list[tuple[float, str]] = []
    for t, d in shifts:
        if not deduped or t - deduped[-1][0] >= 2.0:
            deduped.append((t, d))

    return deduped
