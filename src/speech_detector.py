"""Per-window energy classification: loud / background / quiet.

The audio cross-validator needs to detect *absence of narrator speech*, not
mere silence. Guided breathwork sessions often have continuous background
music — under a raw silence threshold, a 30-second retention with music looks
identical to active narration.

We classify each window into one of three energy bands relative to the
session's own energy distribution:

  LOUD       -- well above session median (narration, forceful active breath)
  BACKGROUND -- moderate energy: ambient music, quiet breath sounds
  QUIET      -- below noise floor

Empirically (on guided-with-music sessions), narration sits at p70+ of the
session's RMS distribution and retention sections sit at p25-p50 (music
underneath but no voice). So we calibrate thresholds against the session's
own percentiles, not absolute levels.

To distinguish *speech* specifically from *forceful breathing* (both can be
LOUD), we use ZCR — narration has rapid fricative bursts (max ZCR > 0.10
within short windows), forceful breathing has more sustained moderate ZCR.
The `loud_kind` helper returns "speech" or "active_breath" for LOUD windows.
"""

from __future__ import annotations

import numpy as np

from domain import AudioWindowFeature


LOUD = "loud"
BACKGROUND = "background"
QUIET = "quiet"

# Sub-classification of LOUD windows.
SPEECH = "speech"
ACTIVE_BREATH = "active_breath"


class SpeechDetector:
    def __init__(
        self,
        *,
        smoothing_window: int = 10,         # 1.0s @ 100ms windows for ZCR pattern
        quiet_pct_of_median: float = 0.30,  # absolute floor
        quiet_floor_min_rms: float = 0.005,
        loud_pct_of_median: float = 0.75,   # at/above this -> LOUD
        loud_floor_min_rms: float = 0.04,
        min_run_windows: int = 3,
        # For loud sub-classification (speech vs active_breath):
        speech_zcr_burst_min: float = 0.15,
        speech_zcr_burst_window: int = 8,
    ) -> None:
        self.smoothing_window = smoothing_window
        self.quiet_pct_of_median = quiet_pct_of_median
        self.quiet_floor_min_rms = quiet_floor_min_rms
        self.loud_pct_of_median = loud_pct_of_median
        self.loud_floor_min_rms = loud_floor_min_rms
        self.min_run_windows = min_run_windows
        self.speech_zcr_burst_min = speech_zcr_burst_min
        self.speech_zcr_burst_window = speech_zcr_burst_window

    # ── Public ──────────────────────────────────────────────────────

    def thresholds(
        self, features: list[AudioWindowFeature]
    ) -> tuple[float, float]:
        """Compute (quiet_floor, loud_floor) RMS thresholds for *features*.

        Pass these to `classify()` / `loud_kinds()` when scoring a sub-slice
        so it shares the session's calibration instead of recomputing from
        the slice (which would mis-calibrate quiet sections)."""
        if not features:
            return self.quiet_floor_min_rms, self.loud_floor_min_rms
        energies = np.array([f.rms_energy for f in features])
        median = float(np.median(energies))
        quiet_floor = max(median * self.quiet_pct_of_median, self.quiet_floor_min_rms)
        loud_floor = max(median * self.loud_pct_of_median, self.loud_floor_min_rms)
        return quiet_floor, loud_floor

    def classify(
        self,
        features: list[AudioWindowFeature],
        *,
        thresholds: tuple[float, float] | None = None,
    ) -> list[str]:
        """Return one label per window: LOUD | BACKGROUND | QUIET."""
        if not features:
            return []
        quiet_floor, loud_floor = thresholds or self.thresholds(features)

        labels: list[str] = []
        for f in features:
            if f.rms_energy < quiet_floor:
                labels.append(QUIET)
            elif f.rms_energy >= loud_floor:
                labels.append(LOUD)
            else:
                labels.append(BACKGROUND)
        return self._smooth_runs(labels)

    def loud_kinds(
        self,
        features: list[AudioWindowFeature],
        *,
        thresholds: tuple[float, float] | None = None,
    ) -> list[str | None]:
        """For each LOUD window, return SPEECH or ACTIVE_BREATH; None elsewhere.

        Speech = fricative ZCR bursts within a ~0.8s rolling window.
        Active breath = sustained energy without such bursts.
        """
        labels = self.classify(features, thresholds=thresholds)
        zcrs = np.array([f.zero_crossing_rate for f in features])
        half = self.speech_zcr_burst_window // 2

        out: list[str | None] = []
        for i, lab in enumerate(labels):
            if lab != LOUD:
                out.append(None)
                continue
            lo = max(0, i - half)
            hi = min(len(features), i + half + 1)
            local_max = float(np.max(zcrs[lo:hi]))
            out.append(SPEECH if local_max > self.speech_zcr_burst_min else ACTIVE_BREATH)
        return out

    def longest_no_speech_span_seconds(
        self,
        features: list[AudioWindowFeature],
        *,
        thresholds: tuple[float, float] | None = None,
    ) -> float:
        """Length of longest contiguous run of NOT-LOUD-AND-SPEECH windows.

        Counts QUIET, BACKGROUND, and LOUD-but-active-breath as 'no speech.'
        Isolated speech windows shorter than `min_run_windows` get absorbed
        into surrounding non-speech runs (e.g. a single stray fricative-like
        ZCR spike in the middle of music shouldn't split a 30s retention).
        """
        if not features:
            return 0.0
        labels = self.classify(features, thresholds=thresholds)
        kinds = self.loud_kinds(features, thresholds=thresholds)

        is_speech = [labels[i] == LOUD and kinds[i] == SPEECH for i in range(len(features))]
        is_speech = self._smooth_bool_runs(is_speech)

        longest = 0.0
        current_start: float | None = None
        last_end: float | None = None

        for i, feat in enumerate(features):
            if is_speech[i]:
                if current_start is not None and last_end is not None:
                    span = last_end - current_start
                    if span > longest:
                        longest = span
                current_start = None
                last_end = None
            else:
                if current_start is None:
                    current_start = feat.window_start
                last_end = feat.window_end

        if current_start is not None and last_end is not None:
            span = last_end - current_start
            if span > longest:
                longest = span

        return longest

    def _smooth_bool_runs(self, flags: list[bool]) -> list[bool]:
        """Collapse short isolated True runs surrounded by False (and vice versa)."""
        if self.min_run_windows <= 1 or not flags:
            return flags
        out = list(flags)
        n = len(out)
        i = 0
        while i < n:
            j = i
            while j < n and out[j] == out[i]:
                j += 1
            run_len = j - i
            if run_len < self.min_run_windows and i > 0 and j < n:
                if out[i - 1] == out[j]:
                    neighbor = out[i - 1]
                    for k in range(i, j):
                        out[k] = neighbor
            i = j
        return out

    def speech_ratio(
        self,
        features: list[AudioWindowFeature],
        *,
        thresholds: tuple[float, float] | None = None,
    ) -> float:
        """Fraction of windows classified as SPEECH (LOUD with ZCR bursts)."""
        if not features:
            return 0.0
        labels = self.classify(features, thresholds=thresholds)
        kinds = self.loud_kinds(features, thresholds=thresholds)
        return sum(
            1 for lab, k in zip(labels, kinds) if lab == LOUD and k == SPEECH
        ) / len(labels)

    def non_speech_ratio(
        self,
        features: list[AudioWindowFeature],
        *,
        thresholds: tuple[float, float] | None = None,
    ) -> float:
        """Fraction of windows that are NOT speech."""
        return 1.0 - self.speech_ratio(features, thresholds=thresholds)

    # ── helpers ─────────────────────────────────────────────────────

    def _smooth_runs(self, labels: list[str]) -> list[str]:
        if self.min_run_windows <= 1 or not labels:
            return labels
        out = list(labels)
        n = len(out)
        i = 0
        while i < n:
            j = i
            while j < n and out[j] == out[i]:
                j += 1
            run_len = j - i
            if run_len < self.min_run_windows and i > 0 and j < n:
                if out[i - 1] == out[j]:
                    neighbor = out[i - 1]
                    for k in range(i, j):
                        out[k] = neighbor
            i = j
        return out
