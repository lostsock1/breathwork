"""Breath cycle detector from audio energy features."""

from __future__ import annotations

from typing import Any

import numpy as np

from domain import AudioAnalysis, AudioCycle, AudioPhase, AudioWindowFeature


class BreathCycleDetector:
    """Detect breath cycles from AudioAnalysis energy features.

    Three passes:
    1. Classify each window as speech/breath_sound/silence using adaptive thresholds.
    2. Consolidate adjacent same-class windows into segments.
    3. Detect cycles by pairing breath-sound regions and classifying phase by energy direction.
    """

    def __init__(
        self,
        smoothing_window: int = 3,
        min_segment_s: float = 0.1,
        max_cycle_gap_s: float = 8.0,
        round_split_gap_s: float = 3.0,
    ) -> None:
        self.smoothing_window = smoothing_window
        self.min_segment_s = min_segment_s
        self.max_cycle_gap_s = max_cycle_gap_s
        self.round_split_gap_s = round_split_gap_s

    def detect(self, audio: AudioAnalysis) -> list[AudioCycle]:
        features = audio.features
        if not features:
            return []

        classified = self._classify_windows(features)
        segments = self._consolidate_segments(features, classified)
        cycles = self._detect_cycles(features, segments)
        return cycles

    def _classify_windows(self, features: list[AudioWindowFeature]) -> list[str]:
        energies = np.array([f.rms_energy for f in features])
        zcrs = np.array([f.zero_crossing_rate for f in features])

        if len(energies) > self.smoothing_window:
            kernel = np.ones(self.smoothing_window) / self.smoothing_window
            smoothed = np.convolve(energies, kernel, mode="same")
        else:
            smoothed = energies

        median_energy = float(np.median(smoothed))
        median_zcr = float(np.median(zcrs))

        speech_energy_thresh = max(median_energy * 3.0, 0.03)
        speech_zcr_thresh = max(median_zcr * 1.5, 0.08)
        breath_energy_thresh = max(median_energy * 1.2, 0.005)
        breath_zcr_max = speech_zcr_thresh
        silence_thresh = max(median_energy * 0.8, 0.003)

        classified: list[str] = []
        for i, f in enumerate(features):
            e = smoothed[i]
            z = zcrs[i]
            if e > speech_energy_thresh and z > speech_zcr_thresh:
                classified.append("speech")
            elif e > silence_thresh and z < breath_zcr_max:
                classified.append("breath_sound")
            else:
                classified.append("silence")
        return classified

    def _consolidate_segments(
        self, features: list[AudioWindowFeature], classified: list[str]
    ) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        if not features:
            return segments

        current_class = classified[0]
        start_idx = 0
        for i in range(1, len(features)):
            if classified[i] != current_class:
                segments.append({
                    "class": current_class,
                    "start_time": features[start_idx].window_start,
                    "end_time": features[i - 1].window_end,
                    "indices": (start_idx, i - 1),
                })
                current_class = classified[i]
                start_idx = i
        segments.append({
            "class": current_class,
            "start_time": features[start_idx].window_start,
            "end_time": features[-1].window_end,
            "indices": (start_idx, len(features) - 1),
        })

        filtered = [s for s in segments if (s["end_time"] - s["start_time"]) >= self.min_segment_s]

        result: list[dict[str, Any]] = []
        for i, seg in enumerate(filtered):
            if (
                seg["class"] == "silence"
                and (seg["end_time"] - seg["start_time"]) < 0.5
                and i > 0 and i < len(filtered) - 1
                and filtered[i - 1]["class"] == "breath_sound"
                and filtered[i + 1]["class"] == "breath_sound"
            ):
                result.append({**seg, "class": "breath_sound"})
            else:
                result.append(seg)
        return result

    def _detect_cycles(
        self, features: list[AudioWindowFeature], segments: list[dict[str, Any]]
    ) -> list[AudioCycle]:
        cycles: list[AudioCycle] = []
        round_idx = 0
        cycle_phases: list[AudioPhase] = []

        breath_segs = [s for s in segments if s["class"] == "breath_sound"]
        for i, seg in enumerate(breath_segs):
            start_i, end_i = seg["indices"]
            seg_features = features[start_i:end_i + 1]
            if not seg_features:
                continue

            mean_energy = float(np.mean([f.rms_energy for f in seg_features]))
            mean_zcr = float(np.mean([f.zero_crossing_rate for f in seg_features]))
            mean_centroid = float(np.mean([f.spectral_centroid for f in seg_features]))

            half = len(seg_features) // 2
            if half >= 2:
                first_half = float(np.mean([f.rms_energy for f in seg_features[:half]]))
                second_half = float(np.mean([f.rms_energy for f in seg_features[half:]]))
                ratio = second_half / max(first_half, 0.0001)
                if ratio > 1.15:
                    direction = "rising"
                elif ratio < 0.85:
                    direction = "falling"
                else:
                    direction = "stable"
            else:
                direction = "stable"

            if direction == "rising":
                phase = "inhale"
            elif direction == "falling":
                phase = "exhale"
            else:
                phase = "hold"

            audio_phase = AudioPhase(
                phase=phase,
                start_time=round(seg["start_time"], 4),
                end_time=round(seg["end_time"], 4),
                mean_energy=round(mean_energy, 6),
                mean_zcr=round(mean_zcr, 6),
                spectral_centroid=round(mean_centroid, 2),
                energy_direction=direction,
            )
            cycle_phases.append(audio_phase)

            end_round = False
            if i + 1 < len(breath_segs):
                gap = breath_segs[i + 1]["start_time"] - seg["end_time"]
                if gap > self.round_split_gap_s:
                    end_round = True
            else:
                end_round = True

            if end_round and cycle_phases:
                total_duration = sum(p.end_time - p.start_time for p in cycle_phases)
                inhale_count = sum(1 for p in cycle_phases if p.phase == "inhale")
                tempo = (inhale_count / max(total_duration, 0.001)) * 60 if total_duration > 0 else 0.0
                confidence = min(0.95, 0.5 + 0.1 * len(cycle_phases))

                cycles.append(AudioCycle(
                    round_index=round_idx,
                    phases=list(cycle_phases),
                    total_duration=round(total_duration, 4),
                    tempo_bpm=round(tempo, 2),
                    confidence=round(confidence, 4),
                    evidence={"segment_count": len(cycle_phases), "detector": "energy_envelope"},
                ))
                round_idx += 1
                cycle_phases = []

        return cycles
