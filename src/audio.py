"""Audio analysis via ffmpeg/ffprobe subprocess calls.

Produces per-window features (RMS energy, peak energy, ZCR, spectral centroid)
that the cross-validator uses to corroborate LLM-asserted sections. The audio
analyzer is no longer a "primary" detector — its job is to provide measurable
ground truth that the validator can compare against narration.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from domain import AudioAnalysis, AudioWindowFeature


class AudioToolError(RuntimeError):
    """Raised when ffmpeg/ffprobe is unavailable or fails."""


class AudioAnalyzer:
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        window_seconds: float = 0.1,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
    ) -> None:
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    def analyze(self, path: Path) -> AudioAnalysis:
        path = Path(path)
        duration = self.duration(path)
        samples = self._decode(path)
        features = self._features(samples)
        confidence = self._confidence(features, duration)

        return AudioAnalysis(
            duration_seconds=round(duration, 4),
            sample_rate=self.sample_rate,
            features=features,
            confidence_score=round(confidence, 4),
            evidence={"window_count": len(features)},
        )

    def duration(self, path: Path) -> float:
        cmd = [
            self.ffprobe_bin,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except FileNotFoundError as exc:
            raise AudioToolError(f"ffprobe not found: {self.ffprobe_bin}") from exc
        except subprocess.CalledProcessError as exc:
            raise AudioToolError(f"ffprobe failed: {exc.stderr}") from exc

        data = json.loads(result.stdout)
        try:
            return float(data["format"]["duration"])
        except (KeyError, ValueError, TypeError) as exc:
            raise AudioToolError("Could not parse duration from ffprobe output") from exc

    def _decode(self, path: Path) -> np.ndarray:
        cmd = [
            self.ffmpeg_bin,
            "-v", "error",
            "-i", str(path),
            "-ac", "1",
            "-ar", str(self.sample_rate),
            "-f", "f32le",
            "-",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, check=True)
        except FileNotFoundError as exc:
            raise AudioToolError(f"ffmpeg not found: {self.ffmpeg_bin}") from exc
        except subprocess.CalledProcessError as exc:
            raise AudioToolError(
                f"ffmpeg decode failed: {exc.stderr.decode(errors='replace')}"
            ) from exc

        raw = result.stdout
        if not raw:
            raise AudioToolError("ffmpeg produced no audio data")
        return np.frombuffer(raw, dtype=np.float32)

    def _features(self, samples: np.ndarray) -> list[AudioWindowFeature]:
        window_size = int(self.sample_rate * self.window_seconds)
        if window_size <= 0 or len(samples) == 0:
            return []

        features: list[AudioWindowFeature] = []
        n_windows = len(samples) // window_size

        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            window = samples[start:end]

            rms = float(np.sqrt(np.mean(window ** 2)))
            peak = float(np.max(np.abs(window)))

            signs = np.sign(window)
            for j in range(1, len(signs)):
                if signs[j] == 0:
                    signs[j] = signs[j - 1]
            crossings = int(np.sum(np.abs(np.diff(signs)) > 0))
            zcr = crossings / len(window)

            spectrum = np.abs(np.fft.rfft(window))
            freqs = np.fft.rfftfreq(len(window), d=1.0 / self.sample_rate)
            spectral_sum = float(np.sum(spectrum))
            spectral_centroid = (
                float(np.sum(freqs * spectrum) / spectral_sum) if spectral_sum > 0 else 0.0
            )

            t_start = start / self.sample_rate
            t_end = end / self.sample_rate

            features.append(AudioWindowFeature(
                window_start=round(t_start, 4),
                window_end=round(t_end, 4),
                rms_energy=round(rms, 6),
                peak_energy=round(peak, 6),
                zero_crossing_rate=round(zcr, 6),
                spectral_centroid=round(spectral_centroid, 2),
                is_silence=(rms < 0.01),
            ))

        return features

    def _confidence(
        self, features: list[AudioWindowFeature], duration: float
    ) -> float:
        if not features or duration <= 0:
            return 0.0
        expected = duration / self.window_seconds
        coverage = min(len(features) / max(expected, 1), 1.0)
        non_silent = sum(1 for f in features if not f.is_silence)
        signal_ratio = non_silent / len(features)
        return min(max(0.5 * coverage + 0.5 * signal_ratio, 0.0), 1.0)
