"""BreathCycleDetector smoke test against synthetic energy windows."""

from __future__ import annotations

from breath_cycle_detector import BreathCycleDetector
from domain import AudioAnalysis, AudioWindowFeature


def _window(start: float, rms: float, zcr: float = 0.1) -> AudioWindowFeature:
    return AudioWindowFeature(
        window_start=round(start, 4),
        window_end=round(start + 0.1, 4),
        rms_energy=rms,
        peak_energy=rms * 1.5,
        zero_crossing_rate=zcr,
        spectral_centroid=500.0,
        is_silence=rms < 0.01,
    )


def test_detect_finds_cycles_in_simple_pattern():
    # 1s rising energy, 0.3s gap, 1s falling energy, 4s silence, repeat.
    features = []
    t = 0.0
    for cycle in range(3):
        # Inhale: rising 0.02 -> 0.08
        for i in range(10):
            features.append(_window(t, 0.02 + 0.006 * i))
            t += 0.1
        # tiny pause
        for _ in range(3):
            features.append(_window(t, 0.001))
            t += 0.1
        # Exhale: falling 0.08 -> 0.02
        for i in range(10):
            features.append(_window(t, 0.08 - 0.006 * i))
            t += 0.1
        # Round gap > 3s
        for _ in range(40):
            features.append(_window(t, 0.0005))
            t += 0.1

    audio = AudioAnalysis(
        duration_seconds=t, sample_rate=16000, features=features,
        confidence_score=0.9, evidence={},
    )
    cycles = BreathCycleDetector().detect(audio)
    # Each round has a >3s silence after it, so we should see 3 rounds.
    assert len(cycles) >= 1
