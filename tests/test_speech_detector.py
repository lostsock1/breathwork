"""SpeechDetector: synthetic + (when ffmpeg present) real-audio coverage."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from audio import AudioAnalyzer
from domain import AudioWindowFeature
from speech_detector import (
    ACTIVE_BREATH,
    BACKGROUND,
    LOUD,
    QUIET,
    SPEECH,
    SpeechDetector,
)


def _window(start: float, rms: float, zcr: float) -> AudioWindowFeature:
    return AudioWindowFeature(
        window_start=round(start, 4),
        window_end=round(start + 0.1, 4),
        rms_energy=rms,
        peak_energy=rms * 1.5,
        zero_crossing_rate=zcr,
        spectral_centroid=1500.0,
        is_silence=rms < 0.01,
    )


def _speech_like(start: float, length_s: float) -> list[AudioWindowFeature]:
    """Loud + frequent ZCR bursts (fricatives)."""
    rng = np.random.default_rng(seed=int(start * 10))
    n = int(length_s / 0.1)
    out = []
    for i in range(n):
        rms = float(rng.uniform(0.10, 0.18))
        # Burst pattern: high ZCR every few windows.
        zcr = float(rng.uniform(0.18, 0.28)) if i % 4 == 0 else float(rng.uniform(0.05, 0.10))
        out.append(_window(start + i * 0.1, rms, zcr))
    return out


def _music_like(start: float, length_s: float) -> list[AudioWindowFeature]:
    """Moderate energy, smooth ZCR (no fricative bursts)."""
    rng = np.random.default_rng(seed=42 + int(start * 10))
    n = int(length_s / 0.1)
    out = []
    for i in range(n):
        rms = 0.04 + float(rng.normal(0, 0.005))
        rms = max(rms, 0.01)
        zcr = 0.04 + float(rng.normal(0, 0.01))
        out.append(_window(start + i * 0.1, rms, max(zcr, 0.0)))
    return out


def _active_breath_like(start: float, length_s: float) -> list[AudioWindowFeature]:
    """Loud sustained (breath whoosh), no high-ZCR bursts."""
    rng = np.random.default_rng(seed=7 + int(start * 10))
    n = int(length_s / 0.1)
    out = []
    for i in range(n):
        rms = float(rng.uniform(0.12, 0.16))
        zcr = float(rng.uniform(0.06, 0.10))  # sustained moderate
        out.append(_window(start + i * 0.1, rms, zcr))
    return out


def _quiet(start: float, length_s: float) -> list[AudioWindowFeature]:
    n = int(length_s / 0.1)
    return [_window(start + i * 0.1, 0.0008, 0.02) for i in range(n)]


# ── Synthetic: classification ──────────────────────────────────────


def test_loud_speech_classifies_as_loud_and_speech():
    features = _speech_like(0.0, 5.0) + _music_like(5.0, 1.0)  # need session context
    labels = SpeechDetector().classify(features[:50])
    kinds = SpeechDetector().loud_kinds(features[:50])
    speech_count = sum(
        1 for lab, k in zip(labels, kinds) if lab == LOUD and k == SPEECH
    )
    assert speech_count > 20, f"expected >20 speech windows, got {speech_count}"


def test_background_music_classifies_as_background():
    # Build a session where music is mid-range and speech is loud — so the
    # median sits above music.
    features = _speech_like(0.0, 10.0) + _music_like(10.0, 10.0)
    labels = SpeechDetector().classify(features)
    music_section = labels[100:]
    background_count = sum(1 for lab in music_section if lab in (BACKGROUND, QUIET))
    assert background_count / len(music_section) > 0.7, (
        f"expected >70% music section non-LOUD, got "
        f"{background_count/len(music_section)*100:.0f}%"
    )


def test_active_breath_distinguishes_from_speech():
    """Loud + low ZCR = active_breath, not speech."""
    features = _active_breath_like(0.0, 10.0) + _music_like(10.0, 5.0)
    detector = SpeechDetector()
    labels = detector.classify(features)
    kinds = detector.loud_kinds(features)

    loud_indices = [i for i, lab in enumerate(labels[:100]) if lab == LOUD]
    assert loud_indices, "expected LOUD windows in active-breath section"
    breath_count = sum(1 for i in loud_indices if kinds[i] == ACTIVE_BREATH)
    speech_count = sum(1 for i in loud_indices if kinds[i] == SPEECH)
    assert breath_count > speech_count, (
        f"active breath should not classify as speech; "
        f"breath={breath_count} speech={speech_count}"
    )


def test_longest_no_speech_span_finds_retention():
    # 5s speech, 30s music, 5s speech.
    features = _speech_like(0.0, 5.0) + _music_like(5.0, 30.0) + _speech_like(35.0, 5.0)
    span = SpeechDetector().longest_no_speech_span_seconds(features)
    assert 25.0 <= span <= 31.0, f"expected ~30s no-speech span, got {span:.2f}"


def test_quiet_also_counts_as_no_speech():
    features = _speech_like(0.0, 5.0) + _quiet(5.0, 30.0) + _speech_like(35.0, 5.0)
    span = SpeechDetector().longest_no_speech_span_seconds(features)
    assert 28.0 <= span <= 31.0


def test_active_breath_section_does_not_block_no_speech_span():
    """Active-breathing windows are LOUD but not SPEECH, so they don't
    interrupt a no-speech span — useful for sessions where active and
    retention abut with no narrator gap."""
    features = (
        _speech_like(0.0, 5.0)
        + _active_breath_like(5.0, 10.0)
        + _music_like(15.0, 20.0)
        + _speech_like(35.0, 5.0)
    )
    span = SpeechDetector().longest_no_speech_span_seconds(features)
    assert span >= 28.0, f"expected >=28s combined no-speech span, got {span:.2f}"


# ── Real-audio coverage ────────────────────────────────────────────


def _ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not _ffmpeg(), reason="ffmpeg not installed")
def test_real_audio_retention_window_has_long_no_speech_span():
    """Round-3 retention (~5:35-6:01 = 335-365s) should have a >20s
    no-speech span even though there's background music underneath."""
    clip = Path(__file__).resolve().parents[1] / "clips" / (
        "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).mp3"
    )
    if not clip.exists():
        pytest.skip("example clip not available")

    audio = AudioAnalyzer().analyze(clip)
    retention_features = [f for f in audio.features if 335.0 <= f.window_start < 365.0]
    assert retention_features

    detector = SpeechDetector()
    # Calibrate thresholds against the FULL session so the music doesn't
    # become the "loud" baseline.
    th = detector.thresholds(audio.features)
    span = detector.longest_no_speech_span_seconds(retention_features, thresholds=th)
    assert span > 20.0, f"expected >20s no-speech span, got {span:.2f}"


@pytest.mark.skipif(not _ffmpeg(), reason="ffmpeg not installed")
def test_real_audio_intro_window_has_high_speech_ratio():
    clip = Path(__file__).resolve().parents[1] / "clips" / (
        "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).mp3"
    )
    if not clip.exists():
        pytest.skip("example clip not available")

    audio = AudioAnalyzer().analyze(clip)
    intro_features = [f for f in audio.features if 20.0 <= f.window_start < 50.0]
    assert intro_features

    detector = SpeechDetector()
    th = detector.thresholds(audio.features)
    ratio = detector.speech_ratio(intro_features, thresholds=th)
    assert ratio > 0.3, f"expected >30% speech in intro, got {ratio:.2f}"
