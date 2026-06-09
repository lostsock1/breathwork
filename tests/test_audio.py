"""ffmpeg-backed audio analyzer."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from audio import AudioAnalyzer


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not installed")
def test_decode_real_clip():
    clip = Path(__file__).resolve().parents[1] / "clips" / (
        "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost (128kbit_AAC).mp3"
    )
    if not clip.exists():
        pytest.skip("example clip not available")

    analyzer = AudioAnalyzer()
    audio = analyzer.analyze(clip)

    assert audio.duration_seconds > 300  # ~6:34
    assert len(audio.features) > 1000
    assert any(not f.is_silence for f in audio.features)
