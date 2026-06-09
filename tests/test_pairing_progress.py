"""Pairing scanner + progress tracker."""

from __future__ import annotations

from pathlib import Path

from domain import sha256_file
from pairing import PairScanner
from progress import ProgressTracker


def test_pair_scanner_finds_matching_basenames(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"audio")
    (tmp_path / "a.vtt").write_text("vtt")
    (tmp_path / "b.mp3").write_bytes(b"audio2")  # no vtt
    (tmp_path / "c.vtt").write_text("vtt only")

    result = PairScanner(tmp_path).scan()
    assert [p.basename for p in result.pairs] == ["a"]
    missing = sorted(m.basename for m in result.missing)
    assert missing == ["b", "c"]


def test_progress_tracker_skip_logic(tmp_path):
    p = tmp_path / "progress.json"
    tracker = ProgressTracker(p)
    assert not tracker.should_skip("x", "hash1")
    tracker.set_status("x", "hash1", "parsed")
    tracker.save()

    tracker2 = ProgressTracker(p)
    assert tracker2.should_skip("x", "hash1")
    assert not tracker2.should_skip("x", "hash2")  # different hash -> re-process
    assert not tracker2.should_skip("x", "hash1", force=True)


def test_progress_summary(tmp_path):
    p = tmp_path / "progress.json"
    tracker = ProgressTracker(p)
    tracker.set_status("a", "h1", "parsed")
    tracker.set_status("b", "h2", "parsed")
    tracker.set_status("c", "h3", "failed")
    assert tracker.summary() == {"parsed": 2, "failed": 1}
