"""Tests for narrator cue extraction from word-level VTT."""

from __future__ import annotations

import re
from pathlib import Path

from narrator_cues import (
    CueKind,
    NarratorCue,
    ParsedWord,
    extract_cues,
    format_cues_for_prompt,
    format_cues_summary,
    parse_vtt,
)


# ── VTT fixture builder ─────────────────────────────────────────────


def _vtt(entries: list[tuple[float, float, str]]) -> str:
    """Build a VTT string from (start_s, end_s, text) tuples."""
    out = ["WEBVTT", ""]
    for i, (s, e, text) in enumerate(entries, start=1):
        out.append(str(i))
        out.append(f"{_fmt(s)} --> {_fmt(e)}")
        out.append(text)
        out.append("")
    return "\n".join(out)


def _fmt(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


# ── VTT parsing ─────────────────────────────────────────────────────


def test_parse_vtt_word_level():
    raw = _vtt([
        (0.0, 0.5, "Welcome"),
        (0.5, 1.0, "back"),
        (1.0, 1.5, "everyone"),
    ])
    words = parse_vtt(raw)
    assert [w.text for w in words] == ["welcome", "back", "everyone"]
    assert words[0].start == 0.0
    assert words[1].end == 1.0


def test_parse_vtt_strips_punctuation():
    raw = _vtt([(0.0, 0.5, "Welcome,"), (0.5, 1.0, "everyone.")])
    words = parse_vtt(raw)
    assert words[0].text == "welcome"
    assert words[1].text == "everyone"


def test_parse_vtt_handles_multi_word_cue():
    """One cue with multiple tokens splits into multiple ParsedWords sharing
    the cue's timestamp."""
    raw = _vtt([(0.0, 2.0, "Welcome everyone today")])
    words = parse_vtt(raw)
    assert [w.text for w in words] == ["welcome", "everyone", "today"]
    # All three share the cue start/end (this is how some transcribers emit)
    assert all(w.start == 0.0 and w.end == 2.0 for w in words)


def test_parsed_word_long_span_detection():
    pw = ParsedWord(start=64.72, end=80.00, text="one", raw="one.")
    assert pw.is_long_span is True
    pw2 = ParsedWord(start=64.72, end=65.20, text="one", raw="one.")
    assert pw2.is_long_span is False


# ── Countdown extraction ────────────────────────────────────────────


def test_round_opening_countdown_anchors_to_end_of_SPOKEN_one():
    """For a long-span 'one.' word (where the VTT timestamp swallows the
    breathing silence after the spoken word), the cue must anchor where
    the SPOKEN word ends — not where the timestamp ends. The latter is
    where the narrator NEXT speaks, i.e. mid-round; the round actually
    begins at the end of the spoken countdown."""
    entries = [
        (50.0, 50.5, "Round"),
        (50.5, 50.8, "number"),
        (50.8, 51.2, "one,"),
        (51.5, 52.0, "three,"),
        (52.0, 53.0, "two,"),
        (53.0, 80.0, "one."),     # spoken ~53.0-53.6, then 26s of breathing
        (80.0, 80.8, "Beautiful"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=120.0)
    countdown_cues = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_ROUND_OPEN]
    assert len(countdown_cues) == 1
    assert countdown_cues[0].value == 1
    # Anchor at word.start + ~0.6s (estimated spoken-word end), NOT word.end (80.0)
    assert 53.5 <= countdown_cues[0].time <= 54.0


def test_round_opening_countdown_anchors_to_word_end_when_short():
    """Short 'one' word (no embedded silence) — cue anchors at word.end."""
    entries = [
        (50.0, 50.5, "Round"),
        (50.5, 50.8, "number"),
        (50.8, 51.2, "one,"),
        (51.5, 52.0, "three,"),
        (52.0, 53.0, "two,"),
        (53.0, 53.6, "one."),     # short — narration follows immediately
        (53.6, 54.2, "Beautiful"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=120.0)
    countdown_cues = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_ROUND_OPEN]
    assert len(countdown_cues) == 1
    assert countdown_cues[0].time == 53.6


def test_double_speed_countdown_is_separate_kind():
    entries = [
        (80.0, 80.8, "We'll"),
        (80.8, 81.2, "finish"),
        (81.2, 81.5, "the"),
        (81.5, 81.8, "round"),
        (81.8, 82.0, "with"),
        (82.0, 82.5, "double"),
        (82.5, 83.0, "speed"),
        (83.0, 83.5, "in"),
        (83.5, 84.0, "three,"),
        (84.0, 84.5, "two,"),
        (84.5, 100.0, "one."),     # long-span: spoken ~84.5-85.1, breathing follows
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=180.0)
    ds = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_DOUBLE_SPEED]
    assert len(ds) == 1
    # Cue anchors at end of SPOKEN "one" (~85.1), not end of embedded silence (100.0)
    assert 85.0 <= ds[0].time <= 85.2


def test_final_round_countdown():
    entries = [
        (200.0, 200.5, "Final"),
        (200.5, 200.9, "round"),
        (200.9, 201.2, "in"),
        (201.2, 201.6, "three,"),
        (201.6, 202.0, "two,"),
        (202.0, 220.0, "one."),     # long-span: spoken ~202.0-202.6
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=400.0)
    fr = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_FINAL_ROUND]
    assert len(fr) == 1
    assert fr[0].value == -1
    # Anchor at end of spoken "one" (~202.6), not end of embedded silence (220.0)
    assert 202.5 <= fr[0].time <= 202.8


def test_within_section_countdown_is_NOT_phase_boundary():
    """'five more breaths. three, two, last one' inside an active round
    must not emit a countdown boundary."""
    entries = [
        (100.0, 100.5, "five"),
        (100.5, 100.8, "more"),
        (100.8, 101.5, "breaths"),
        (101.5, 102.0, "three,"),
        (102.0, 102.5, "two,"),
        (102.5, 103.0, "last"),
        (103.0, 103.5, "one"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=180.0)
    countdown_cues = [
        c for c in cues
        if c.kind in (
            CueKind.COUNTDOWN_END_ROUND_OPEN,
            CueKind.COUNTDOWN_END_DOUBLE_SPEED,
            CueKind.COUNTDOWN_END_FINAL_ROUND,
            CueKind.COUNTDOWN_GENERIC,
        )
    ]
    assert countdown_cues == []


def test_digit_countdowns_also_match():
    entries = [
        (10.0, 10.5, "Round"),
        (10.5, 10.8, "1"),
        (10.8, 11.2, "in"),
        (11.2, 11.5, "3,"),
        (11.5, 11.8, "2,"),
        (11.8, 30.0, "1."),     # long-span: spoken ~11.8-12.4
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=60.0)
    countdown_cues = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_ROUND_OPEN]
    assert len(countdown_cues) == 1
    assert 12.3 <= countdown_cues[0].time <= 12.5


# ── Phase verb extraction ──────────────────────────────────────────


def test_sigh_out_at_end_of_sigh_word():
    entries = [
        (110.0, 110.4, "and"),
        (110.4, 110.7, "now"),
        (110.7, 110.9, "let"),
        (110.9, 111.0, "it"),
        (111.0, 111.3, "out"),
        (111.3, 111.5, "with"),
        (111.5, 111.6, "a"),
        (111.6, 114.0, "sigh."),  # long span
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=180.0)
    sigh_cues = [c for c in cues if c.kind == CueKind.SIGH_OUT]
    assert len(sigh_cues) == 1
    # For SIGH_OUT, when the word has embedded silence, the cue time should
    # be just after the spoken word (start + ~0.6), NOT word.end.
    assert 111.6 <= sigh_cues[0].time <= 112.5


def test_inhale_cue_at_start_of_inhale_word():
    entries = [
        (148.5, 148.8, "Take"),
        (148.8, 148.9, "an"),
        (148.9, 149.4, "inhale"),
        (149.4, 149.6, "through"),
        (149.6, 149.7, "the"),
        (149.7, 150.5, "nose."),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=200.0)
    inhale_cues = [c for c in cues if c.kind == CueKind.INHALE_CUE]
    assert len(inhale_cues) >= 1
    # Start of "Take" at 148.5 is the start of the recovery breath
    assert inhale_cues[0].time == 148.5


def test_retention_keyword_recognized():
    entries = [
        (120.0, 120.5, "Fully"),
        (120.5, 120.9, "relax"),
        (120.9, 121.2, "for"),
        (121.2, 121.5, "this"),
        (121.5, 122.0, "30-second"),
        (122.0, 122.4, "breath"),
        (122.4, 148.0, "retention."),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=180.0)
    ret = [c for c in cues if c.kind == CueKind.RETENTION_KEYWORD]
    assert len(ret) >= 1


# ── Duration & breath-count callouts ────────────────────────────────


def test_duration_callout_30_second():
    entries = [
        (50.0, 50.5, "this"),
        (50.5, 51.0, "30-second"),
        (51.0, 51.4, "breath"),
        (51.4, 51.8, "retention."),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=120.0)
    durations = [c for c in cues if c.kind == CueKind.DURATION_CALLOUT]
    assert len(durations) == 1
    assert durations[0].value == 30.0


def test_duration_callout_thirty_seconds():
    entries = [
        (50.0, 50.5, "thirty"),
        (50.5, 51.0, "seconds"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=120.0)
    durations = [c for c in cues if c.kind == CueKind.DURATION_CALLOUT]
    assert len(durations) == 1
    assert durations[0].value == 30.0


def test_duration_callout_one_minute():
    entries = [
        (50.0, 50.5, "for"),
        (50.5, 51.0, "1"),
        (51.0, 51.4, "minute."),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=180.0)
    durations = [c for c in cues if c.kind == CueKind.DURATION_CALLOUT]
    assert len(durations) == 1
    assert durations[0].value == 60.0


def test_breath_count_five_more_breaths():
    entries = [
        (100.0, 100.3, "five"),
        (100.3, 100.6, "more"),
        (100.6, 101.0, "breaths"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=120.0)
    counts = [c for c in cues if c.kind == CueKind.BREATH_COUNT_CALLOUT]
    assert len(counts) >= 1
    assert counts[0].value == 5


# ── Bookend cues ────────────────────────────────────────────────────


def test_intro_cue_at_session_start():
    entries = [
        (1.0, 1.5, "Welcome"),
        (1.5, 1.8, "back"),
        (1.8, 2.0, "everyone"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=400.0)
    intros = [c for c in cues if c.kind == CueKind.INTRO_CUE]
    assert len(intros) == 1
    assert intros[0].time == 1.0


def test_intro_cue_NOT_emitted_mid_session():
    """A mid-session 'welcome' shouldn't fire INTRO_CUE."""
    entries = [
        (250.0, 250.4, "Welcome"),
        (250.4, 250.8, "back"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=400.0)
    intros = [c for c in cues if c.kind == CueKind.INTRO_CUE]
    assert intros == []


def test_closing_cue_only_in_final_quarter():
    entries = [
        (350.0, 350.5, "Go"),
        (350.5, 350.9, "enjoy"),
        (350.9, 351.2, "the"),
        (351.2, 351.5, "rest"),
        (351.5, 351.8, "of"),
        (351.8, 352.0, "your"),
        (352.0, 352.5, "day."),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=400.0)
    closes = [c for c in cues if c.kind == CueKind.CLOSING_CUE]
    assert len(closes) >= 1


def test_closing_cue_NOT_emitted_at_start():
    entries = [
        (20.0, 20.5, "Return"),
        (20.5, 20.8, "to"),
        (20.8, 21.2, "natural"),
        (21.2, 21.7, "breathing."),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=400.0)
    closes = [c for c in cues if c.kind == CueKind.CLOSING_CUE]
    assert closes == []


# ── Round announcement ─────────────────────────────────────────────


def test_round_announcement_extracts_round_number():
    entries = [
        (0.5, 1.0, "Round"),
        (1.0, 1.3, "number"),
        (1.3, 1.8, "two"),
    ]
    cues, _, _ = extract_cues(_vtt(entries), audio_duration_seconds=180.0)
    announcements = [c for c in cues if c.kind == CueKind.ROUND_ANNOUNCEMENT]
    assert len(announcements) >= 1
    assert announcements[0].value == 2


# ── Cue ordering + stats ──────────────────────────────────────────


def test_cues_returned_in_chronological_order():
    entries = [
        (50.0, 50.5, "Round"),
        (50.5, 50.8, "number"),
        (50.8, 51.2, "one"),
        (51.2, 51.5, "three,"),
        (51.5, 52.0, "two,"),
        (52.0, 80.0, "one."),
        (80.0, 80.5, "Take"),
        (80.5, 80.8, "an"),
        (80.8, 81.3, "inhale"),
    ]
    cues, _, stats = extract_cues(_vtt(entries), audio_duration_seconds=120.0)
    times = [c.time for c in cues]
    assert times == sorted(times)
    assert stats.word_count == 9


def test_empty_vtt_yields_empty_cues():
    cues, words, stats = extract_cues("WEBVTT\n", audio_duration_seconds=10.0)
    assert cues == []
    assert words == []
    assert stats.word_count == 0


# ── Real session smoke test ────────────────────────────────────────


def test_real_session_extracts_expected_events():
    """Run extraction on the bundled session and verify the major narrator
    events are recovered with reasonable timestamps."""
    vtt_path = Path(__file__).resolve().parents[1] / "clips" / (
        "Stop Scrolling Now; 5 Minute Breathwork for Natural Dopamine Boost "
        "(128kbit_AAC).vtt"
    )
    if not vtt_path.exists():
        return  # bundled clip not present in this checkout

    raw = vtt_path.read_text(encoding="utf-8")
    cues, words, stats = extract_cues(raw, audio_duration_seconds=447.3)

    # We expect three round-opening countdowns (R1, R2, final), 2-3
    # double-speed countdowns, an intro near the start, a closing near
    # the end, and at least 3 retention duration callouts.
    round_opens = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_ROUND_OPEN]
    final_rounds = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_FINAL_ROUND]
    double_speeds = [c for c in cues if c.kind == CueKind.COUNTDOWN_END_DOUBLE_SPEED]
    intros = [c for c in cues if c.kind == CueKind.INTRO_CUE]
    closes = [c for c in cues if c.kind == CueKind.CLOSING_CUE]
    durations = [c for c in cues if c.kind == CueKind.DURATION_CALLOUT]

    # Two non-final round openings (R1, R2) + one final = 2 + 1
    assert len(round_opens) >= 2, [c.raw_text for c in round_opens]
    assert len(final_rounds) >= 1
    assert len(double_speeds) >= 2
    assert len(intros) >= 1
    assert len(closes) >= 1
    # At least one duration callout (the "30-second" mentions)
    assert any(c.value == 30.0 for c in durations)

    # R1 countdown anchors at the end of the SPOKEN "one." (right when
    # breathing begins) — the VTT has "one." spanning [64.72-80.00] with
    # ~14s of breathing silence embedded; the cue should be near 65s, NOT 80s.
    r1 = round_opens[0]
    assert 64.0 <= r1.time <= 67.0, f"R1 countdown time {r1.time} should be near end of spoken 'one'"


# ── Format helpers ──────────────────────────────────────────────────


def test_format_cues_for_prompt_handles_empty():
    assert format_cues_for_prompt([]) == "No narrator cues extracted."


def test_format_cues_summary_includes_kinds():
    cue = NarratorCue(
        time=50.0,
        kind=CueKind.SIGH_OUT,
        raw_text="sigh",
        word_span=(0, 1),
        confidence=1.0,
    )
    from narrator_cues import CueExtractionStats
    stats = CueExtractionStats(word_count=10, cue_counts={CueKind.SIGH_OUT: 3})
    summary = format_cues_summary(stats)
    assert "sigh_out=3" in summary
    assert "10w" in summary
