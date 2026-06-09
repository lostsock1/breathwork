"""VTT-derived breath counter: estimate breaths from word-level silence gaps.

During active breathing phases, the narrator speaks briefly between breaths.
The silence gaps between speech bursts correspond to breath cycles. This
module counts those gaps using three methods:

  1. EXPLICIT: narrator says "N breaths" or "N more breaths" — use that count.
  2. COUNTDOWN: narrator counts "five, four, three, two, last one" — each
     number = one breath. The count of numbers = the breath count.
  3. SILENCE_GAP: for the remaining uncounted portion, measure the duration
     of the main silence window and divide by estimated breath cycle time.

The breath cycle time is calibrated from:
  - Normal pace: ~2.5s per breath (inhale + exhale)
  - Double speed: ~1.25s per breath

If the narrator provides any explicit count, that anchors the estimate for
all rounds (round consistency).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from narrator_cues import CueKind, NarratorCue, ParsedWord


@dataclass(frozen=True)
class BreathCount:
    """Result of breath counting for one section."""
    count: int
    method: str           # "explicit" | "countdown" | "silence_gap" | "estimated"
    evidence: str         # human-readable justification
    confidence: float     # 0-1


# ── Breath cycle timing ─────────────────────────────────────────────

# Default breath cycle times — used only as fallback when calibration fails.
# The counter self-calibrates from the first round's silence gaps.
DEFAULT_NORMAL_CYCLE_S = 2.5
DEFAULT_DOUBLE_CYCLE_S = 1.25
MIN_SILENCE_FOR_BREATH = 1.0   # minimum silence gap to count as a breath window

# Number words that indicate a counted breath
_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def count_breaths_in_sections(
    words: list[ParsedWord],
    cues: list[NarratorCue],
    sections: list[dict[str, Any]],
) -> list[BreathCount | None]:
    """Count breaths for each section. Returns one entry per section
    (None for non-breathing sections).

    `sections` is a list of dicts with keys: section_type, round_index,
    start_time, end_time.
    """
    results: list[BreathCount | None] = []

    # Collect countdown sequences per round
    countdown_windows = _find_countdown_windows(words, sections)

    # Self-calibrate breath cycle times from first round
    normal_cycle, double_cycle = _calibrate_cycle_times(words, sections, cues)

    for section in sections:
        stype = section.get("section_type", "")
        if stype not in ("round_active", "round_active_double"):
            results.append(None)
            continue

        result = _count_for_active_section(
            section, words, cues, countdown_windows,
            normal_cycle, double_cycle,
        )
        results.append(result)

    # Cross-round consistency: if one round has an explicit count,
    # use the breathing duration ratio to estimate other rounds.
    _apply_round_consistency(results, sections)

    return results


def _count_for_active_section(
    section: dict[str, Any],
    words: list[ParsedWord],
    cues: list[NarratorCue],
    countdown_windows: dict[tuple[int, str], list[ParsedWord]],
    normal_cycle: float,
    double_cycle: float,
) -> BreathCount:
    """Count breaths for a single active/double-speed section."""
    start = section["start_time"]
    end = section["end_time"]
    stype = section["section_type"]
    ri = section.get("round_index")
    is_double = stype == "round_active_double"

    # Method 1: explicit count from narrator cue ("five more breaths")
    for cue in cues:
        if (cue.kind == CueKind.BREATH_COUNT_CALLOUT
                and isinstance(cue.value, int)
                and start <= cue.time <= end):
            return BreathCount(
                count=cue.value,
                method="explicit",
                evidence=f'Narrator says "{cue.raw_text}" ({cue.value} breaths)',
                confidence=0.95,
            )

    # Method 2: countdown sequence ("Five, four, three, two, last one")
    if isinstance(ri, int):
        key = (ri, stype)
        if key in countdown_windows:
            cdw = countdown_windows[key]
            count = len(cdw)
            return BreathCount(
                count=count,
                method="countdown",
                evidence=f"Countdown: {' '.join(w.raw for w in cdw)} ({count} counted breaths)",
                confidence=0.90,
            )

    # Method 3: silence-gap estimation
    silence_windows = _find_silence_windows(words, start, end)
    if silence_windows:
        longest = max(silence_windows, key=lambda w: w[1] - w[0])
        window_duration = longest[1] - longest[0]
        cycle_time = double_cycle if is_double else normal_cycle
        count = max(1, round(window_duration / cycle_time))
        return BreathCount(
            count=count,
            method="silence_gap",
            evidence=(
                f"Longest silence {longest[0]:.1f}-{longest[1]:.1f} "
                f"({window_duration:.1f}s) / {cycle_time:.2f}s per breath "
                f"= ~{count} breaths"
            ),
            confidence=0.6,
        )

    # Fallback: estimate from section duration
    cycle_time = double_cycle if is_double else normal_cycle
    count = max(1, round((end - start) / cycle_time))
    return BreathCount(
        count=count,
        method="estimated",
        evidence=f"Section duration {end - start:.1f}s / {cycle_time:.2f}s = ~{count} breaths",
        confidence=0.4,
    )


def _calibrate_cycle_times(
    words: list[ParsedWord],
    sections: list[dict[str, Any]],
    cues: list[NarratorCue],
) -> tuple[float, float]:
    """Self-calibrate breath cycle times from the first round's silence gaps.

    Strategy:
    1. Find the first round_active section.
    2. If it has an explicit breath count cue, compute cycle from
       (section_duration / count).
    3. Otherwise, measure the median silence-gap duration across the section
       — that's one breath cycle.
    4. Double-speed cycle is half the normal cycle.

    Falls back to DEFAULT_NORMAL_CYCLE_S / DEFAULT_DOUBLE_CYCLE_S if
    calibration isn't possible.
    """
    # Find first round_active section
    first_active = None
    for s in sections:
        if s.get("section_type") == "round_active":
            first_active = s
            break

    if first_active is None:
        return DEFAULT_NORMAL_CYCLE_S, DEFAULT_DOUBLE_CYCLE_S

    start = first_active["start_time"]
    end = first_active["end_time"]
    duration = end - start

    # Try explicit count first
    for cue in cues:
        if (cue.kind == CueKind.BREATH_COUNT_CALLOUT
                and isinstance(cue.value, int)
                and cue.value > 0
                and start <= cue.time <= end):
            calibrated = duration / cue.value
            # Sanity check: breath cycles should be 0.5s–5.0s
            if 0.5 <= calibrated <= 5.0:
                return calibrated, calibrated / 2.0

    # Try silence-gap median
    silence_windows = _find_silence_windows(words, start, end)
    if len(silence_windows) >= 3:
        # Sort by duration, take median — that's a single breath cycle
        durations = sorted(w[1] - w[0] for w in silence_windows)
        median_gap = durations[len(durations) // 2]
        # Sanity check
        if 0.5 <= median_gap <= 5.0:
            return median_gap, median_gap / 2.0

    # Fallback to defaults
    return DEFAULT_NORMAL_CYCLE_S, DEFAULT_DOUBLE_CYCLE_S


def _find_countdown_windows(
    words: list[ParsedWord],
    sections: list[dict[str, Any]],
) -> dict[tuple[int, str], list[ParsedWord]]:
    """Find countdown sequences ("Five, four, three, two, last one") within
    active sections. Returns {(round_index, section_type): [words]}."""
    windows: dict[tuple[int, str], list[ParsedWord]] = {}

    for section in sections:
        stype = section.get("section_type", "")
        if stype not in ("round_active", "round_active_double"):
            continue
        ri = section.get("round_index")
        if ri is None:
            continue

        start = section["start_time"]
        end = section["end_time"]

        # Collect number words in this section
        number_words: list[ParsedWord] = []
        for w in words:
            if w.start < start or w.end > end:
                continue
            # Match number words (including "last one", "final one")
            word_lower = w.text.lower().rstrip(".,!?")
            if word_lower in _COUNT_WORDS:
                number_words.append(w)
            elif word_lower == "last":
                # "last one" = final breath in countdown
                number_words.append(w)

        # A valid countdown has 3+ number words in sequence
        if len(number_words) >= 3:
            # Check they're roughly sequential (not random number mentions)
            gaps = [
                number_words[i + 1].start - number_words[i].end
                for i in range(len(number_words) - 1)
            ]
            # Countdown words should have < 5s gaps between them
            if all(g < 5.0 for g in gaps):
                windows[(ri, stype)] = number_words

    return windows


def _find_silence_windows(
    words: list[ParsedWord],
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    """Find silence gaps (no speech) within [start, end] from word timestamps.

    Returns list of (gap_start, gap_end) tuples for gaps >= MIN_SILENCE_FOR_BREATH.
    """
    # Get words that overlap with [start, end]
    section_words = [
        w for w in words
        if w.end > start and w.start < end
    ]

    if not section_words:
        # Entire section is silence
        return [(start, end)] if (end - start) >= MIN_SILENCE_FOR_BREATH else []

    gaps: list[tuple[float, float]] = []

    # Gap before first word
    if section_words[0].start - start >= MIN_SILENCE_FOR_BREATH:
        gaps.append((start, section_words[0].start))

    # Gaps between words
    for i in range(len(section_words) - 1):
        gap_start = section_words[i].end
        gap_end = section_words[i + 1].start
        gap_duration = gap_end - gap_start
        if gap_duration >= MIN_SILENCE_FOR_BREATH:
            gaps.append((gap_start, gap_end))

    # Gap after last word
    if end - section_words[-1].end >= MIN_SILENCE_FOR_BREATH:
        gaps.append((section_words[-1].end, end))

    # Also handle long-span words (word whose timestamp embeds silence)
    for w in section_words:
        if w.is_long_span:
            # The word itself spans breathing silence — count as a gap
            # from the word start to word end
            span = w.end - w.start
            if span >= MIN_SILENCE_FOR_BREATH:
                gaps.append((w.start, w.end))

    return gaps


def _apply_round_consistency(
    results: list[BreathCount | None],
    sections: list[dict[str, Any]],
) -> None:
    """If one round has an explicit or countdown-based count, use the
    breathing duration ratio to refine estimates in other rounds.

    Modifies results in-place (replaces low-confidence estimates).
    """
    # Find rounds with reliable counts
    reliable: dict[tuple[int, str], tuple[BreathCount, float]] = {}
    for i, (result, section) in enumerate(zip(results, sections)):
        if result is None:
            continue
        stype = section.get("section_type", "")
        ri = section.get("round_index")
        if ri is None:
            continue
        if result.method in ("explicit", "countdown") and result.confidence >= 0.85:
            reliable[(ri, stype)] = (result, section["end_time"] - section["start_time"])

    if not reliable:
        return

    # For each unreliable estimate, derive from a reliable same-type section
    for i, (result, section) in enumerate(zip(results, sections)):
        if result is None:
            continue
        stype = section.get("section_type", "")
        ri = section.get("round_index")
        if ri is None or stype is None:
            continue

        # Find a reliable anchor for the same section type
        anchor_key: tuple[int, str] | None = None
        for k in reliable:
            if k[1] == stype and k[0] != ri:
                anchor_key = k
                break

        if anchor_key is None:
            continue

        anchor_count, anchor_duration = reliable[anchor_key]
        section_duration = section["end_time"] - section["start_time"]

        # Scale count by duration ratio
        estimated = max(1, round(anchor_count.count * (section_duration / anchor_duration)))

        if result.method in ("silence_gap", "estimated") and result.confidence < 0.7:
            results[i] = BreathCount(
                count=estimated,
                method="estimated",
                evidence=(
                    f"Scaled from R{anchor_key[0]} ({anchor_count.count} breaths "
                    f"in {anchor_duration:.1f}s) × "
                    f"({section_duration:.1f}s / {anchor_duration:.1f}s) = {estimated}"
                ),
                confidence=0.7,
            )
