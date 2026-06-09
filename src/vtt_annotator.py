"""VTT annotator: transform raw word-level VTT into an annotated transcript.

The raw VTT has individual word timestamps but the LLM struggles to extract
temporal structure from them. This module converts the VTT into a format where:

1. Each line shows [start-end] with a single word or short phrase
2. Silence gaps are explicitly marked with <<SILENCE: Xs>> markers
3. Long-span words (where end-start > 2s) are annotated as containing silence

This makes the temporal structure — especially countdowns and breathing gaps —
unambiguous to the LLM.
"""

from __future__ import annotations

import re


def annotate_vtt(raw_vtt: str, *, min_gap_seconds: float = 1.5) -> str:
    """Convert raw word-level VTT into an annotated transcript with gap markers.

    Produces one line per word with timestamps. Inserts explicit silence markers
    for inter-word gaps > min_gap_seconds. Annotates words whose own timestamp
    span > 2s (like "one." spanning 15 seconds of breathing silence).
    """
    entries = _parse_vtt(raw_vtt)
    if not entries:
        return raw_vtt

    lines: list[str] = []
    prev_end = 0.0

    for start, end, word in entries:
        # Mark inter-word gaps
        gap = start - prev_end
        if prev_end > 0 and gap >= min_gap_seconds:
            lines.append(f"<<SILENCE: {gap:.1f}s>>")

        # Annotate words whose own timestamp span is unusually long
        span = end - start
        if span >= 2.0:
            lines.append(f"[{start:.2f}-{end:.2f}] {word}  <<word spans {span:.1f}s of silence>>")
        else:
            lines.append(f"[{start:.2f}-{end:.2f}] {word}")

        prev_end = end

    return "\n".join(lines)


# ── Helpers ──────────────────────────────────────────────────────────


def _parse_vtt(raw_vtt: str) -> list[tuple[float, float, str]]:
    """Parse VTT into (start_seconds, end_seconds, word) tuples."""
    entries: list[tuple[float, float, str]] = []
    lines = raw_vtt.split("\n")
    i = 0

    while i < len(lines):
        line = lines[i].strip()
        if "-->" in line:
            parts = line.split("-->")
            start_s = _parse_ts(parts[0].strip())
            end_s = _parse_ts(parts[1].strip())
            i += 1
            # Collect text lines until next timestamp or blank
            words: list[str] = []
            while i < len(lines):
                tline = lines[i].strip()
                if not tline or "-->" in tline:
                    break
                # Skip sequence numbers (standalone integers)
                if re.match(r"^\d+$", tline):
                    i += 1
                    continue
                words.append(tline)
                i += 1
            if words:
                text = " ".join(words)
                entries.append((start_s, end_s, text))
        else:
            i += 1

    return entries


def _parse_ts(ts: str) -> float:
    """Parse HH:MM:SS.mmm or MM:SS.mmm timestamp to seconds."""
    parts = ts.split(":")
    if len(parts) == 3:
        return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    elif len(parts) == 2:
        return float(parts[0]) * 60 + float(parts[1])
    return float(ts)
