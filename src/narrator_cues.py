"""Narrator cue extractor: deterministic VTT parser for phase-boundary evidence.

The narrator voice is the **authority** for breathwork session structure. They
say "round one in three, two, one," "let it out with a sigh," "30-second breath
retention," "take an inhale through the nose," etc. — and these utterances
define where one phase ends and the next begins.

This module parses a word-level VTT and emits a typed `NarratorCue[]` list:

  - COUNTDOWN_END_ROUND_OPEN     "round (N) in three, two, one"
  - COUNTDOWN_END_DOUBLE_SPEED   "double speed in three, two, one"
  - COUNTDOWN_END_FINAL_ROUND    "final round in three, two, one"
  - SIGH_OUT                     "let it out with a sigh" / "exhale with a sigh"
  - INHALE_CUE                   "take an inhale"
  - HOLD_CUE                     "hold"
  - RELAX_CUE                    "fully relax" / "and relax"
  - RETENTION_KEYWORD            "breath retention" / "retention"
  - ROUND_ANNOUNCEMENT           "round number N" / "round N" / "Nth round"
  - DOUBLE_SPEED_ANNOUNCEMENT    "double speed"
  - DURATION_CALLOUT             "30-second" / "thirty seconds" / "1 minute"
  - BREATH_COUNT_CALLOUT         "five more breaths" / "30 breaths"
  - INTRO_CUE                    "welcome" / "hello and welcome"
  - TECHNIQUE_DESCRIPTION_CUE    "today's journey" / "we'll be doing"
  - CLOSING_CUE                  "return to natural breathing" / "go enjoy"

Each cue carries:
  - `time`            best-guess boundary time (in seconds)
  - `word_span`       (start_idx, end_idx) into the parsed word list
  - `kind`            one of CueKind.*
  - `value`           cue-specific payload (round_index, seconds, count, ...)
  - `raw_text`        verbatim transcript snippet for human review
  - `confidence`      0..1; deterministic patterns get 1.0

The extractor is intentionally permissive on inputs (handles digit-vs-word
numbers, hyphens vs spaces, punctuation, common transcription variants) and
strict on output (every cue's word_span maps back to real timestamps).

The cues are the PRIMARY ground truth fed into `joint_boundaries.reconcile()`
which then cross-references with audio anchors to produce final boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable


# ── Public types ────────────────────────────────────────────────────


class CueKind:
    # Phase-transition countdowns
    COUNTDOWN_END_ROUND_OPEN = "countdown_end_round_open"
    COUNTDOWN_END_DOUBLE_SPEED = "countdown_end_double_speed"
    COUNTDOWN_END_FINAL_ROUND = "countdown_end_final_round"
    COUNTDOWN_GENERIC = "countdown_generic"

    # Phase verbs
    SIGH_OUT = "sigh_out"
    INHALE_CUE = "inhale_cue"
    HOLD_CUE = "hold_cue"
    RELAX_CUE = "relax_cue"
    RETENTION_KEYWORD = "retention_keyword"

    # Named-section announcements
    ROUND_ANNOUNCEMENT = "round_announcement"
    DOUBLE_SPEED_ANNOUNCEMENT = "double_speed_announcement"

    # Durations / counts
    DURATION_CALLOUT = "duration_callout"
    BREATH_COUNT_CALLOUT = "breath_count_callout"

    # Bookends
    INTRO_CUE = "intro_cue"
    TECHNIQUE_DESCRIPTION_CUE = "technique_description_cue"
    CLOSING_CUE = "closing_cue"

    ALL = frozenset([
        COUNTDOWN_END_ROUND_OPEN,
        COUNTDOWN_END_DOUBLE_SPEED,
        COUNTDOWN_END_FINAL_ROUND,
        COUNTDOWN_GENERIC,
        SIGH_OUT,
        INHALE_CUE,
        HOLD_CUE,
        RELAX_CUE,
        RETENTION_KEYWORD,
        ROUND_ANNOUNCEMENT,
        DOUBLE_SPEED_ANNOUNCEMENT,
        DURATION_CALLOUT,
        BREATH_COUNT_CALLOUT,
        INTRO_CUE,
        TECHNIQUE_DESCRIPTION_CUE,
        CLOSING_CUE,
    ])

    # Cues whose `time` marks the END of the speech burst (silence follows).
    SILENCE_FOLLOWS = frozenset([
        COUNTDOWN_END_ROUND_OPEN,
        COUNTDOWN_END_DOUBLE_SPEED,
        COUNTDOWN_END_FINAL_ROUND,
        SIGH_OUT,
        RETENTION_KEYWORD,
    ])


@dataclass(frozen=True)
class ParsedWord:
    """One word from the VTT with its timestamps."""
    start: float
    end: float
    text: str   # normalized: lowercase, no punctuation
    raw: str    # original

    @property
    def is_long_span(self) -> bool:
        """True if the word's timestamp covers >= 2s — i.e. trailing silence
        is embedded in this word."""
        return (self.end - self.start) >= 2.0


@dataclass(frozen=True)
class NarratorCue:
    """One narrator cue derived from the VTT."""
    time: float
    kind: str
    value: object = None
    raw_text: str = ""
    word_span: tuple[int, int] = (0, 0)   # [start_idx, end_idx) in parsed words
    confidence: float = 1.0

    @property
    def silence_follows(self) -> bool:
        return self.kind in CueKind.SILENCE_FOLLOWS


# ── VTT parsing ─────────────────────────────────────────────────────


_PUNCT_RE = re.compile(r"[^\w'-]")


def _normalize(text: str) -> str:
    return _PUNCT_RE.sub("", text.lower()).strip()


def _parse_ts(ts: str) -> float:
    parts = ts.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        return float(ts)
    except ValueError:
        return 0.0


def parse_vtt(raw_vtt: str) -> list[ParsedWord]:
    """Parse a word-level VTT into ParsedWord[].

    Tolerates:
      - HH:MM:SS.mmm and MM:SS.mmm timestamps
      - Standalone-integer sequence numbers before timestamps
      - Numeric body text (e.g. "1." said aloud in a countdown) — only
        skipped if followed by a `-->` line, marking it as a sequence number
      - Multiple tokens on one text line (each becomes its own ParsedWord
        sharing the cue timestamp — keeps the index stable even when the
        upstream transcriber emits multi-word cues)
      - Words with punctuation: stripped for the `text` field, preserved in `raw`
    """
    words: list[ParsedWord] = []
    lines = raw_vtt.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "-->" in line:
            try:
                start_str, end_str = line.split("-->", 1)
            except ValueError:
                i += 1
                continue
            start_s = _parse_ts(start_str.strip())
            end_s = _parse_ts(end_str.strip())
            i += 1
            while i < len(lines):
                tline = lines[i].strip()
                if not tline or "-->" in tline:
                    break
                # Skip sequence numbers — but only if the NEXT non-blank
                # line is a timestamp. Otherwise the digit is real body text.
                if re.match(r"^\d+$", tline) and _next_line_is_timestamp(lines, i):
                    i += 1
                    continue
                for raw_token in tline.split():
                    norm = _normalize(raw_token)
                    if not norm:
                        continue
                    words.append(ParsedWord(
                        start=start_s, end=end_s, text=norm, raw=raw_token,
                    ))
                i += 1
        else:
            i += 1
    return words


def _next_line_is_timestamp(lines: list[str], i: int) -> bool:
    """True if the next non-blank line after lines[i] contains '-->'."""
    j = i + 1
    while j < len(lines):
        s = lines[j].strip()
        if not s:
            j += 1
            continue
        return "-->" in s
    return False


# ── Word-stream search helper ───────────────────────────────────────


@dataclass(frozen=True)
class _SearchIndex:
    """Lookup structure: joined lowercase text + char→word_index map."""
    text: str
    char_to_word: list[int]   # -1 for spaces

    @classmethod
    def build(cls, words: list[ParsedWord]) -> "_SearchIndex":
        parts: list[str] = []
        c2w: list[int] = []
        for wi, w in enumerate(words):
            if wi > 0:
                parts.append(" ")
                c2w.append(-1)
            parts.append(w.text)
            c2w.extend([wi] * len(w.text))
        return cls(text="".join(parts), char_to_word=c2w)

    def word_span(self, mstart: int, mend: int) -> tuple[int, int]:
        """Map a regex match span to a word index range [start, end)."""
        if not self.char_to_word or mstart >= mend:
            return 0, 0
        end_clamp = min(mend, len(self.char_to_word))
        start_idx = -1
        for ci in range(mstart, end_clamp):
            wi = self.char_to_word[ci]
            if wi != -1:
                start_idx = wi
                break
        if start_idx == -1:
            return 0, 0
        end_idx = start_idx
        for ci in range(end_clamp - 1, mstart - 1, -1):
            wi = self.char_to_word[ci]
            if wi != -1:
                end_idx = wi + 1
                break
        return start_idx, end_idx


# ── Number-word handling ────────────────────────────────────────────


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}

_ROUND_NAMES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8,
    "final": -1, "last": -1,
}


def _word_to_int(word: str) -> int | None:
    word = word.lower().strip()
    if word in _NUMBER_WORDS:
        return _NUMBER_WORDS[word]
    if word.isdigit():
        try:
            return int(word)
        except ValueError:
            return None
    return None


# ── Pattern definitions ─────────────────────────────────────────────


# Generic number token (covers digits and number-words 0..19, 20..90 step 10)
_NUM_TOKEN = (
    r"(?:[0-9]+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)

# 3 - 2 - 1 countdown — phase-opening form only (NOT "three two last one",
# which is a within-section "last breath" countdown).
_COUNTDOWN_CORE = (
    r"(?:three|3)"
    r"(?:\s+(?:and|now))?"
    r"\s+(?:two|2)"
    r"(?:\s+(?:and|now))?"
    r"\s+(?:one|1)\b"
)
# Within-section "last breath" countdown: "three, two, last one" / "5,4,3,2, last one"
_LAST_ONE_COUNTDOWN_RE = re.compile(
    r"\b(?:three|3)\s+(?:two|2)\s+last\s+one\b"
)

# Phase-opener lead-in patterns. Each `three two one` countdown is
# classified by looking BACK over the preceding ~8 words for these patterns.
_ROUND_OPEN_LEAD_RE = re.compile(
    r"\b(?:round\s+(?:number\s+)?"
    r"(?P<round>one|two|three|four|five|six|seven|eight|first|second|third|"
    r"fourth|fifth|sixth|seventh|eighth|[1-8])"
    r"|first\s+round|second\s+round|"
    r"third\s+round|fourth\s+round|fifth\s+round|sixth\s+round|"
    r"seventh\s+round|eighth\s+round)\b"
)
_FINAL_ROUND_LEAD_RE = re.compile(r"\b(?:final\s+round|last\s+round)\b")
_DOUBLE_SPEED_LEAD_RE = re.compile(r"\bdouble[\s-]?speed\b")
_WITHIN_SECTION_LEAD_RE = re.compile(
    r"\b(?:(?:last|final|next)\s+)?(?:[0-9]+|five|ten|fifteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|"
    r"one|two|three|four|six|seven|eight|nine|eleven|twelve|"
    r"thirteen|fourteen|sixteen|seventeen|eighteen|nineteen)"
    r"\s+(?:more\s+)?(?:active\s+)?breath(?:s)?\b"
)

_COUNTDOWN_RE = re.compile(r"\b" + _COUNTDOWN_CORE + r"\b")

# "round (number)? N" as a standalone announcement (no countdown necessarily)
_ROUND_ANNOUNCEMENT_RE = re.compile(
    r"\b(?:we'?ll\s+(?:move\s+on\s+to|now\s+do|now\s+begin)\s+)?"
    r"(?:round\s+(?:number\s+)?"
    r"(?P<rnum1>one|two|three|four|five|six|seven|eight)"
    r"|(?P<rnum2>first|second|third|fourth|fifth|sixth|seventh|eighth)"
    r"\s+round"
    r"|(?P<final>final|last)\s+round)\b"
)

_DOUBLE_SPEED_ANNOUNCEMENT_RE = re.compile(r"\bdouble[\s-]?speed\b")

# Phase verbs
_SIGH_OUT_RE = re.compile(
    r"\b(?:let\s+it\s+(?:all\s+)?out\s+(?:with\s+(?:a|the)\s+|in\s+a\s+)?sigh"
    r"|(?:exhale|breathe\s+out)\s+(?:with\s+(?:a|the)\s+)?sigh"
    r"|big\s+sigh)\b"
)

_INHALE_CUE_RE = re.compile(
    r"\b(?:take\s+(?:a\s+(?:deep|big)\s+|an?\s+)?(?:big\s+|deep\s+)?inhale"
    r"|inhale\s+(?:deeply\s+|fully\s+)?through\s+the\s+nose"
    r"|breathe\s+in\s+(?:deeply\s+|fully\s+)?through\s+the\s+nose)\b"
)

_HOLD_CUE_RE = re.compile(
    r"\b(?:hold|hold\s+(?:this|it)\s+(?:at\s+(?:the\s+)?top|in)|"
    r"hold\s+(?:your|the)\s+breath)\b"
)

_RELAX_CUE_RE = re.compile(
    r"\b(?:and\s+(?:fully\s+|now\s+)?relax|"
    r"fully\s+relax|"
    r"relax(?:\s+your\s+(?:entire|whole)\s+body|\s+everything)?)\b"
)

_RETENTION_KEYWORD_RE = re.compile(
    r"\b(?:breath\s+retention|retention)\b"
)

# Duration callouts: "30 second", "30-second", "thirty seconds", "two minute"
_DURATION_CALLOUT_RE = re.compile(
    r"\b(?P<num>" + _NUM_TOKEN + r")[\s-]+(?P<unit>second|seconds|minute|minutes)\b"
)

# Breath-count callouts: "five more breaths", "30 breaths", "last 5 breaths"
_BREATH_COUNT_RE = re.compile(
    r"\b(?:(?:last|final)\s+)?(?P<num>" + _NUM_TOKEN + r")\s+(?:more\s+)?"
    r"(?:active\s+)?breath(?:s)?\b"
)

# Bookend cues
_INTRO_RE = re.compile(
    r"\b(?:welcome\s+(?:all\s+of\s+you|everyone|you|back)|hello\s+(?:and\s+)?welcome"
    r"|alright\s+welcome|good\s+(?:morning|evening|afternoon)|namaste)\b"
)

_TECHNIQUE_DESC_RE = re.compile(
    r"\b(?:today'?s\s+(?:journey|session|practice|breathwork)|"
    r"we'?ll\s+be\s+(?:doing|going|moving\s+through|practicing)|"
    r"in\s+today'?s\s+(?:session|journey|practice)|"
    r"today\s+(?:we'?ll|we\s+will))\b"
)

_CLOSING_RE = re.compile(
    r"\b(?:return\s+to\s+(?:natural|normal)\s+breathing"
    r"|go\s+(?:and\s+)?enjoy\s+(?:the\s+)?rest\s+of\s+your\s+day"
    r"|thank\s+you\s+for\s+(?:joining|breathing|practicing)"
    r"|(?:remember\s+to\s+breathe)\b|namaste\.?$"
    r"|that\s+(?:brings\s+us\s+to\s+the\s+end|wraps\s+up))\b"
)


# ── Extraction ──────────────────────────────────────────────────────


@dataclass
class CueExtractionStats:
    """Diagnostic stats from one extraction run — useful for monitoring."""
    word_count: int = 0
    cue_counts: dict[str, int] = field(default_factory=dict)
    duration_callouts: list[float] = field(default_factory=list)
    rounds_detected: list[int] = field(default_factory=list)


def extract_cues(
    raw_vtt: str,
    *,
    audio_duration_seconds: float | None = None,
) -> tuple[list[NarratorCue], list[ParsedWord], CueExtractionStats]:
    """Parse VTT and emit narrator cues + the parsed-word list + stats.

    The parsed word list is returned because downstream consumers
    (joint_boundaries, llm_analyst) need it for boundary refinement.
    """
    words = parse_vtt(raw_vtt)
    stats = CueExtractionStats(word_count=len(words))

    if not words:
        return [], [], stats

    index = _SearchIndex.build(words)
    cues: list[NarratorCue] = []

    # ─ Find every countdown and classify by surrounding context. ──
    # Each "three two one" gets one cue. The cue kind depends on what
    # was said in the ~8 preceding words: a round-opener, a tempo shift
    # ("double speed"), a final round, a within-section call ("five more
    # breaths"), or none of the above (generic).
    #
    # Cue time: the END of the SPOKEN "one" word. For long-span words
    # (where the VTT timestamp extends through the embedded breathing
    # silence to the next utterance, e.g. "one." [64.72-80.00]), we use
    # word.start + ~0.6s as an estimate of when "one" finished being
    # SPOKEN. This is the moment breathing/silence begins — the actual
    # start of the new section. Using word.end would put the boundary
    # 15+ seconds late, at the END of breathing silence, where the
    # narrator next resumes speaking (mid-round).
    for m in _COUNTDOWN_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0 or we > len(words):
            continue
        last_word = words[we - 1]
        ctx = _context_words(words, ws, 8)

        # Within-section countdown ("five more breaths. three, two, last one")
        if _WITHIN_SECTION_LEAD_RE.search(ctx):
            continue

        kind: str
        value: object = None
        confidence = 1.0

        # Specific phase-opener leads (check more specific patterns first)
        ro = _ROUND_OPEN_LEAD_RE.search(ctx)
        fr = _FINAL_ROUND_LEAD_RE.search(ctx)
        ds = _DOUBLE_SPEED_LEAD_RE.search(ctx)

        if fr is not None:
            kind = CueKind.COUNTDOWN_END_FINAL_ROUND
            value = -1
        elif ds is not None and (ro is None or ds.start() > ro.end()):
            # double speed lead is the closer trigger (or the only one)
            kind = CueKind.COUNTDOWN_END_DOUBLE_SPEED
        elif ro is not None:
            kind = CueKind.COUNTDOWN_END_ROUND_OPEN
            value = _round_value_from_lead(ro)
        else:
            kind = CueKind.COUNTDOWN_GENERIC
            confidence = 0.6

        # End-of-spoken-"one" time. Long-span words have silence baked
        # into their VTT timestamp — use a typical word duration past
        # word.start to estimate when speech ended.
        if last_word.is_long_span:
            cue_time = round(last_word.start + 0.6, 3)
        else:
            cue_time = round(last_word.end, 3)

        cues.append(NarratorCue(
            time=cue_time,
            kind=kind,
            value=value,
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=confidence,
        ))

    # ─ Round announcements (without countdown) ──
    for m in _ROUND_ANNOUNCEMENT_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        first_word = words[ws]
        if first_word.is_long_span:
            time = round(first_word.start, 3)
        else:
            time = round(first_word.start, 3)
        cues.append(NarratorCue(
            time=time,
            kind=CueKind.ROUND_ANNOUNCEMENT,
            value=_round_value_from_announcement(m),
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=0.9,
        ))

    # ─ Double-speed announcement ──
    for m in _DOUBLE_SPEED_ANNOUNCEMENT_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        cues.append(NarratorCue(
            time=round(words[ws].start, 3),
            kind=CueKind.DOUBLE_SPEED_ANNOUNCEMENT,
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=0.95,
        ))

    # ─ Phase verbs ──
    for re_pat, kind, at_end in (
        (_SIGH_OUT_RE, CueKind.SIGH_OUT, True),
        (_INHALE_CUE_RE, CueKind.INHALE_CUE, False),
        (_HOLD_CUE_RE, CueKind.HOLD_CUE, False),
        (_RELAX_CUE_RE, CueKind.RELAX_CUE, False),
        (_RETENTION_KEYWORD_RE, CueKind.RETENTION_KEYWORD, True),
    ):
        for m in re_pat.finditer(index.text):
            ws, we = index.word_span(m.start(), m.end())
            if we == 0:
                continue
            ref_word = words[we - 1] if at_end else words[ws]
            time = round(ref_word.end if at_end else ref_word.start, 3)
            # If the boundary word has embedded silence (long timestamp),
            # the cue's `time` should mark the END of speech, not the END
            # of the embedded silence. For SIGH_OUT and RETENTION_KEYWORD
            # specifically, we treat `time` as the *end* of the speech
            # burst — i.e. the start of the silence — and let
            # joint_boundaries snap to the actual silence edge.
            if at_end and ref_word.is_long_span:
                # Estimate end-of-speech ≈ start + 0.6s (typical word duration)
                time = round(ref_word.start + 0.6, 3)
            cues.append(NarratorCue(
                time=time,
                kind=kind,
                raw_text=_snippet(words, ws, we),
                word_span=(ws, we),
                confidence=1.0 if kind in (CueKind.SIGH_OUT, CueKind.INHALE_CUE) else 0.9,
            ))

    # ─ Duration callouts ──
    for m in _DURATION_CALLOUT_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        num = _word_to_int(m.group("num"))
        unit = m.group("unit")
        if num is None:
            continue
        seconds = float(num) if unit.startswith("second") else float(num) * 60.0
        cues.append(NarratorCue(
            time=round(words[ws].start, 3),
            kind=CueKind.DURATION_CALLOUT,
            value=seconds,
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=1.0,
        ))

    # ─ Breath count callouts ──
    for m in _BREATH_COUNT_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        num = _word_to_int(m.group("num"))
        if num is None:
            continue
        cues.append(NarratorCue(
            time=round(words[ws].start, 3),
            kind=CueKind.BREATH_COUNT_CALLOUT,
            value=int(num),
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=1.0,
        ))

    # ─ Bookend cues (intro / technique-description / closing) ──
    # Bias intro & technique_description to the FIRST ~120s of audio;
    # bias closing to the last ~25% of audio. Without these biases an
    # "all of you" mid-session would fire INTRO_CUE.
    audio_duration = audio_duration_seconds or (words[-1].end if words else 0.0)
    intro_window = (0.0, min(120.0, audio_duration * 0.4 if audio_duration else 120.0))
    closing_window = (audio_duration * 0.7, audio_duration)

    for m in _INTRO_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        t = words[ws].start
        if not (intro_window[0] <= t <= intro_window[1]):
            continue
        cues.append(NarratorCue(
            time=round(t, 3),
            kind=CueKind.INTRO_CUE,
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=0.95,
        ))

    for m in _TECHNIQUE_DESC_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        t = words[ws].start
        if not (intro_window[0] <= t <= intro_window[1] * 1.2):
            continue
        cues.append(NarratorCue(
            time=round(t, 3),
            kind=CueKind.TECHNIQUE_DESCRIPTION_CUE,
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=0.9,
        ))

    for m in _CLOSING_RE.finditer(index.text):
        ws, we = index.word_span(m.start(), m.end())
        if we == 0:
            continue
        t = words[ws].start
        if audio_duration > 0 and not (closing_window[0] <= t <= audio_duration):
            continue
        cues.append(NarratorCue(
            time=round(t, 3),
            kind=CueKind.CLOSING_CUE,
            raw_text=_snippet(words, ws, we),
            word_span=(ws, we),
            confidence=0.95,
        ))

    # Sort by time so downstream consumers can iterate chronologically.
    cues.sort(key=lambda c: (c.time, c.kind))

    # Populate stats
    for c in cues:
        stats.cue_counts[c.kind] = stats.cue_counts.get(c.kind, 0) + 1
        if c.kind == CueKind.DURATION_CALLOUT and isinstance(c.value, (int, float)):
            stats.duration_callouts.append(float(c.value))
        if c.kind == CueKind.COUNTDOWN_END_ROUND_OPEN and isinstance(c.value, int):
            stats.rounds_detected.append(c.value)

    return cues, words, stats


# ── Helpers ─────────────────────────────────────────────────────────


def _round_value_from_lead(m: re.Match) -> int | None:
    """Extract the round number from a ROUND_OPEN_LEAD match."""
    grp = m.groupdict().get("round")
    if grp:
        word = grp.lower()
        if word.isdigit():
            try:
                return int(word)
            except ValueError:
                return None
        return _ROUND_NAMES.get(word)
    head = m.group(0).lower()
    for name, value in _ROUND_NAMES.items():
        if head.startswith(name + " round"):
            return value
    return None


def _round_value_from_announcement(m: re.Match) -> int | None:
    gd = m.groupdict()
    if gd.get("rnum1"):
        return _ROUND_NAMES.get(gd["rnum1"].lower())
    if gd.get("rnum2"):
        return _ROUND_NAMES.get(gd["rnum2"].lower())
    if gd.get("final"):
        return -1
    return None


def _snippet(words: list[ParsedWord], ws: int, we: int) -> str:
    """Reconstruct a readable snippet from the word range."""
    return " ".join(w.raw for w in words[ws:we])


def _span_overlaps_any(
    ws: int, we: int, spans: Iterable[tuple[int, int]]
) -> bool:
    for s, e in spans:
        if ws < e and s < we:
            return True
    return False


def _context_words(words: list[ParsedWord], idx: int, n: int) -> str:
    """Return the lowercase normalized text of the n words preceding idx."""
    lo = max(0, idx - n)
    return " ".join(w.text for w in words[lo:idx])


# ── Format helpers (for prompt + logging) ───────────────────────────


def format_cues_for_prompt(cues: list[NarratorCue]) -> str:
    """Render cues as a compact block for inclusion in the LLM prompt.

    Format:
      [12.40] round_announcement(value=1) — 'three rounds'
      [80.00] countdown_end_round_open(value=1) — 'round number one ... one'
    """
    if not cues:
        return "No narrator cues extracted."
    lines: list[str] = []
    for c in cues:
        value_part = f"(value={c.value})" if c.value is not None else ""
        # Truncate snippet for prompt brevity
        snippet = c.raw_text.replace("\n", " ").strip()
        if len(snippet) > 90:
            snippet = snippet[:87] + "..."
        lines.append(f"  [{c.time:7.2f}] {c.kind}{value_part}  '{snippet}'")
    return "\n".join(lines)


def format_cues_summary(stats: CueExtractionStats) -> str:
    """One-line summary suitable for ingest logging."""
    pieces = [f"{n}={stats.cue_counts.get(n, 0)}" for n in sorted(stats.cue_counts)]
    return f"cues({stats.word_count}w): " + ", ".join(pieces)
