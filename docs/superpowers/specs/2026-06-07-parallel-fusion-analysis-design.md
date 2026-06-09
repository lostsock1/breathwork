# Parallel Fusion Breathwork Analysis — Design Spec

Date: 2026-06-07
Status: Draft
Supersedes: `2026-06-07-breathwork-hybrid-ingestion-design.md` (hybrid merger section)

## Problem

The current pipeline is VTT-first with audio as a minor adjunct. It:
- Only recognizes isolated cue words ("inhale 4", "hold 7") — fails on narrative speech where breath instructions are embedded in continuous narration
- Nudges VTT timestamps by ±0.35s to nearest audio boundary — doesn't use audio to detect or validate actual breath cycles
- Assigns phases by position in fallback mode — no audio evidence at all
- Cannot distinguish instruction-time from practice-time
- Computes rich audio features (RMS, ZCR, spectral centroid) but never uses them for phase classification
- Produces no readable summary

Real VTT data contains full narration like:
> "we'll be practicing a three-part breath, two part inhale, one part relaxed exhale... belly heart out... nice full breath... belly heart relaxed exhale"

The parser needs to understand this semantically, not just scan for cue words.

## Approach: Parallel Fusion (C)

Two independent analysis streams run in parallel, then a correlator fuses them:

1. **Transcript Semantic Segmenter** — classifies transcript into sections, extracts intended breath patterns from narrative speech
2. **Audio Breath Cycle Detector** — detects actual breath cycles from energy envelope analysis
3. **Correlator** — matches intended patterns to detected cycles, flags disagreements, produces unified timeline + readable summary

Each stream does what it's good at. Transcript provides semantics (what technique, intended counts). Audio provides ground truth (what actually happened).

## Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Analysis approach | Parallel fusion (C) | Both streams needed; transcript gives semantics, audio gives ground truth |
| Auto-correction vs flagging | Flag only | Never silently override transcript; flag disagreements for human review |
| Breath-events VTT input | No — not standard | Each MP3 always has a same-named VTT transcript; breath-events VTTs are not guaranteed |
| Output format | Structured DB + readable markdown | User needs both |
| Rhythm analysis base | Rebuild on UnifiedEvent | UnifiedEvent has intended duration, deviation, flags — richer input than raw BreathEvent |

## Module 1: Transcript Semantic Segmenter

**File:** `src/transcript_segmenter.py`
**Replaces:** `src/transcript_parser.py` (`TranscriptSemanticParser`)
**Input:** `TimedTranscript` (from `vtt.py`)
**Output:** `list[TranscriptSection]`, `list[IntendedPattern]`

### Section types

| Type | Description | Example |
|---|---|---|
| `intro` | Welcome, safety, setup | "Alright welcome all you beautiful breathing people..." |
| `technique_description` | Narrator describes technique before it starts | "we'll be practicing a three-part breath, two part inhale, one part relaxed exhale" |
| `demonstration` | Narrator demonstrates pattern out loud | "belly heart out... nice full breath... belly heart relaxed exhale" |
| `active_practice` | Breathing happens — sparse cues or silence | Long sections after demonstrations with breath cycles |
| `transition` | Brief speech between techniques | "and now we'll move to..." |
| `closing` | Integration, wrap-up | End of session speech |

### Section classification heuristics

1. **Keyword trigger detection** — scan for technique-indicating phrases: "we'll be practicing", "three-part breath", "box breathing", "Wim Hof", "holotropic", "inhale for X", "hold for X", "exhale for X", pattern descriptions like "4-7-8"
2. **Context window classification** — when a trigger is found, classify the surrounding ~30s of speech as `technique_description`
3. **Demonstration detection** — sequences of body-part + direction words in rapid succession without grammar: "belly heart out", "breathe in hold breathe out"
4. **Speech density analysis** — sections with dense speech (many words/second) = narration. Sections with sparse/no speech that follow a technique description = `active_practice`. Low speech density alone doesn't create an `active_practice` section; it must be preceded by a technique description or demonstration.
5. **Boundary detection** — transitions between section types where speech density, keyword patterns, or topic shifts occur

### Intended pattern extraction

From `technique_description` and `demonstration` sections:

- "two part inhale, one part relaxed exhale" → `I2-E1` (ratio-based)
- "inhale for four, hold for seven, exhale for eight" → `I4-H7-E8` (count-based)
- "breathe in... hold... breathe out... hold" → `I-H-E-B` (sequence-based, no counts)
- "30 breaths" → `30x connected breath` (repetition-based)

Each pattern gets a `practice_start_hint` — estimated time active practice begins (description end + transition gap).

### Unknown terms

Retain the existing unknown-term detection and pause mechanism from `grammar.py`. If the segmenter encounters an unrecognized technique name, ingestion pauses for human review.

## Module 2: Audio Breath Cycle Detector

**File:** `src/breath_cycle_detector.py`
**Extends:** `src/audio.py` (keep existing `AudioAnalyzer` as feature extractor)
**Input:** `AudioAnalysis` (from `AudioAnalyzer`)
**Output:** `list[AudioCycle]`

### Pass 1: Energy profile

1. **Smooth energy curve** — moving average (window ~300ms) on per-window RMS values
2. **Adaptive thresholding** — compute median energy, set speech/breath/silence thresholds relative to median (not fixed at 0.01). Quiet meditation vs loud Wim Hof get different thresholds.
3. **Classify each window** into:
   - `speech` — high energy, high ZCR (many frequency changes = voice)
   - `breath_sound` — moderate energy, low-mid ZCR (audible breathing)
   - `silence` — low energy below adaptive threshold

### Pass 2: Segment consolidation

1. **Merge adjacent same-class windows** into segments with start/end times
2. **Filter micro-segments** — anything <200ms absorbed into surrounding segment
3. **Reclassify ambiguous segments** — very short silence between two breath_sounds is likely a hold pause

### Pass 3: Cycle detection

1. **Identify candidate breath pairs** — `breath_sound` followed by `silence` (or vice versa) within timeout (~8s max gap)
2. **Classify phase** using energy direction:
   - Rising energy = inhale
   - Falling energy = exhale
   - Stable low energy = hold
3. **Group pairs into rounds** — round ends at longer silence (>3s), speech segment, or significant tempo change
4. **Compute per-cycle metrics** — duration, energy profile, tempo relative to neighbors

### Output

```
AudioCycle(
  round_index: int,
  phases: [AudioPhase(phase, start, end, mean_energy, zcr, spectral_centroid, energy_direction)],
  total_duration: float,
  tempo_bpm: float,
  confidence: float,
  evidence: dict
)
```

Key difference from current `AudioAnalyzer`: the current analyzer detects energy change *boundaries* (spikes). The detector classifies *what's happening between boundaries* and groups them into coherent breath cycles.

## Module 3: Correlator

**File:** `src/correlator.py`
**Replaces:** `src/hybrid.py` (`HybridTimelineMerger`)
**Input:** `list[TranscriptSection]`, `list[IntendedPattern]`, `list[AudioCycle]`
**Output:** `SessionSummary`, `list[UnifiedEvent]`, `list[CorrelationFlag]`, `str` (markdown summary)

### Step 1: Temporal alignment

1. Match each technique description to the nearest `active_practice` zone — search forward from description endpoint
2. Skip speech-overlapped cycles — cycles during dense speech are instruction/demo, not practice
3. Anchor on transitions — first silence gap >5s after description likely starts active practice

### Step 2: Pattern matching

For each matched pair (intended pattern ↔ detected cycles):

1. **Compare structure** — intended phase count vs detected phase count, order matching
   - Exact match: structure matches
   - Partial: intended `I-H-E` but audio `I-E` → flag `hold_missing`
   - No match: completely different → flag `pattern_mismatch`
2. **Compare durations** — intended count vs actual measured duration. Flag deviations.
3. **Compare tempo** — intended round count vs detected cycle count.

### Step 3: Flag generation

| Flag | Severity | Condition |
|---|---|---|
| `pattern_match` | info | Structure matches intended |
| `duration_deviation` | info | <20% off intended count |
| `hold_missing` | warning | Intended hold, audio shows no pause |
| `duration_significant` | warning | 20-50% off intended count |
| `pattern_mismatch` | review | Completely different phase structure |
| `count_major` | review | >50% off intended breath count |
| `unmatched_audio_cycles` | review | Audio cycles with no transcript description |
| `unmatched_description` | review | Described technique with no detected cycles |

### Step 4: Unified output

**Structured (DB):**

```
UnifiedEvent(
  event_index, round_index, section_type,
  phase, start_time, end_time, duration,
  intended_duration,      # from transcript (null if no intent)
  deviation_seconds, deviation_pct,
  confidence,             # high when both agree, low when they disagree
  source,                 # "both", "audio_only", "transcript_only"
  flags: [str],
  evidence: dict
)
```

**Readable summary (markdown):**

```markdown
## Session: stop-scrolling-now
Duration: 5:23 | Technique: Circular breathing (2-part inhale, 1-part exhale)

### Techniques detected
1. Circular breathing (I2-E1) — described at 3:32, practiced 3:47–5:18
   - 28 rounds detected (30 described)
   - Avg inhale: 3.1s | Avg exhale: 5.4s
   - Tempo: 14.2 BPM | Consistency: 87%
   - ⚠️ 2 rounds had no audible exhale pause (rounds 12, 19)

### Flags for review
- ⚠️ Pattern mismatch at 2:29–2:56: audio shows fast connected breathing,
  transcript describes "normal breathing through the nose"
```

## Data Structures

### Transcript side

```python
class SectionType:
    INTRO = "intro"
    TECHNIQUE_DESCRIPTION = "technique_description"
    DEMONSTRATION = "demonstration"
    ACTIVE_PRACTICE = "active_practice"
    TRANSITION = "transition"
    CLOSING = "closing"

@dataclass(frozen=True)
class TranscriptSection:
    section_type: str
    start_time: float
    end_time: float
    text: str
    word_count: int
    words_per_second: float
    confidence: float
    evidence: dict[str, Any]

@dataclass(frozen=True)
class IntendedPattern:
    phases: list[tuple[str, int | None]]
    notation: str
    rounds: int | None
    source_section_index: int
    practice_start_hint: float
    confidence: float
```

### Audio side

```python
@dataclass(frozen=True)
class AudioPhase:
    phase: str
    start_time: float
    end_time: float
    mean_energy: float
    mean_zcr: float
    spectral_centroid: float
    energy_direction: str  # "rising", "falling", "stable"

@dataclass(frozen=True)
class AudioCycle:
    round_index: int
    phases: list[AudioPhase]
    total_duration: float
    tempo_bpm: float
    confidence: float
    evidence: dict[str, Any]
```

### Fusion side

```python
class CorrelationFlag:
    PATTERN_MATCH = "pattern_match"
    DURATION_DEVIATION = "duration_deviation"
    HOLD_MISSING = "hold_missing"
    DURATION_SIGNIFICANT = "duration_significant"
    PATTERN_MISMATCH = "pattern_mismatch"
    COUNT_MAJOR = "count_major"
    UNMATCHED_AUDIO = "unmatched_audio_cycles"
    UNMATCHED_DESCRIPTION = "unmatched_description"

@dataclass(frozen=True)
class UnifiedEvent:
    event_index: int
    round_index: int
    section_type: str
    phase: str
    start_time: float
    end_time: float
    duration: float
    intended_duration: float | None
    deviation_seconds: float | None
    deviation_pct: float | None
    confidence: float
    source: str  # "both", "audio_only", "transcript_only"
    flags: list[str]
    evidence: dict[str, Any]
```

## Database Schema Changes

### New table: session_sections

```sql
CREATE TABLE IF NOT EXISTS session_sections (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    section_type TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    text TEXT NOT NULL,
    word_count INTEGER,
    words_per_second REAL,
    confidence REAL,
    evidence_json TEXT,
    sort_order INTEGER
);
```

### Extend breath_events

```sql
-- Added via ALTER TABLE if columns don't exist:
ALTER TABLE breath_events ADD COLUMN section_type TEXT DEFAULT NULL;
ALTER TABLE breath_events ADD COLUMN intended_duration REAL DEFAULT NULL;
ALTER TABLE breath_events ADD COLUMN deviation_seconds REAL DEFAULT NULL;
ALTER TABLE breath_events ADD COLUMN deviation_pct REAL DEFAULT NULL;
ALTER TABLE breath_events ADD COLUMN source TEXT DEFAULT 'both';
ALTER TABLE breath_events ADD COLUMN flags_json TEXT DEFAULT '[]';
```

### Extend rhythm_analyses

```sql
-- Store per-technique-section rhythm breakdowns
ALTER TABLE rhythm_analyses ADD COLUMN section_breakdown_json TEXT DEFAULT '{}';
```

## Pipeline Integration

### Keep (untouched)

- `pairing.py` — exact basename matching
- `progress.py` — hash-based dedup
- `domain.py` core types — `FilePair`, `BreathEvent`, `SessionSummary`, `RhythmAnalysis`, `PhaseRhythm`, `SessionRhythmMetrics`
- `vtt.py` — VTT parsing into `TimedWord`
- `db.py` schema — add columns, don't break
- `api_audio.py` — optional API fallback
- CLI structure — same commands, enriched output

### Replace

| Old | New | Why |
|---|---|---|
| `transcript_parser.py` (`TranscriptSemanticParser`) | `transcript_segmenter.py` (`TranscriptSemanticSegmenter`) | Old recognizes isolated cue words; new understands narrative speech |
| `hybrid.py` (`HybridTimelineMerger`) | `correlator.py` (`Correlator`) | Old nudges timestamps; new fuses two independent streams with flagging |

### Extend

| Module | Change |
|---|---|
| `audio.py` | Add `BreathCycleDetector` as separate class consuming `AudioAnalysis` features |
| `domain.py` | Add `TranscriptSection`, `IntendedPattern`, `AudioPhase`, `AudioCycle`, `UnifiedEvent`, `CorrelationFlag`, `SectionType` |
| `db.py` | Add `session_sections` table, extend `breath_events` columns |
| `ingest.py` | Replace parse→analyze→merge with segment→detect→correlate→store |
| `rhythm.py` | Accept `UnifiedEvent` instead of `BreathEvent`; exclude flagged rounds from consistency |
| `main.py` | Add `summary --session N` command; enrich `events` and `rhythm` output with flags |

### New pipeline flow

```
name.mp3 + name.vtt
       │
       ▼
  ┌──────────────────────────────┐
  │ TranscriptSemanticSegmenter  │  ← vtt.py output
  │ • Classify sections          │
  │ • Extract intended patterns  │
  └──────────┬───────────────────┘
             │
  ┌──────────▼───────────────────┐
  │ BreathCycleDetector          │  ← audio.py features
  │ • Classify windows           │
  │ • Consolidate segments       │
  │ • Detect cycles              │
  └──────────┬───────────────────┘
             │
  ┌──────────▼───────────────────┐
  │ Correlator                   │  ← both streams
  │ • Temporal alignment         │
  │ • Pattern matching           │
  │ • Flag generation            │
  │ • Unified event output       │
  │ • Markdown summary           │
  └──────────┬───────────────────┘
             │
     ┌───────┴───────┐
     ▼               ▼
  DB (structured)   Markdown (summary)
```

## Rhythm Analysis on Unified Events

`RhythmAnalyzer` consumes `UnifiedEvent` which includes `intended_duration` and `flags`:

- **Intended vs actual per phase** — "intended" comes from transcript-extracted patterns, not just `count_value`
- **Consistency excludes flagged rounds** — rounds with `pattern_mismatch` or `count_major` excluded from consistency scoring
- **Acceleration detection improved** — uses actual cycle durations from audio, not inferred from event count
- **Per-section rhythm** — report rhythm for each technique section independently (session may speed up through multiple techniques)

## Constraints

- Strict local/offline audio analysis (ffmpeg + numpy/scipy); API fallback only when `--api-audio-analysis` enabled and local confidence low
- Exact basename pairing: `name.mp3` + `name.vtt`
- Unknown breath techniques pause ingestion for human review
- No auto-correction — disagreements flagged, not silently overridden
- Duplicate-safe: audio+VTT hash tracking, unchanged runs skipped
- No git repo — don't commit unless user explicitly requests

## Out of scope

- Music/background separation (future enhancement)
- Cross-session learning or pattern transfer
- Video analysis
- Real-time/streaming processing
- Web UI or dashboard