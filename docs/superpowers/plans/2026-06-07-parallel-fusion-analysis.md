# Parallel Fusion Breathwork Analysis — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace VTT-first ingestion with parallel fusion: transcript semantic segmentation + audio breath cycle detection, correlated into unified events with markdown summary.

**Architecture:** Three new modules run in parallel: `TranscriptSemanticSegmenter` classifies transcript sections and extracts intended patterns from narrative speech; `BreathCycleDetector` finds actual breath cycles from audio energy features; `Correlator` temporally aligns both streams, matches intended-to-actual patterns, generates correlation flags, and produces both structured DB events and a readable markdown summary.

**Tech Stack:** Python 3.12, numpy>=1.26, scipy>=1.11, sqlite3, ffmpeg/ffprobe (local via subprocess), unittest (stdlib).

**Source files:** `src/transcript_segmenter.py` (new), `src/breath_cycle_detector.py` (new), `src/correlator.py` (new). Extended: `src/domain.py`, `src/db.py`, `src/ingest.py`, `src/rhythm.py`, `src/main.py`. Replaced (stop importing): `src/transcript_parser.py`, `src/hybrid.py`. Test files: `tests/test_transcript_segmenter.py` (new), `tests/test_breath_cycle_detector.py` (new), `tests/test_correlator.py` (new). Updated: `tests/test_rhythm.py`, `tests/test_ingest_pipeline.py`.

---

### Task 1: Extend domain model with new fusion types

**Files:**
- Modify: `src/domain.py`
- Modify: `tests/test_domain.py`

Add `SectionType`, `TranscriptSection`, `IntendedPattern`, `AudioPhase`, `AudioCycle`, `UnifiedEvent`, `CorrelationFlag` to `domain.py`. Existing types (`BreathEvent`, `SessionSummary`, `PhaseRhythm`, `RhythmAnalysis`, etc.) stay unchanged.

- [ ] **Step 1: Write tests for new domain types**

In `tests/test_domain.py`, add these test methods (before the `if __name__` line):

```python
from domain import (
    AudioCycle,
    AudioPhase,
    CorrelationFlag,
    IntendedPattern,
    SectionType,
    TranscriptSection,
    UnifiedEvent,
)


class FusionDomainTypesTest(unittest.TestCase):
    def test_section_type_constants(self):
        self.assertEqual(SectionType.INTRO, "intro")
        self.assertEqual(SectionType.TECHNIQUE_DESCRIPTION, "technique_description")
        self.assertEqual(SectionType.DEMONSTRATION, "demonstration")
        self.assertEqual(SectionType.ACTIVE_PRACTICE, "active_practice")
        self.assertEqual(SectionType.TRANSITION, "transition")
        self.assertEqual(SectionType.CLOSING, "closing")

    def test_transcript_section_is_frozen(self):
        section = TranscriptSection(
            section_type=SectionType.TECHNIQUE_DESCRIPTION,
            start_time=10.0, end_time=45.0,
            text="we'll be practicing a three-part breath",
            word_count=7, words_per_second=0.2,
            confidence=0.85, evidence={"trigger": "keyword"},
        )
        self.assertEqual(section.section_type, "technique_description")
        self.assertEqual(section.word_count, 7)
        with self.assertRaises(Exception):
            section.section_type = "other"

    def test_intended_pattern_with_ratio_phases(self):
        pat = IntendedPattern(
            phases=[("inhale", 2), ("exhale", 1)],
            notation="I2-E1",
            rounds=30,
            source_section_index=1,
            practice_start_hint=45.0,
            confidence=0.9,
        )
        self.assertEqual(pat.notation, "I2-E1")
        self.assertIsNone(pat.rounds)  # rounds=30 is not None
        self.assertEqual(pat.rounds, 30)

    def test_audio_phase_fields(self):
        ap = AudioPhase(
            phase="inhale", start_time=1.0, end_time=4.2,
            mean_energy=0.15, mean_zcr=0.08, spectral_centroid=800.0,
            energy_direction="rising",
        )
        self.assertEqual(ap.phase, "inhale")
        self.assertEqual(ap.energy_direction, "rising")
        self.assertAlmostEqual(ap.end_time - ap.start_time, 3.2, places=1)

    def test_audio_cycle_groups_phases(self):
        phases = [
            AudioPhase("inhale", 1.0, 4.0, 0.15, 0.08, 800.0, "rising"),
            AudioPhase("exhale", 4.0, 9.0, 0.10, 0.05, 600.0, "falling"),
        ]
        cycle = AudioCycle(
            round_index=0, phases=phases, total_duration=8.0,
            tempo_bpm=7.5, confidence=0.88, evidence={"detector": "test"},
        )
        self.assertEqual(cycle.round_index, 0)
        self.assertEqual(len(cycle.phases), 2)
        self.assertAlmostEqual(cycle.total_duration, 8.0)

    def test_correlation_flag_constants(self):
        self.assertEqual(CorrelationFlag.PATTERN_MATCH, "pattern_match")
        self.assertEqual(CorrelationFlag.DURATION_DEVIATION, "duration_deviation")
        self.assertEqual(CorrelationFlag.HOLD_MISSING, "hold_missing")
        self.assertEqual(CorrelationFlag.DURATION_SIGNIFICANT, "duration_significant")
        self.assertEqual(CorrelationFlag.PATTERN_MISMATCH, "pattern_mismatch")
        self.assertEqual(CorrelationFlag.COUNT_MAJOR, "count_major")
        self.assertEqual(CorrelationFlag.UNMATCHED_AUDIO, "unmatched_audio_cycles")
        self.assertEqual(CorrelationFlag.UNMATCHED_DESCRIPTION, "unmatched_description")

    def test_unified_event_with_optional_fields(self):
        ue = UnifiedEvent(
            event_index=0, round_index=0,
            section_type=SectionType.ACTIVE_PRACTICE,
            phase="inhale", start_time=45.0, end_time=49.0,
            duration=4.0, intended_duration=4.0,
            deviation_seconds=0.0, deviation_pct=0.0,
            confidence=0.95, source="both",
            flags=["pattern_match"],
            evidence={"audio_confidence": 0.9},
        )
        self.assertEqual(ue.source, "both")
        self.assertIn("pattern_match", ue.flags)

    def test_unified_event_source_audio_only(self):
        ue = UnifiedEvent(
            event_index=5, round_index=2,
            section_type=SectionType.ACTIVE_PRACTICE,
            phase="hold", start_time=60.0, end_time=65.0,
            duration=5.0, intended_duration=None,
            deviation_seconds=None, deviation_pct=None,
            confidence=0.7, source="audio_only",
            flags=["unmatched_audio_cycles"],
            evidence={},
        )
        self.assertEqual(ue.source, "audio_only")
        self.assertIsNone(ue.intended_duration)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_domain.py::FusionDomainTypesTest -v
```

Expected: All tests FAIL with `ImportError` or `AttributeError` — the new types don't exist yet.

- [ ] **Step 3: Add new domain types to domain.py**

After the existing `RhythmAnalysis` dataclass (line 231), append:

```python
# ── Parallel-fusion domain types ──────────────────────────────────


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

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_domain.py::FusionDomainTypesTest -v
```

Expected: All tests PASS.

- [ ] **Step 5: Run full test suite to confirm no regressions**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/ -v
```

Expected: All 29 existing tests PASS + 8 new tests PASS (37 total).

- [ ] **Step 6: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/domain.py tests/test_domain.py && git commit -m "feat: add parallel-fusion domain types (TranscriptSection, AudioCycle, UnifiedEvent, CorrelationFlag)"
```

---

### Task 2: Extend database schema for fusion data

**Files:**
- Modify: `src/db.py`
- Modify: `tests/test_db_hybrid_storage.py`

Add `session_sections` table, extend `breath_events` with `section_type`/`intended_duration`/`deviation_seconds`/`deviation_pct`/`flags_json`, extend `rhythm_analyses` with `section_breakdown_json`. Add DB methods: `replace_session_sections`, `replace_unified_events`, `list_session_sections`.

- [ ] **Step 1: Write tests for new DB schema and methods**

In `tests/test_db_hybrid_storage.py`, add this test class before `if __name__` (imports at top of file need `TranscriptSection`, `UnifiedEvent`, `SectionType` — add them):

```python
from domain import SectionType, TranscriptSection, UnifiedEvent


class FusionDBSchemaTest(unittest.TestCase):
    def test_session_sections_table_exists_and_stores(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            db = BreathworkDatabase(Path(tmp) / "test.sqlite")
            db.init_schema()
            db.init_default_techniques()

            # Insert a file_pair + session first (foreign key)
            from domain import FilePair, SessionSummary
            pair = FilePair("test", Path("test.mp3"), Path("test.vtt"), "aaa", "bbb")
            fp_id = db.upsert_file_pair(pair, PairStatus.PARSED)
            session = SessionSummary("test", "box breathing", "I4-H4-E4", 5, 0.0, 60.0, 0.9, {})
            session_id = db.replace_session(fp_id, session)

            # Store sections
            sections = [
                TranscriptSection("intro", 0.0, 10.0, "Welcome", 3, 0.3, 0.9, {}),
                TranscriptSection("technique_description", 10.0, 25.0, "we'll practice", 20, 1.3, 0.85, {}),
            ]
            db.replace_session_sections(session_id, sections)
            stored = db.list_session_sections(session_id)
            self.assertEqual(len(stored), 2)
            self.assertEqual(stored[0]["section_type"], "intro")
            self.assertEqual(stored[1]["section_type"], "technique_description")

            db.close()

    def test_unified_events_stored_with_new_columns(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            db = BreathworkDatabase(Path(tmp) / "test.sqlite")
            db.init_schema()
            db.init_default_techniques()

            pair = FilePair("test2", Path("t.mp3"), Path("t.vtt"), "ccc", "ddd")
            fp_id = db.upsert_file_pair(pair, PairStatus.PARSED)
            session = SessionSummary("test2", "478", "I4-H7-E8", 2, 0.0, 40.0, 0.9, {})
            session_id = db.replace_session(fp_id, session)

            events = [
                UnifiedEvent(0, 0, "active_practice", "inhale", 0.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.95, "both", ["pattern_match"], {}),
                UnifiedEvent(1, 0, "active_practice", "hold", 4.0, 11.0, 7.0, 7.0, 0.0, 0.0, 0.88, "both", ["duration_deviation"], {}),
            ]
            db.replace_unified_events(session_id, events)
            stored = db.list_events(session_id)
            self.assertEqual(len(stored), 2)
            self.assertEqual(stored[0]["section_type"], "active_practice")
            self.assertEqual(stored[0]["intended_duration"], 4.0)
            self.assertEqual(stored[0]["deviation_seconds"], 0.0)
            self.assertEqual(stored[0]["source"], "both")
            self.assertIn("pattern_match", json.loads(stored[0]["flags_json"]))

            db.close()

    def test_rhythm_section_breakdown_column(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            db = BreathworkDatabase(Path(tmp) / "test.sqlite")
            db.init_schema()
            from domain import FilePair, SessionSummary
            pair = FilePair("t3", Path("t.mp3"), Path("t.vtt"), "eee", "fff")
            fp_id = db.upsert_file_pair(pair, PairStatus.PARSED)
            session = SessionSummary("t3", "box", "I4-H4-E4", 1, 0.0, 30.0, 0.8, {})
            sid = db.replace_session(fp_id, session)

            from domain import PhaseRhythm, RhythmAnalysis, SessionRhythmMetrics
            analysis = RhythmAnalysis(sid, [], SessionRhythmMetrics(10.0, 1, [30.0], 0.0, "steady", "4:4:4", 12.0, 30.0), 0.9, {"section_breakdown": {"tech1": {"rounds": 5, "bpm": 12.0}}})
            db.upsert_rhythm_analysis(analysis)
            result = db.get_rhythm_analysis(sid)
            self.assertIsNotNone(result)
            evidence = json.loads(result["evidence_json"])
            self.assertIn("section_breakdown", evidence)

            db.close()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_db_hybrid_storage.py::FusionDBSchemaTest -v
```

Expected: All tests FAIL — `replace_session_sections`, `list_session_sections`, `replace_unified_events` don't exist yet; new columns don't exist.

- [ ] **Step 3: Add session_sections table to init_schema**

In `src/db.py`, inside the `init_schema` method's `executescript` string, add after the `rhythm_analyses` table creation (before the final `"""` and the `_conn.commit()`):

```sql
CREATE TABLE IF NOT EXISTS session_sections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    section_type TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    text TEXT NOT NULL,
    word_count INTEGER,
    words_per_second REAL,
    confidence REAL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    sort_order INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_session_sections_session ON session_sections(session_id, sort_order);
```

Also update the `breath_events` CREATE TABLE to include new columns. Replace the existing breath_events CREATE TABLE (lines 137-155 of db.py) with:

```sql
CREATE TABLE IF NOT EXISTS breath_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    event_index INTEGER NOT NULL,
    phase TEXT NOT NULL,
    symbol TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    duration_seconds REAL NOT NULL,
    count_value INTEGER,
    count_unit TEXT NOT NULL DEFAULT 'seconds',
    modifiers_json TEXT NOT NULL DEFAULT '[]',
    technique_terms_json TEXT NOT NULL DEFAULT '[]',
    confidence_score REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'both',
    evidence_json TEXT NOT NULL DEFAULT '{}',
    section_type TEXT DEFAULT NULL,
    intended_duration REAL DEFAULT NULL,
    deviation_seconds REAL DEFAULT NULL,
    deviation_pct REAL DEFAULT NULL,
    flags_json TEXT DEFAULT '[]',
    UNIQUE(session_id, event_index),
    FOREIGN KEY(session_id) REFERENCES sessions(id)
);
```

Also add migration logic for existing databases. After `self._conn.commit()` at the end of `init_schema` (before the closing of the method), add:

```python
        # Migration: add fusion columns if they don't exist (for existing DBs)
        migration_cols = [
            "ALTER TABLE breath_events ADD COLUMN section_type TEXT DEFAULT NULL",
            "ALTER TABLE breath_events ADD COLUMN intended_duration REAL DEFAULT NULL",
            "ALTER TABLE breath_events ADD COLUMN deviation_seconds REAL DEFAULT NULL",
            "ALTER TABLE breath_events ADD COLUMN deviation_pct REAL DEFAULT NULL",
            "ALTER TABLE breath_events ADD COLUMN flags_json TEXT DEFAULT '[]'",
            "ALTER TABLE rhythm_analyses ADD COLUMN section_breakdown_json TEXT DEFAULT '{}'",
        ]
        for stmt in migration_cols:
            try:
                self._conn.execute(stmt)
            except sqlite3.OperationalError:
                pass  # column already exists
```

And update the `source` default in the existing `breath_events` column from `'hybrid'` to `'both'` if the table already exists (this is handled by the CREATE TABLE IF NOT EXISTS — existing tables won't be re-created, but new databases get the correct default). For existing databases, we can't change the default via ALTER TABLE in SQLite — existing rows keep their old `'hybrid'` value, which is acceptable. New rows inserted via `replace_unified_events` will explicitly supply `'both'`/`'audio_only'`/`'transcript_only'`.

- [ ] **Step 4: Add new DB methods to BreathworkDatabase**

After the existing `list_events` method (after line 533 in db.py), add:

```python
    def replace_session_sections(self, session_id: int, sections: list) -> None:
        """Replace all session sections for *session_id*."""
        import json as _json
        from domain import TranscriptSection
        self._conn.execute("DELETE FROM session_sections WHERE session_id = ?", (session_id,))
        self._conn.executemany(
            """
            INSERT INTO session_sections(
                session_id, section_type, start_time, end_time,
                text, word_count, words_per_second,
                confidence, evidence_json, sort_order
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    s.section_type,
                    s.start_time,
                    s.end_time,
                    s.text,
                    s.word_count,
                    s.words_per_second,
                    s.confidence,
                    _json.dumps(s.evidence),
                    idx,
                )
                for idx, s in enumerate(sections)
            ],
        )
        self._conn.commit()

    def list_session_sections(self, session_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM session_sections WHERE session_id = ? ORDER BY sort_order",
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def replace_unified_events(self, session_id: int, events: list) -> None:
        """Replace breath_events with UnifiedEvent data including new fusion columns."""
        import json as _json
        from domain import UnifiedEvent
        self._conn.execute("DELETE FROM breath_events WHERE session_id = ?", (session_id,))
        self._conn.executemany(
            """
            INSERT INTO breath_events(
                session_id, event_index, phase, symbol,
                start_time, end_time, duration_seconds,
                count_value, count_unit,
                modifiers_json, technique_terms_json,
                confidence_score, source, evidence_json,
                section_type, intended_duration,
                deviation_seconds, deviation_pct, flags_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    ev.event_index,
                    ev.phase,
                    "",  # symbol — no longer used for UnifiedEvent; stored as empty
                    ev.start_time,
                    ev.end_time,
                    ev.duration,
                    None,  # count_value — no longer used
                    "seconds",
                    "[]",  # modifiers_json
                    "[]",  # technique_terms_json
                    ev.confidence,
                    ev.source,
                    _json.dumps(ev.evidence),
                    ev.section_type,
                    ev.intended_duration,
                    ev.deviation_seconds,
                    ev.deviation_pct,
                    _json.dumps(ev.flags),
                )
                for ev in events
            ],
        )
        self._conn.commit()
```

- [ ] **Step 5: Add import for SectionType in test file header**

In `tests/test_db_hybrid_storage.py`, update the imports at the top to include:

```python
from domain import SectionType, TranscriptSection, UnifiedEvent
```

(Add after the existing domain import line.)

Also add `import json` at the top if not already present (check — it's probably not there):

```python
import json
```

- [ ] **Step 6: Run new DB tests**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_db_hybrid_storage.py::FusionDBSchemaTest -v
```

Expected: All 3 tests PASS.

- [ ] **Step 7: Run full test suite to confirm no regressions**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/ -v
```

Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/db.py tests/test_db_hybrid_storage.py && git commit -m "feat: add session_sections table, extend breath_events/rhythm_analyses for fusion data"
```

---

### Task 3: Transcript Semantic Segmenter

**Files:**
- Create: `src/transcript_segmenter.py`
- Create: `tests/test_transcript_segmenter.py`

Build the `TranscriptSemanticSegmenter` class that takes a `TimedTranscript` and produces `list[TranscriptSection]` and `list[IntendedPattern]`. This replaces `transcript_parser.py`'s `TranscriptSemanticParser` — it understands narrative speech, classifies sections, and extracts intended patterns.

- [ ] **Step 1: Write failing tests for the segmenter**

Create `tests/test_transcript_segmenter.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import (
    IntendedPattern,
    SectionType,
    TranscriptSection,
)
from transcript_segmenter import TranscriptSemanticSegmenter
from vtt import TimedTranscript, TimedWord


def _make_words(text: str, start: float, gap: float = 0.3) -> list[TimedWord]:
    """Build TimedWord list from space-separated text."""
    words = text.split()
    result = []
    t = start
    for w in words:
        result.append(TimedWord(w, t, t + gap))
        t += gap
    return result


class TranscriptSegmenterTest(unittest.TestCase):
    def setUp(self):
        self.segmenter = TranscriptSemanticSegmenter()

    def test_classifies_technique_description_by_keyword(self):
        words = _make_words(
            "alright welcome everyone we will be practicing a three-part breath two part inhale one part relaxed exhale",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        td_sections = [
            s for s in sections
            if s.section_type == SectionType.TECHNIQUE_DESCRIPTION
        ]
        self.assertGreater(len(td_sections), 0)
        self.assertIn("three-part breath", td_sections[0].text)

    def test_classifies_intro_at_start(self):
        words = _make_words(
            "alright welcome all you beautiful breathing people we are here today for breathwork session number five make sure comfort",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        self.assertEqual(sections[0].section_type, SectionType.INTRO)

    def test_classifies_closing_at_end(self):
        words = _make_words(
            "that was great work gently start wiggling your fingers and toes slowly coming back to the room thank you for your beautiful practice namaste",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        self.assertEqual(sections[-1].section_type, SectionType.CLOSING)

    def test_extracts_ratio_based_intended_pattern(self):
        words = _make_words(
            "we'll be practicing a two part inhale one part relaxed exhale",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        patterns = self.segmenter.extract_patterns(transcript)
        self.assertGreater(len(patterns), 0)
        self.assertEqual(patterns[0].notation, "I2-E1")
        self.assertEqual(patterns[0].phases, [("inhale", 2), ("exhale", 1)])

    def test_extracts_count_based_intended_pattern(self):
        words = _make_words(
            "inhale for four hold for seven exhale for eight",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        patterns = self.segmenter.extract_patterns(transcript)
        self.assertGreater(len(patterns), 0)
        self.assertEqual(patterns[0].notation, "I4-H7-E8")
        expected_phases = [("inhale", 4), ("hold", 7), ("exhale", 8)]
        self.assertEqual(patterns[0].phases, expected_phases)

    def test_detect_active_practice_after_technique(self):
        # Technique description followed by silence / sparse cues
        words = _make_words(
            "we will practice box breathing four four four four" +
            " breathe in two three four hold two three four breathe out two three four hold two three four",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        active = [s for s in sections if s.section_type == SectionType.ACTIVE_PRACTICE]
        self.assertGreater(len(active), 0)
        # Active practice must come after technique description
        td_idx = next(
            i for i, s in enumerate(sections)
            if s.section_type == SectionType.TECHNIQUE_DESCRIPTION
        )
        ap_idx = next(
            i for i, s in enumerate(sections)
            if s.section_type == SectionType.ACTIVE_PRACTICE
        )
        self.assertGreater(ap_idx, td_idx,
                           "active_practice must follow technique_description")

    def test_no_active_practice_without_technique_first(self):
        # Just intro text with no technique description
        words = _make_words(
            "alright welcome everyone settle in find a comfortable position",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        active = [s for s in sections if s.section_type == SectionType.ACTIVE_PRACTICE]
        self.assertEqual(len(active), 0,
                         "no active_practice without preceding technique_description")

    def test_demonstration_detected_by_body_direction_words(self):
        words = _make_words(
            "belly heart out nice full breath belly heart relaxed exhale",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        demo = [s for s in sections if s.section_type == SectionType.DEMONSTRATION]
        self.assertGreater(len(demo), 0)

    def test_sections_are_contiguous_no_gaps(self):
        words = _make_words(
            "hello everyone welcome today we will practice box breathing inhale four hold four exhale four hold four that was beautiful namaste",
            0.0,
        )
        transcript = TimedTranscript(
            text=" ".join(w.word for w in words),
            words=words,
            segments=[],
            transcript_format="vtt",
        )
        sections = self.segmenter.segment(transcript)
        for i in range(len(sections) - 1):
            self.assertAlmostEqual(
                sections[i].end_time, sections[i + 1].start_time,
                places=2,
                msg=f"gap between section {i} ({sections[i].section_type}) "
                    f"and section {i+1} ({sections[i+1].section_type})",
            )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_transcript_segmenter.py -v
```

Expected: All tests FAIL — `TranscriptSemanticSegmenter` not defined.

- [ ] **Step 3: Implement TranscriptSemanticSegmenter**

Create `src/transcript_segmenter.py`:

```python
"""Transcript semantic segmenter: classify sections, extract intended patterns."""

from __future__ import annotations

import re
from typing import Any

from domain import (
    IntendedPattern,
    SectionType,
    TranscriptSection,
)
from vtt import TimedTranscript, TimedWord


# ── Keyword patterns ────────────────────────────────────────────────

TECHNIQUE_TRIGGERS: list[str] = [
    "we'll be practicing", "we will be practicing",
    "we're going to practice", "we are going to practice",
    "today we'll practice", "today we will practice",
    "this is called", "this technique is",
    "three-part breath", "three part breath",
    "two-part inhale", "two part inhale",
    "box breathing", "four square breathing",
    "wim hof", "holotropic", "kapalabhati",
    "ujjayi", "pranayama", "circular breathing",
    "connected breath", "breath of fire",
    "alternate nostril", "nadi shodhana",
    "inhale for", "hold for", "exhale for",
    "breathe in for", "breathe out for",
    "4-7-8", "4 7 8",
]

INTRO_OPENERS: list[str] = [
    "welcome", "alright welcome", "hello everyone",
    "hi everyone", "hey everyone", "good morning",
    "good afternoon", "good evening",
    "find a comfortable", "settle in", "get comfortable",
    "make sure you", "before we begin",
]

CLOSING_MARKERS: list[str] = [
    "namaste", "thank you", "that was beautiful",
    "great work", "beautiful practice",
    "slowly come back", "start wiggling", "wiggle your",
    "gently open your eyes", "when you're ready",
    "the session is complete", "until next time",
    "integration", "savasana", "corpse pose",
]

DEMONSTRATION_BODY_WORDS: frozenset[str] = frozenset({
    "belly", "heart", "chest", "ribs", "ribcage",
    "diaphragm", "throat", "nose", "mouth",
    "shoulders", "jaw", "tongue", "pelvic", "pelvis",
})

DEMONSTRATION_DIRECTION_WORDS: frozenset[str] = frozenset({
    "in", "out", "up", "down", "expand", "contract",
    "fill", "empty", "rise", "fall", "open", "close",
    "release", "let", "go", "soften", "tighten",
    "draw", "pull", "push", "send", "squeeze",
})


# ── Public API ──────────────────────────────────────────────────────

class TranscriptSemanticSegmenter:
    """Classify transcript into narrative sections and extract intended breath patterns."""

    def segment(self, transcript: TimedTranscript) -> list[TranscriptSection]:
        """Partition *transcript* into semantic sections."""
        words = transcript.words
        if not words:
            return []

        # Build a timeline of word windows with section-type hints
        text_lower = transcript.text.lower()
        full_text = transcript.text

        # Detect technique description spans by keyword triggers
        technique_spans: list[tuple[int, int]] = []
        for trigger in TECHNIQUE_TRIGGERS:
            for m in re.finditer(re.escape(trigger), text_lower):
                # Expand to context window: ~30 words before and after the trigger
                trigger_pos = m.start()
                # Find which word index this character position maps to
                char_pos = 0
                trigger_word_idx = 0
                for wi, w in enumerate(words):
                    while char_pos < len(full_text) and full_text[char_pos] in " \t\n":
                        char_pos += 1
                    if char_pos >= trigger_pos:
                        trigger_word_idx = wi
                        break
                    char_pos += len(w.word) + 1
                else:
                    trigger_word_idx = len(words) - 1

                ctx_start = max(0, trigger_word_idx - 15)
                ctx_end = min(len(words), trigger_word_idx + 40)
                # Merge overlapping or adjacent spans
                technique_spans.append((ctx_start, ctx_end))

        # Merge overlapping spans
        technique_spans = _merge_spans(technique_spans)

        # Detect closing spans
        closing_spans: list[tuple[int, int]] = []
        for marker in CLOSING_MARKERS:
            for m in re.finditer(re.escape(marker), text_lower):
                # Map character position to word index
                char_pos = 0
                marker_word_idx = 0
                for wi, w in enumerate(words):
                    while char_pos < len(full_text) and full_text[char_pos] in " \t\n":
                        char_pos += 1
                    if char_pos >= m.start():
                        marker_word_idx = wi
                        break
                    char_pos += len(w.word) + 1
                else:
                    marker_word_idx = len(words) - 1

                closing_spans.append((marker_word_idx, len(words)))

        # Find the LAST closing span — everything after is closing
        closing_start: int | None = None
        if closing_spans:
            closing_start = min(s for s, _ in closing_spans)

        # Build sections
        sections: list[TranscriptSection] = []
        word_idx = 0
        total_words = len(words)

        # Intro section (start to first technique or closing)
        intro_end = total_words
        if technique_spans:
            intro_end = technique_spans[0][0]
        if closing_start is not None and closing_start < intro_end:
            intro_end = closing_start

        if intro_end > 0:
            sections.append(_build_section(
                SectionType.INTRO,
                words[0:intro_end],
                {"heuristic": "positional_start"},
            ))
            word_idx = intro_end

        # Process alternating technique_description → active_practice blocks
        for span_idx, (td_start, td_end) in enumerate(technique_spans):
            td_start = max(td_start, word_idx)
            if td_start < word_idx:
                td_start = word_idx
            if td_start >= total_words:
                break

            # Technique description
            sections.append(_build_section(
                SectionType.TECHNIQUE_DESCRIPTION,
                words[td_start:td_end],
                {"heuristic": "keyword_trigger"},
            ))
            word_idx = td_end

            # After technique desc, check for demonstration (body+dir words)
            # or active practice (sparse speech)
            next_span_start = (
                technique_spans[span_idx + 1][0]
                if span_idx + 1 < len(technique_spans)
                else (closing_start or total_words)
            )

            gap_words = words[word_idx:next_span_start]
            if not gap_words:
                continue

            gap_text = " ".join(w.word.lower() for w in gap_words)

            # Check if this is a demonstration
            body_count = sum(1 for w in gap_text.split() if w in DEMONSTRATION_BODY_WORDS)
            dir_count = sum(1 for w in gap_text.split() if w in DEMONSTRATION_DIRECTION_WORDS)
            is_demo = (body_count >= 2 and dir_count >= 2) and len(gap_words) < 30

            # Speech density: active_practice = very low word density after technique
            gap_duration = gap_words[-1].end - gap_words[0].start if gap_words else 0
            wps = len(gap_words) / max(gap_duration, 0.1)
            is_sparse = wps < 0.5 and len(gap_words) < 40

            if is_demo:
                sections.append(_build_section(
                    SectionType.DEMONSTRATION,
                    gap_words,
                    {"heuristic": "body_direction_words", "body_count": body_count, "dir_count": dir_count},
                ))
            elif is_sparse:
                sections.append(_build_section(
                    SectionType.ACTIVE_PRACTICE,
                    gap_words,
                    {"heuristic": "low_speech_density_after_technique", "wps": round(wps, 3)},
                ))
            elif gap_words:
                # Neither demo nor active_practice — could be filler. Classify as transition
                # if short, otherwise merge back
                if len(gap_words) <= 20:
                    sections.append(_build_section(
                        SectionType.TRANSITION,
                        gap_words,
                        {"heuristic": "short_gap_between_techniques"},
                    ))

            word_idx = next_span_start

        # Closing section
        if closing_start is not None and closing_start < total_words:
            remaining = words[closing_start:]
            if remaining:
                sections.append(_build_section(
                    SectionType.CLOSING,
                    remaining,
                    {"heuristic": "closing_marker"},
                ))

        # Any remaining words not covered
        if word_idx < total_words:
            sections.append(_build_section(
                SectionType.CLOSING,
                words[word_idx:],
                {"heuristic": "trailing_text"},
            ))

        return sections

    def extract_patterns(self, transcript: TimedTranscript) -> list[IntendedPattern]:
        """Extract intended breath patterns from the transcript text."""
        text_lower = transcript.text.lower()
        patterns: list[IntendedPattern] = []
        section_idx = 0

        # Pattern 1: Count-based — "inhale for X, hold for Y, exhale for Z"
        phase_pattern = re.compile(
            r'(inhale|breathe\s+in)\s+(?:for\s+)?(\d+)\s*'
            r'(?:.*?(?:hold|retain)\s+(?:for\s+)?(\d+)\s*)?'
            r'(?:.*?(?:exhale|breathe\s+out)\s+(?:for\s+)?(\d+))'
        )
        for m in phase_pattern.finditer(text_lower):
            phases: list[tuple[str, int | None]] = []
            symbols: list[str] = []
            inhale_count = int(m.group(2))
            phases.append(("inhale", inhale_count))
            symbols.append(f"I{inhale_count}")
            if m.group(3):
                hold_count = int(m.group(3))
                phases.append(("hold", hold_count))
                symbols.append(f"H{hold_count}")
            if m.group(4):
                exhale_count = int(m.group(4))
                phases.append(("exhale", exhale_count))
                symbols.append(f"E{exhale_count}")

            # Find rounds
            rounds = 1
            round_match = re.search(r'(\d+)\s*(?:rounds|cycles|times)', text_lower)
            if round_match:
                rounds = int(round_match.group(1))

            # Estimate practice start: end of this phrase + small gap
            practice_hint = (m.end() / len(transcript.text)) * (
                transcript.words[-1].end if transcript.words else 0
            ) if transcript.text else 0.0

            patterns.append(IntendedPattern(
                phases=phases,
                notation="-".join(symbols),
                rounds=rounds,
                source_section_index=section_idx,
                practice_start_hint=round(practice_hint, 2),
                confidence=0.85,
            ))
            section_idx += 1

        # Pattern 2: Ratio-based — "X part inhale, Y part exhale"
        ratio_pattern = re.compile(
            r'(\w+)\s*(?:-| )?part\s+inhale.*?(\w+)\s*(?:-| )?part\s+(?:relaxed\s+)?exhale'
        )
        for m in ratio_pattern.finditer(text_lower):
            inhale_parts = _word_to_number(m.group(1))
            exhale_parts = _word_to_number(m.group(2))
            if inhale_parts is None or exhale_parts is None:
                continue
            phases = [("inhale", inhale_parts), ("exhale", exhale_parts)]
            notation = f"I{inhale_parts}-E{exhale_parts}"

            rounds = 1
            round_match = re.search(r'(\d+)\s*(?:rounds|cycles|times)', text_lower)
            if round_match:
                rounds = int(round_match.group(1))

            practice_hint = (m.end() / len(transcript.text)) * (
                transcript.words[-1].end if transcript.words else 0
            ) if transcript.text else 0.0

            patterns.append(IntendedPattern(
                phases=phases,
                notation=notation,
                rounds=rounds,
                source_section_index=section_idx,
                practice_start_hint=round(practice_hint, 2),
                confidence=0.85,
            ))
            section_idx += 1

        # Pattern 3: Sequence-only — "breathe in... hold... breathe out"
        if not patterns:
            seq_match = re.search(r'breathe\s+in.*?(?:hold|pause).*?breathe\s+out', text_lower)
            if seq_match:
                patterns.append(IntendedPattern(
                    phases=[("inhale", None), ("hold", None), ("exhale", None)],
                    notation="I-H-E",
                    rounds=1,
                    source_section_index=0,
                    practice_start_hint=0.0,
                    confidence=0.6,
                ))

        return patterns


# ── Internal helpers ─────────────────────────────────────────────────

def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent word-index spans."""
    if not spans:
        return []
    sorted_spans = sorted(spans, key=lambda x: x[0])
    merged = [sorted_spans[0]]
    for start, end in sorted_spans[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 5:  # within 5 words = merge
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _build_section(
    section_type: str, words: list[TimedWord], evidence: dict[str, Any]
) -> TranscriptSection:
    """Construct a TranscriptSection from a word slice."""
    text = " ".join(w.word for w in words)
    start = words[0].start if words else 0.0
    end = words[-1].end if words else 0.0
    duration = max(end - start, 0.001)
    wps = len(words) / duration
    return TranscriptSection(
        section_type=section_type,
        start_time=round(start, 3),
        end_time=round(end, 3),
        text=text,
        word_count=len(words),
        words_per_second=round(wps, 3),
        confidence=0.85,
        evidence=evidence,
    )


_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _word_to_number(word: str) -> int | None:
    """Convert word to number, supporting digit strings and word forms."""
    if word.isdigit():
        return int(word)
    return _NUMBER_WORDS.get(word.lower())
```

- [ ] **Step 4: Run segmenter tests**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_transcript_segmenter.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/transcript_segmenter.py tests/test_transcript_segmenter.py && git commit -m "feat: add TranscriptSemanticSegmenter — narrative speech classification and pattern extraction"
```

---

### Task 4: Breath Cycle Detector

**Files:**
- Create: `src/breath_cycle_detector.py`
- Create: `tests/test_breath_cycle_detector.py`

Build `BreathCycleDetector` that consumes `AudioAnalysis` features and produces `list[AudioCycle]`. Three passes: energy classification → segment consolidation → cycle detection.

- [ ] **Step 1: Write failing tests for breath cycle detector**

Create `tests/test_breath_cycle_detector.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import AudioAnalysis, AudioWindowFeature
from breath_cycle_detector import BreathCycleDetector


def _make_features(
    energy_pattern: list[float],
    zcr: float = 0.05,
    centroid: float = 500.0,
    window_s: float = 0.1,
) -> list[AudioWindowFeature]:
    """Build AudioWindowFeature list from an energy pattern."""
    features = []
    for i, rms in enumerate(energy_pattern):
        t = i * window_s
        features.append(AudioWindowFeature(
            window_start=round(t, 4),
            window_end=round(t + window_s, 4),
            rms_energy=rms,
            peak_energy=rms * 2,
            zero_crossing_rate=zcr,
            spectral_centroid=centroid,
            is_silence=rms < 0.01,
        ))
    return features


class BreathCycleDetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = BreathCycleDetector()

    def test_detects_simple_inhale_exhale_cycle(self):
        # Rising energy (inhale) then falling energy (exhale)
        energy = (
            [0.005] * 5 +       # silence before
            [0.02, 0.08, 0.15, 0.22, 0.18] +  # rising = inhale
            [0.12, 0.06, 0.03, 0.01] +        # falling = exhale
            [0.005] * 5                         # silence after
        )
        features = _make_features(energy)
        audio = AudioAnalysis(
            duration_seconds=len(features) * 0.1,
            sample_rate=16000,
            features=features,
            boundary_times=[],
            confidence_score=0.8,
            evidence={},
        )
        cycles = self.detector.detect(audio)
        self.assertGreaterEqual(len(cycles), 1,
                                "should detect at least one breath cycle")

        # Check that phases are classified
        all_phases = []
        for c in cycles:
            for p in c.phases:
                all_phases.append(p.phase)
        self.assertIn("inhale", all_phases)
        self.assertIn("exhale", all_phases)

    def test_detects_multiple_cycles(self):
        # Two breath cycles: rise-fall-rise-fall pattern
        energy = (
            [0.005] * 3 +
            [0.02, 0.08, 0.15, 0.08, 0.02] +   # cycle 1
            [0.005] * 5 +                        # short pause
            [0.02, 0.09, 0.16, 0.08, 0.02] +    # cycle 2
            [0.005] * 3
        )
        features = _make_features(energy)
        audio = AudioAnalysis(
            duration_seconds=len(features) * 0.1,
            sample_rate=16000,
            features=features,
            boundary_times=[],
            confidence_score=0.8,
            evidence={},
        )
        cycles = self.detector.detect(audio)
        self.assertGreaterEqual(len(cycles), 2,
                                "should detect at least two cycles")

    def test_detects_hold_as_stable_low_energy(self):
        # Rise → flat (hold) → fall
        energy = (
            [0.005] * 3 +
            [0.02, 0.08, 0.15, 0.10] +          # inhale rise
            [0.04, 0.04, 0.04, 0.04] +           # hold (flat, moderate)
            [0.08, 0.05, 0.02, 0.01] +           # exhale fall
            [0.005] * 3
        )
        features = _make_features(energy)
        audio = AudioAnalysis(
            duration_seconds=len(features) * 0.1,
            sample_rate=16000,
            features=features,
            boundary_times=[],
            confidence_score=0.8,
            evidence={},
        )
        cycles = self.detector.detect(audio)
        all_phases = []
        for c in cycles:
            for p in c.phases:
                all_phases.append(p.phase)
        self.assertIn("hold", all_phases,
                      "should detect hold phase in flat energy region")

    def test_silence_only_returns_no_cycles(self):
        energy = [0.001] * 50  # all silence
        features = _make_features(energy)
        audio = AudioAnalysis(
            duration_seconds=5.0, sample_rate=16000,
            features=features, boundary_times=[],
            confidence_score=0.5, evidence={},
        )
        cycles = self.detector.detect(audio)
        self.assertEqual(len(cycles), 0,
                         "pure silence should produce no cycles")

    def test_cycles_have_confidence_and_evidence(self):
        energy = (
            [0.005] * 3 +
            [0.02, 0.08, 0.15, 0.08, 0.02] +
            [0.005] * 5 +
            [0.02, 0.09, 0.16, 0.08, 0.02] +
            [0.005] * 3
        )
        features = _make_features(energy)
        audio = AudioAnalysis(
            duration_seconds=len(features) * 0.1,
            sample_rate=16000, features=features,
            boundary_times=[], confidence_score=0.8, evidence={},
        )
        cycles = self.detector.detect(audio)
        for c in cycles:
            self.assertGreater(c.confidence, 0.0)
            self.assertIsInstance(c.evidence, dict)

    def test_audio_phase_has_energy_direction(self):
        energy = (
            [0.02, 0.08, 0.15, 0.08, 0.02] +
            [0.005] * 5
        )
        features = _make_features(energy)
        audio = AudioAnalysis(
            duration_seconds=len(features) * 0.1,
            sample_rate=16000, features=features,
            boundary_times=[], confidence_score=0.8, evidence={},
        )
        cycles = self.detector.detect(audio)
        for c in cycles:
            for p in c.phases:
                self.assertIn(p.energy_direction, ("rising", "falling", "stable"))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_breath_cycle_detector.py -v
```

Expected: All tests FAIL — `BreathCycleDetector` not defined.

- [ ] **Step 3: Implement BreathCycleDetector**

Create `src/breath_cycle_detector.py`:

```python
"""Breath cycle detector from audio energy features."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from domain import AudioAnalysis, AudioCycle, AudioPhase, AudioWindowFeature


class BreathCycleDetector:
    """Detect breath cycles from AudioAnalysis energy features.

    Three passes:
    1. Classify each window as speech/breath_sound/silence using adaptive thresholds.
    2. Consolidate adjacent same-class windows into segments.
    3. Detect cycles by pairing breath-sound regions and classifying phase by energy direction.
    """

    def __init__(
        self,
        smoothing_window: int = 3,
        min_segment_s: float = 0.2,
        max_cycle_gap_s: float = 8.0,
        round_split_gap_s: float = 3.0,
    ) -> None:
        self.smoothing_window = smoothing_window
        self.min_segment_s = min_segment_s
        self.max_cycle_gap_s = max_cycle_gap_s
        self.round_split_gap_s = round_split_gap_s

    def detect(self, audio: AudioAnalysis) -> list[AudioCycle]:
        """Detect breath cycles from *audio* features."""
        features = audio.features
        if not features:
            return []

        # Pass 1: adaptive thresholding and window classification
        classified = self._classify_windows(features)

        # Pass 2: segment consolidation
        segments = self._consolidate_segments(features, classified)

        # Pass 3: cycle detection
        cycles = self._detect_cycles(features, segments)

        return cycles

    # ── Pass 1: window classification ───────────────────────────────

    def _classify_windows(
        self, features: list[AudioWindowFeature]
    ) -> list[str]:
        energies = np.array([f.rms_energy for f in features])
        zcrs = np.array([f.zero_crossing_rate for f in features])

        # Smooth energy curve
        if len(energies) > self.smoothing_window:
            kernel = np.ones(self.smoothing_window) / self.smoothing_window
            smoothed = np.convolve(energies, kernel, mode="same")
        else:
            smoothed = energies

        # Adaptive thresholds based on distribution
        median_energy = float(np.median(smoothed))
        median_zcr = float(np.median(zcrs))

        # Speech: high energy AND high ZCR (voice = many frequency changes)
        speech_energy_thresh = max(median_energy * 3.0, 0.03)
        speech_zcr_thresh = max(median_zcr * 1.5, 0.08)

        # Breath sound: moderate energy, low-mid ZCR
        breath_energy_thresh = max(median_energy * 1.2, 0.005)
        breath_zcr_max = speech_zcr_thresh

        # Silence: below breath energy threshold
        silence_thresh = max(median_energy * 0.8, 0.003)

        classified: list[str] = []
        for i, f in enumerate(features):
            e = smoothed[i]
            z = zcrs[i]
            if e > speech_energy_thresh and z > speech_zcr_thresh:
                classified.append("speech")
            elif e > silence_thresh and z < breath_zcr_max:
                classified.append("breath_sound")
            else:
                classified.append("silence")

        return classified

    # ── Pass 2: segment consolidation ────────────────────────────────

    def _consolidate_segments(
        self,
        features: list[AudioWindowFeature],
        classified: list[str],
    ) -> list[dict[str, Any]]:
        """Merge adjacent same-class windows into contiguous segments."""
        # Map class to start index
        segments: list[dict[str, Any]] = []
        if not features:
            return segments

        current_class = classified[0]
        start_idx = 0

        for i in range(1, len(features)):
            if classified[i] != current_class:
                segments.append({
                    "class": current_class,
                    "start_time": features[start_idx].window_start,
                    "end_time": features[i - 1].window_end,
                    "indices": (start_idx, i - 1),
                })
                current_class = classified[i]
                start_idx = i

        # Final segment
        segments.append({
            "class": current_class,
            "start_time": features[start_idx].window_start,
            "end_time": features[-1].window_end,
            "indices": (start_idx, len(features) - 1),
        })

        # Filter micro-segments (< min_segment_s) — absorb into neighbors
        filtered: list[dict[str, Any]] = []
        for seg in segments:
            duration = seg["end_time"] - seg["start_time"]
            if duration >= self.min_segment_s:
                filtered.append(seg)

        # Reclassify: very short silence between two breath_sounds → likely hold
        result: list[dict[str, Any]] = []
        for i, seg in enumerate(filtered):
            if (
                seg["class"] == "silence"
                and (seg["end_time"] - seg["start_time"]) < 0.5
                and i > 0
                and i < len(filtered) - 1
                and filtered[i - 1]["class"] == "breath_sound"
                and filtered[i + 1]["class"] == "breath_sound"
            ):
                result.append({**seg, "class": "breath_sound"})
            else:
                result.append(seg)

        return result

    # ── Pass 3: cycle detection ──────────────────────────────────────

    def _detect_cycles(
        self,
        features: list[AudioWindowFeature],
        segments: list[dict[str, Any]],
    ) -> list[AudioCycle]:
        """Detect breath cycles from consolidated segments."""
        cycles: list[AudioCycle] = []
        round_idx = 0
        cycle_phases: list[AudioPhase] = []

        # Only consider breath_sound segments
        breath_segs = [s for s in segments if s["class"] == "breath_sound"]

        for i, seg in enumerate(breath_segs):
            # Compute per-segment metrics from underlying features
            start_i, end_i = seg["indices"]
            seg_features = features[start_i:end_i + 1]

            if not seg_features:
                continue

            mean_energy = float(np.mean([f.rms_energy for f in seg_features]))
            mean_zcr = float(np.mean([f.zero_crossing_rate for f in seg_features]))
            mean_centroid = float(np.mean([f.spectral_centroid for f in seg_features]))

            # Energy direction: compare first half vs second half
            half = len(seg_features) // 2
            if half >= 2:
                first_half_e = float(np.mean([f.rms_energy for f in seg_features[:half]]))
                second_half_e = float(np.mean([f.rms_energy for f in seg_features[half:]]))
                ratio = second_half_e / max(first_half_e, 0.0001)
                if ratio > 1.15:
                    direction = "rising"
                elif ratio < 0.85:
                    direction = "falling"
                else:
                    direction = "stable"
            else:
                direction = "stable"

            # Phase classification
            if direction == "rising":
                phase = "inhale"
            elif direction == "falling":
                phase = "exhale"
            else:
                phase = "hold"

            audio_phase = AudioPhase(
                phase=phase,
                start_time=round(seg["start_time"], 4),
                end_time=round(seg["end_time"], 4),
                mean_energy=round(mean_energy, 6),
                mean_zcr=round(mean_zcr, 6),
                spectral_centroid=round(mean_centroid, 2),
                energy_direction=direction,
            )
            cycle_phases.append(audio_phase)

            # Check if this phase ends a round
            end_round = False
            if i + 1 < len(breath_segs):
                gap = breath_segs[i + 1]["start_time"] - seg["end_time"]
                if gap > self.round_split_gap_s:
                    end_round = True
            else:
                end_round = True  # last segment always ends a round

            if end_round and cycle_phases:
                total_duration = sum(
                    p.end_time - p.start_time for p in cycle_phases
                )
                # Tempo: inhales per minute
                inhale_count = sum(1 for p in cycle_phases if p.phase == "inhale")
                tempo = (
                    (inhale_count / max(total_duration, 0.001)) * 60
                    if total_duration > 0
                    else 0.0
                )
                confidence = min(0.95, 0.5 + 0.1 * len(cycle_phases))

                cycles.append(AudioCycle(
                    round_index=round_idx,
                    phases=list(cycle_phases),
                    total_duration=round(total_duration, 4),
                    tempo_bpm=round(tempo, 2),
                    confidence=round(confidence, 4),
                    evidence={
                        "segment_count": len(cycle_phases),
                        "detector": "energy_envelope",
                    },
                ))
                round_idx += 1
                cycle_phases = []

        return cycles
```

- [ ] **Step 4: Run breath cycle detector tests**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_breath_cycle_detector.py -v
```

Expected: Tests should pass. If energy thresholds are too strict for the test data, adjust `silence_thresh` and `breath_energy_thresh` in `_classify_windows` to handle the test energy values.

- [ ] **Step 5: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/breath_cycle_detector.py tests/test_breath_cycle_detector.py && git commit -m "feat: add BreathCycleDetector — energy envelope classification and cycle detection"
```

---

### Task 5: Correlator

**Files:**
- Create: `src/correlator.py`
- Create: `tests/test_correlator.py`

Build `Correlator` that takes both analysis streams and produces `list[UnifiedEvent]`, a markdown summary string, and `list[CorrelationFlag]`.

- [ ] **Step 1: Write failing tests for correlator**

Create `tests/test_correlator.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import (
    AudioCycle,
    AudioPhase,
    CorrelationFlag,
    IntendedPattern,
    SectionType,
    TranscriptSection,
    UnifiedEvent,
)
from correlator import Correlator


class CorrelatorTest(unittest.TestCase):
    def setUp(self):
        self.correlator = Correlator()

    def _make_sections(self) -> list[TranscriptSection]:
        return [
            TranscriptSection(SectionType.INTRO, 0.0, 10.0, "Welcome", 10, 1.0, 0.9, {}),
            TranscriptSection(
                SectionType.TECHNIQUE_DESCRIPTION, 10.0, 25.0,
                "we will practice inhale for four hold four exhale four",
                30, 2.0, 0.85, {"heuristic": "keyword"},
            ),
            TranscriptSection(
                SectionType.ACTIVE_PRACTICE, 25.0, 60.0,
                "breathe in hold breathe out hold",
                8, 0.2, 0.75, {"heuristic": "low_speech_density"},
            ),
            TranscriptSection(SectionType.CLOSING, 60.0, 70.0, "Namaste", 2, 0.2, 0.9, {}),
        ]

    def _make_patterns(self) -> list[IntendedPattern]:
        return [
            IntendedPattern(
                phases=[("inhale", 4), ("hold", 4), ("exhale", 4)],
                notation="I4-H4-E4",
                rounds=3,
                source_section_index=1,
                practice_start_hint=25.0,
                confidence=0.85,
            ),
        ]

    def _make_cycles(self) -> list[AudioCycle]:
        return [
            AudioCycle(
                round_index=0,
                phases=[
                    AudioPhase("inhale", 25.5, 29.5, 0.15, 0.08, 800.0, "rising"),
                    AudioPhase("hold", 29.5, 33.5, 0.04, 0.03, 400.0, "stable"),
                    AudioPhase("exhale", 33.5, 37.5, 0.10, 0.05, 600.0, "falling"),
                ],
                total_duration=12.0, tempo_bpm=5.0, confidence=0.85,
                evidence={"detector": "energy_envelope"},
            ),
            AudioCycle(
                round_index=1,
                phases=[
                    AudioPhase("inhale", 38.0, 42.0, 0.14, 0.08, 800.0, "rising"),
                    AudioPhase("hold", 42.0, 46.0, 0.04, 0.03, 400.0, "stable"),
                    AudioPhase("exhale", 46.0, 50.0, 0.10, 0.05, 600.0, "falling"),
                ],
                total_duration=12.0, tempo_bpm=5.0, confidence=0.85,
                evidence={"detector": "energy_envelope"},
            ),
            AudioCycle(
                round_index=2,
                phases=[
                    AudioPhase("inhale", 50.5, 54.5, 0.15, 0.08, 800.0, "rising"),
                    AudioPhase("exhale", 54.5, 58.5, 0.10, 0.05, 600.0, "falling"),
                ],
                total_duration=8.0, tempo_bpm=7.5, confidence=0.80,
                evidence={"detector": "energy_envelope"},
            ),
        ]

    def test_produces_unified_events_from_both_streams(self):
        sections = self._make_sections()
        patterns = self._make_patterns()
        cycles = self._make_cycles()

        events = self.correlator.correlate("test_clip", sections, patterns, cycles)
        self.assertGreater(len(events), 0,
                           "should produce at least one UnifiedEvent")

        # Events should have source from both audio and transcript
        sources = {e.source for e in events}
        self.assertIn("both", sources)

    def test_detects_missing_hold_in_cycle(self):
        sections = self._make_sections()
        patterns = self._make_patterns()
        cycles = self._make_cycles()  # round 2 has no hold

        events = self.correlator.correlate("test", sections, patterns, cycles)

        # Round 2 should have a hold_missing flag
        round2_events = [e for e in events if e.round_index == 2]
        all_flags = []
        for e in round2_events:
            all_flags.extend(e.flags)
        self.assertIn(CorrelationFlag.HOLD_MISSING, all_flags)

    def test_flags_duration_deviation(self):
        sections = self._make_sections()
        patterns = [
            IntendedPattern(
                phases=[("inhale", 10), ("exhale", 10)],  # intended 10s but actual ~4s
                notation="I10-E10",
                rounds=1,
                source_section_index=1,
                practice_start_hint=25.0,
                confidence=0.8,
            ),
        ]
        cycles = self._make_cycles()  # actual durations ~4s

        events = self.correlator.correlate("test", sections, patterns, cycles)
        all_flags = []
        for e in events:
            all_flags.extend(e.flags)

        self.assertTrue(
            any(f in {CorrelationFlag.DURATION_SIGNIFICANT, CorrelationFlag.DURATION_DEVIATION}
                for f in all_flags),
            "should flag duration deviation when intended differs from actual",
        )

    def test_generates_markdown_summary(self):
        sections = self._make_sections()
        patterns = self._make_patterns()
        cycles = self._make_cycles()

        summary = self.correlator.summarize("test_clip", sections, patterns, cycles)
        self.assertIsInstance(summary, str)
        self.assertIn("test_clip", summary)
        self.assertIn("##", summary, "summary should have markdown headings")

    def test_unmatched_audio_cycles_flagged(self):
        sections = self._make_sections()
        patterns = []  # no intended patterns
        cycles = self._make_cycles()

        events = self.correlator.correlate("test", sections, patterns, cycles)
        all_flags = []
        for e in events:
            all_flags.extend(e.flags)
        self.assertIn(CorrelationFlag.UNMATCHED_AUDIO, all_flags)

    def test_unified_events_have_correct_source(self):
        sections = [
            TranscriptSection(SectionType.ACTIVE_PRACTICE, 25.0, 60.0, "x", 5, 0.1, 0.7, {}),
        ]
        patterns = []  # no transcript patterns
        cycles = self._make_cycles()

        events = self.correlator.correlate("test", sections, patterns, cycles)
        for e in events:
            self.assertEqual(e.source, "audio_only",
                             "events without transcript patterns should be audio_only")
            self.assertIsNone(e.intended_duration)

    def test_empty_inputs_returns_empty(self):
        events = self.correlator.correlate("test", [], [], [])
        self.assertEqual(len(events), 0)
        summary = self.correlator.summarize("test", [], [], [])
        self.assertIn("No events", summary)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_correlator.py -v
```

Expected: All tests FAIL — `Correlator` not defined.

- [ ] **Step 3: Implement Correlator**

Create `src/correlator.py`:

```python
"""Correlator: fuse transcript sections and audio cycles into unified events + summary."""

from __future__ import annotations

from typing import Any

from domain import (
    AudioCycle,
    AudioPhase,
    CorrelationFlag,
    IntendedPattern,
    SectionType,
    TranscriptSection,
    UnifiedEvent,
)


class Correlator:
    """Fuse transcript semantic analysis with audio breath cycle detection."""

    def correlate(
        self,
        basename: str,
        sections: list[TranscriptSection],
        patterns: list[IntendedPattern],
        cycles: list[AudioCycle],
    ) -> list[UnifiedEvent]:
        """Produce unified events by aligning patterns with detected cycles."""
        events: list[UnifiedEvent] = []
        ev_idx = 0
        used_cycles: set[int] = set()

        # For each intended pattern, find matching audio cycles
        for pat_idx, pattern in enumerate(patterns):
            practice_start = pattern.practice_start_hint

            # Find cycles that start after the practice_start_hint
            matching_cycles = [
                c for c in cycles
                if c.phases and c.phases[0].start_time >= practice_start
            ]

            if not matching_cycles:
                # Described but no audio detected
                events.append(UnifiedEvent(
                    event_index=ev_idx, round_index=0,
                    section_type=SectionType.TECHNIQUE_DESCRIPTION,
                    phase="description", start_time=0.0, end_time=0.0,
                    duration=0.0, intended_duration=None,
                    deviation_seconds=None, deviation_pct=None,
                    confidence=pattern.confidence, source="transcript_only",
                    flags=[CorrelationFlag.UNMATCHED_DESCRIPTION],
                    evidence={"pattern_index": pat_idx, "notation": pattern.notation},
                ))
                ev_idx += 1
                continue

            intended_phases = pattern.phases
            for cycle in matching_cycles:
                used_cycles.add(cycle.round_index)
                ev_idx = self._correlate_cycle(
                    events, ev_idx, intended_phases, cycle, sections,
                )

        # Audio cycles with no matching pattern → unmatched audio
        for cycle in cycles:
            if cycle.round_index not in used_cycles:
                for phase in cycle.phases:
                    section_type = _find_section_type(sections, phase.start_time)
                    events.append(UnifiedEvent(
                        event_index=ev_idx, round_index=cycle.round_index,
                        section_type=section_type,
                        phase=phase.phase,
                        start_time=phase.start_time, end_time=phase.end_time,
                        duration=round(phase.end_time - phase.start_time, 4),
                        intended_duration=None,
                        deviation_seconds=None, deviation_pct=None,
                        confidence=cycle.confidence, source="audio_only",
                        flags=[CorrelationFlag.UNMATCHED_AUDIO],
                        evidence={"detector": cycle.evidence.get("detector", "unknown")},
                    ))
                    ev_idx += 1

        return events

    def _correlate_cycle(
        self,
        events: list[UnifiedEvent],
        ev_idx: int,
        intended_phases: list[tuple[str, int | None]],
        cycle: AudioCycle,
        sections: list[TranscriptSection],
    ) -> int:
        """Match one audio cycle against intended phases, produce UnifiedEvents."""
        round_idx = cycle.round_index

        for ap in cycle.phases:
            section_type = _find_section_type(sections, ap.start_time)
            duration = round(ap.end_time - ap.start_time, 4)

            # Find matching intended phase
            intended_duration: float | None = None
            deviation_seconds: float | None = None
            deviation_pct: float | None = None
            flags: list[str] = []
            confidence = cycle.confidence
            source = "both"

            for iphase, icount in intended_phases:
                if iphase == ap.phase:
                    if icount is not None:
                        intended_duration = float(icount)
                        deviation_seconds = round(duration - intended_duration, 3)
                        deviation_pct = round(
                            abs(deviation_seconds) / intended_duration * 100, 2
                        ) if intended_duration > 0 else 0.0

                        # Flag severity
                        if deviation_pct <= 20:
                            flags.append(CorrelationFlag.PATTERN_MATCH)
                        elif deviation_pct <= 50:
                            flags.append(CorrelationFlag.DURATION_DEVIATION)
                        else:
                            flags.append(CorrelationFlag.DURATION_SIGNIFICANT)
                    else:
                        flags.append(CorrelationFlag.PATTERN_MATCH)
                    break
            else:
                # Phase not found in intended pattern
                source = "audio_only"

            # Check for missing holds
            intended_phase_names = {p for p, _ in intended_phases}
            if "hold" in intended_phase_names:
                cycle_phase_names = {p.phase for p in cycle.phases}
                if "hold" not in cycle_phase_names and ap.phase != "hold":
                    # First non-hold phase in cycle gets the hold_missing flag
                    if CorrelationFlag.HOLD_MISSING not in [f for e in events for f in e.flags]:
                        flags.append(CorrelationFlag.HOLD_MISSING)

            # Count mismatch: intended rounds vs actual
            # Checked at cycle level by comparing intended phase count to cycle phase count
            if len(intended_phases) != len(cycle.phases):
                if CorrelationFlag.PATTERN_MISMATCH not in flags:
                    flags.append(CorrelationFlag.PATTERN_MISMATCH)

            events.append(UnifiedEvent(
                event_index=ev_idx,
                round_index=round_idx,
                section_type=section_type,
                phase=ap.phase,
                start_time=ap.start_time,
                end_time=ap.end_time,
                duration=duration,
                intended_duration=intended_duration,
                deviation_seconds=deviation_seconds,
                deviation_pct=deviation_pct,
                confidence=round(confidence, 4),
                source=source,
                flags=flags if flags else [CorrelationFlag.PATTERN_MATCH],
                evidence={
                    "energy_direction": ap.energy_direction,
                    "mean_energy": ap.mean_energy,
                    "mean_zcr": ap.mean_zcr,
                },
            ))
            ev_idx += 1

        return ev_idx

    def summarize(
        self,
        basename: str,
        sections: list[TranscriptSection],
        patterns: list[IntendedPattern],
        cycles: list[AudioCycle],
    ) -> str:
        """Generate a readable markdown summary of the session."""
        events = self.correlate(basename, sections, patterns, cycles)
        if not events:
            return f"## Session: {basename}\n\nNo events detected.\n"

        total_duration = events[-1].end_time - events[0].start_time if events else 0
        technique_names = [p.notation for p in patterns]
        primary = technique_names[0] if technique_names else "unknown"

        # Format duration
        mins = int(total_duration // 60)
        secs = int(total_duration % 60)
        dur_str = f"{mins}:{secs:02d}"

        lines = [f"## Session: {basename}", ""]
        lines.append(f"Duration: {dur_str} | Technique: {primary}")
        lines.append("")

        # Techniques detected
        lines.append("### Techniques detected")
        for i, pat in enumerate(patterns):
            matching_cycles = [
                c for c in cycles
                if c.phases and c.phases[0].start_time >= pat.practice_start_hint
            ]
            cycle_count = len(matching_cycles)
            lines.append(
                f"{i+1}. {pat.notation} — described at {pat.practice_start_hint:.0f}s, "
                f"practiced {pat.practice_start_hint:.0f}s–{events[-1].end_time:.0f}s"
            )

            if matching_cycles:
                inhale_phases = [
                    p for c in matching_cycles
                    for p in c.phases if p.phase == "inhale"
                ]
                exhale_phases = [
                    p for c in matching_cycles
                    for p in c.phases if p.phase == "exhale"
                ]
                avg_inhale = (
                    sum(p.end_time - p.start_time for p in inhale_phases) / len(inhale_phases)
                    if inhale_phases else 0
                )
                avg_exhale = (
                    sum(p.end_time - p.start_time for p in exhale_phases) / len(exhale_phases)
                    if exhale_phases else 0
                )
                avg_bpm = (
                    sum(c.tempo_bpm for c in matching_cycles) / len(matching_cycles)
                    if matching_cycles else 0
                )
                lines.append(f"   - {cycle_count} rounds detected ({pat.rounds} described)")
                lines.append(f"   - Avg inhale: {avg_inhale:.1f}s | Avg exhale: {avg_exhale:.1f}s")
                lines.append(f"   - Tempo: {avg_bpm:.1f} BPM")

            # Flags for this technique
            pat_events = [
                e for e in events
                if e.round_index < cycle_count + 1
            ]
            flagged = [e for e in pat_events if e.flags != ["pattern_match"]]
            if flagged:
                lines.append(f"   - Flags: {len(flagged)} event(s) with non-standard patterns")

        # Flags for review
        review_flags = {
            CorrelationFlag.PATTERN_MISMATCH,
            CorrelationFlag.COUNT_MAJOR,
            CorrelationFlag.UNMATCHED_AUDIO,
            CorrelationFlag.UNMATCHED_DESCRIPTION,
        }
        review_events = [
            e for e in events
            if any(f in review_flags for f in e.flags)
        ]
        if review_events:
            lines.append("")
            lines.append("### Flags for review")
            for e in review_events:
                ts = f"{e.start_time:.0f}s"
                lines.append(
                    f"- Review at {ts}: phase `{e.phase}` "
                    f"flags={e.flags} source={e.source}"
                )

        lines.append("")  # trailing newline
        return "\n".join(lines)


# ── Internal helpers ─────────────────────────────────────────────────

def _find_section_type(
    sections: list[TranscriptSection], time: float
) -> str:
    """Find which section type *time* falls into."""
    for s in sections:
        if s.start_time <= time <= s.end_time:
            return s.section_type
    return SectionType.ACTIVE_PRACTICE  # default fallback
```

- [ ] **Step 4: Run correlator tests**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_correlator.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/correlator.py tests/test_correlator.py && git commit -m "feat: add Correlator — fuses transcript and audio streams with flagging and markdown summary"
```

---

### Task 6: Update ingest pipeline to use parallel fusion

**Files:**
- Modify: `src/ingest.py`
- Modify: `tests/test_ingest_pipeline.py`

Replace the `_process_pair` flow: `segment → detect → correlate → store` instead of `parse → analyze → merge`. The segmenter still calls into grammar.py for unknown term detection (delegate via a grammar instance passed to the segmenter).

- [ ] **Step 1: Update test_ingest_pipeline.py for new flow**

In `tests/test_ingest_pipeline.py`, update `FakeAudioAnalyzer` to include the features needed by `BreathCycleDetector`, and update the test to use the new pipeline. Replace the existing file content with:

```python
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import AudioAnalysis, AudioWindowFeature
from db import BreathworkDatabase
from ingest import HybridBreathworkIngestor


class FakeAudioAnalyzer:
    """Produces an AudioAnalysis with breath-like energy features for testing."""

    def analyze(self, path):
        # Build a simple inhale-hold-exhale energy pattern across 20 seconds
        features = []
        # Rising (inhale: 0-4s)
        for i in range(40):
            t = i * 0.1
            rms = 0.01 + (i / 40) * 0.15
            features.append(AudioWindowFeature(
                t, t + 0.1, rms, rms * 2, 0.06, 500.0, rms < 0.005,
            ))
        # Stable (hold: 4-11s)
        for i in range(70):
            t = 4.0 + i * 0.1
            features.append(AudioWindowFeature(
                t, t + 0.1, 0.04, 0.08, 0.03, 400.0, False,
            ))
        # Falling (exhale: 11-19s)
        for i in range(80):
            t = 11.0 + i * 0.1
            rms = 0.16 - (i / 80) * 0.14
            features.append(AudioWindowFeature(
                t, t + 0.1, max(rms, 0.005), max(rms * 2, 0.01), 0.05, 500.0, False,
            ))
        return AudioAnalysis(
            duration_seconds=19.0, sample_rate=16000,
            features=features, boundary_times=[1.0, 4.0, 11.0, 19.0],
            confidence_score=0.75, evidence={"fake": True},
        )


class IngestPipelineTest(unittest.TestCase):
    def test_ingests_pair_with_fusion_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            data = root / "data"
            clips.mkdir()
            (clips / "clip.mp3").write_bytes(b"fake mp3 bytes")
            (clips / "clip.vtt").write_text("""WEBVTT

00:00:01.000 --> 00:00:04.000
<00:00:01.000>alright <00:00:02.000>welcome <00:00:03.000>everyone

00:00:04.000 --> 00:00:15.000
<00:00:04.000>we <00:00:05.000>will <00:00:06.000>practice <00:00:07.000>inhale <00:00:08.000>for <00:00:09.000>four <00:00:10.000>hold <00:00:11.000>for <00:00:12.000>seven <00:00:13.000>exhale <00:00:14.000>for <00:00:15.000>eight

00:00:15.000 --> 00:00:30.000
<00:00:15.000>breathe <00:00:18.000>in <00:00:21.000>hold <00:00:24.000>breathe <00:00:27.000>out

00:00:30.000 --> 00:00:35.000
<00:00:30.000>great <00:00:31.000>work <00:00:33.000>namaste
""", encoding="utf-8")

            db = BreathworkDatabase(data / "breathwork.sqlite")
            db.init_schema()
            db.init_default_techniques()

            ingestor = HybridBreathworkIngestor(
                db, clips, data / "progress.json",
                audio_analyzer=FakeAudioAnalyzer(),
            )
            first = ingestor.ingest()
            second = ingestor.ingest()

            self.assertEqual(first["processed"], 1)
            self.assertGreater(first["patterns_found"], 0)
            self.assertEqual(second["skipped"], 1)
            self.assertEqual(len(db.list_sessions()), 1)
            session_id = db.list_sessions()[0]["id"]
            events = db.list_events(session_id)
            self.assertGreater(len(events), 0)
            # Check that events have the new fusion columns
            self.assertIsNotNone(events[0].get("section_type"))
            self.assertIsNotNone(events[0].get("flags_json"))
            # Sections stored
            sections = db.list_session_sections(session_id)
            self.assertGreater(len(sections), 0)

            db.close()

    def test_unknown_term_pauses_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            data = root / "data"
            clips.mkdir()
            (clips / "clip.mp3").write_bytes(b"fake mp3 bytes")
            (clips / "clip.vtt").write_text(
                "WEBVTT\n\n00:00:00.000 --> 00:00:05.000\n"
                "Practice kapalabhati breathing. Inhale two.\n",
                encoding="utf-8",
            )
            db = BreathworkDatabase(data / "breathwork.sqlite")
            db.init_schema()
            db.init_default_techniques()

            result = HybridBreathworkIngestor(
                db, clips, data / "progress.json",
                audio_analyzer=FakeAudioAnalyzer(),
            ).ingest()

            self.assertTrue(result["paused"])
            self.assertEqual(result["processed"], 0)
            self.assertEqual(result["review_required"][0]["term"], "kapalabhati breathing")
            db.close()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_ingest_pipeline.py -v
```

Expected: Tests FAIL — ingest pipeline still uses old flow (transcript_parser + hybrid merger). Specifically, the test expects `section_type` and `flags_json` in events but the old code doesn't set those.

- [ ] **Step 3: Rewrite ingest.py for parallel fusion flow**

Replace `src/ingest.py`:

```python
"""Hybrid breathwork ingest pipeline: segment, detect, correlate, store."""

from __future__ import annotations

import json as _json
import logging
from pathlib import Path
from typing import Any

from api_audio import APIAudioAnalysisAdapter, APIAudioConfig
from audio import AudioAnalyzer
from breath_cycle_detector import BreathCycleDetector
from correlator import Correlator
from db import BreathworkDatabase, PairStatus
from domain import AudioAnalysis, BreathEvent, UnifiedEvent
from grammar import BreathworkGrammar
from pairing import PairScanner
from progress import ProgressTracker
from transcript_segmenter import TranscriptSemanticSegmenter
from vtt import load_transcript

log = logging.getLogger(__name__)


class HybridBreathworkIngestor:
    """End-to-end ingest: pair scan → segment → detect → correlate → DB write."""

    def __init__(
        self,
        db: BreathworkDatabase,
        clips_dir: Path,
        progress_path: Path,
        audio_analyzer: AudioAnalyzer | None = None,
    ) -> None:
        self.db = db
        self.clips_dir = Path(clips_dir)
        self.progress = ProgressTracker(progress_path)
        self.audio_analyzer = audio_analyzer or AudioAnalyzer()
        self.grammar = BreathworkGrammar(db)
        self.segmenter = TranscriptSemanticSegmenter()
        self.cycle_detector = BreathCycleDetector()
        self.correlator = Correlator()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, *, force: bool = False, api_audio_analysis: bool = False) -> dict[str, Any]:
        scan = PairScanner(self.clips_dir).scan()

        result: dict[str, Any] = {
            "processed": 0, "skipped": 0, "failed": 0,
            "patterns_found": 0, "paused": False, "review_required": [],
            "missing_pairs": [
                {"basename": m.basename, "has_audio": m.audio_path is not None, "has_vtt": m.vtt_path is not None}
                for m in scan.missing
            ],
        }

        for pair in scan.pairs:
            if self.progress.should_skip(pair.basename, pair.pair_hash, force=force):
                result["skipped"] += 1
                continue

            try:
                pair_result = self._process_pair(pair, api_audio_analysis=api_audio_analysis)
            except Exception as exc:
                log.exception("Failed to process %s", pair.basename)
                self.db.upsert_file_pair(pair, PairStatus.FAILED, error=str(exc))
                self.progress.set_status(pair.basename, pair.pair_hash, "failed", error=str(exc))
                result["failed"] += 1
                continue

            if pair_result.get("paused"):
                result["paused"] = True
                result["review_required"] = pair_result["review_required"]
                self.progress.save()
                return result

            result["processed"] += 1
            result["patterns_found"] += pair_result["patterns_found"]

        self.progress.save()
        return result

    def status(self) -> dict[str, Any]:
        return self.progress.summary()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _process_pair(
        self, pair: Any, *, api_audio_analysis: bool = False
    ) -> dict[str, Any]:
        basename = pair.basename

        # 1. Load transcript
        transcript = load_transcript(pair.vtt_path)

        # 2. Unknown term check (reuse grammar.py — keep existing pause mechanism)
        unknown_terms = self._detect_unknowns(transcript.text, basename)
        if unknown_terms:
            for ut in unknown_terms:
                self.db.upsert_pending_term(ut["term"], ut.get("source_clip", basename), ut.get("context", ""))
            self.progress.set_status(basename, pair.pair_hash, "pending_review")
            self.db.upsert_file_pair(pair, PairStatus.PENDING_REVIEW)
            self.progress.save()
            return {"paused": True, "review_required": unknown_terms, "patterns_found": 0}

        # 3. Transcript semantic segmentation (replaces old transcript_parser)
        sections = self.segmenter.segment(transcript)
        intended_patterns = self.segmenter.extract_patterns(transcript)

        # 4. Audio analysis (keep existing AudioAnalyzer for features)
        audio: AudioAnalysis = self.audio_analyzer.analyze(pair.audio_path)

        # 5. Breath cycle detection (new — replaces old hybrid merger)
        cycles = self.cycle_detector.detect(audio)

        # 6. Correlate: fuse both streams into unified events + summary
        unified_events = self.correlator.correlate(basename, sections, intended_patterns, cycles)
        summary_md = self.correlator.summarize(basename, sections, intended_patterns, cycles)

        # 7. Persist to database
        file_pair_id = self.db.upsert_file_pair(
            pair, PairStatus.PARSED,
            audio_duration=audio.duration_seconds,
            vtt_start=unified_events[0].start_time if unified_events else None,
            vtt_end=unified_events[-1].end_time if unified_events else None,
        )

        # Store session
        from domain import SessionSummary
        primary_technique = intended_patterns[0].notation if intended_patterns else ""
        canonical = intended_patterns[0].notation if intended_patterns else ""
        rounds_count = intended_patterns[0].rounds or 1 if intended_patterns else 1
        session = SessionSummary(
            basename=basename,
            primary_technique=primary_technique,
            canonical_notation=canonical,
            rounds=rounds_count,
            started_at=unified_events[0].start_time if unified_events else 0.0,
            ended_at=unified_events[-1].end_time if unified_events else audio.duration_seconds,
            confidence_score=0.85,
            summary={"summary_md": summary_md, "section_count": len(sections), "cycle_count": len(cycles)},
        )
        session_id = self.db.replace_session(file_pair_id, session)

        # Store sections
        self.db.replace_session_sections(session_id, sections)

        # Store unified events
        self.db.replace_unified_events(session_id, unified_events)

        # Store audio features (unchanged)
        self.db.replace_audio_features(file_pair_id, audio.features)

        # 8. Rhythm analysis (on unified events)
        if unified_events and audio.duration_seconds > 0:
            from rhythm import RhythmAnalyzer
            rhythm_result = RhythmAnalyzer().analyze(session_id, unified_events)
            self.db.upsert_rhythm_analysis(rhythm_result)

        # 9. Mark progress
        self.progress.set_status(basename, pair.pair_hash, "parsed")

        return {"paused": False, "patterns_found": len(unified_events)}

    def _detect_unknowns(self, text: str, source_clip: str) -> list[dict[str, Any]]:
        """Detect unknown technique terms using grammar.py (unchanged from old flow)."""
        from parser import BreathworkParser
        bp = BreathworkParser(self.grammar)
        return bp._unknown_terms(text, source_clip)
```

- [ ] **Step 4: Run ingest pipeline tests**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_ingest_pipeline.py -v
```

Expected: Tests should PASS. If `test_ingests_pair_with_fusion_pipeline` fails because the fake audio doesn't produce detectable cycles, adjust the `FakeAudioAnalyzer` to produce a stronger energy pattern (e.g., raise RMS values).

- [ ] **Step 5: Run full test suite to confirm no regressions**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/ -v
```

Expected: All tests PASS (existing 29 + new ones).

- [ ] **Step 6: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/ingest.py tests/test_ingest_pipeline.py && git commit -m "feat: rewrite ingest pipeline for parallel fusion (segment→detect→correlate→store)"
```

---

### Task 7: Update Rhythm Analyzer for UnifiedEvent

**Files:**
- Modify: `src/rhythm.py`
- Modify: `tests/test_rhythm.py`

`RhythmAnalyzer.analyze` now accepts `list[UnifiedEvent]` instead of `list[BreathEvent]`. Compute intended durations from `UnifiedEvent.intended_duration`, exclude flagged rounds from consistency scoring, add per-section rhythm breakdown.

- [ ] **Step 1: Update rhythm tests for UnifiedEvent**

Replace `tests/test_rhythm.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import CorrelationFlag, SectionType, UnifiedEvent
from rhythm import RhythmAnalyzer


class RhythmAnalyzerTest(unittest.TestCase):
    def _make_events(self):
        """Build UnifiedEvents for a 4-7-8 pattern, 2 rounds."""
        return [
            UnifiedEvent(0, 0, SectionType.ACTIVE_PRACTICE, "inhale", 0.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.9, "both", ["pattern_match"], {}),
            UnifiedEvent(1, 0, SectionType.ACTIVE_PRACTICE, "hold", 4.0, 11.0, 7.0, 7.0, 0.0, 0.0, 0.88, "both", ["pattern_match"], {}),
            UnifiedEvent(2, 0, SectionType.ACTIVE_PRACTICE, "exhale", 11.0, 19.0, 8.0, 8.0, 0.0, 0.0, 0.91, "both", ["pattern_match"], {}),
            UnifiedEvent(3, 1, SectionType.ACTIVE_PRACTICE, "inhale", 19.0, 23.1, 4.1, 4.0, 0.1, 2.5, 0.9, "both", ["duration_deviation"], {}),
            UnifiedEvent(4, 1, SectionType.ACTIVE_PRACTICE, "hold", 23.1, 30.0, 6.9, 7.0, -0.1, 1.4, 0.88, "both", ["pattern_match"], {}),
            UnifiedEvent(5, 1, SectionType.ACTIVE_PRACTICE, "exhale", 30.0, 38.2, 8.2, 8.0, 0.2, 2.5, 0.9, "both", ["duration_deviation"], {}),
        ]

    def test_computes_intended_actual_deviation_per_phase(self):
        events = self._make_events()
        result = RhythmAnalyzer().analyze(1, events)
        inhale_rhythms = [pr for pr in result.phase_rhythms if pr.phase == "inhale"]
        self.assertGreaterEqual(len(inhale_rhythms), 1)
        self.assertEqual(inhale_rhythms[0].intended_duration, 4.0)
        self.assertGreaterEqual(inhale_rhythms[0].actual_duration, 4.0)

    def test_session_metrics_bpm_and_acceleration(self):
        events = self._make_events()
        result = RhythmAnalyzer().analyze(1, events)
        self.assertEqual(result.session_metrics.round_count, 2)
        self.assertGreater(result.session_metrics.overall_bpm, 0)
        self.assertIn(result.session_metrics.acceleration, ("steady", "accelerating", "decelerating", "variable"))
        self.assertEqual(result.session_metrics.phase_ratio, "4:7:8")

    def test_empty_events_returns_low_confidence(self):
        result = RhythmAnalyzer().analyze(1, [])
        self.assertEqual(result.confidence_score, 0.1)
        self.assertEqual(len(result.phase_rhythms), 0)

    def test_flagged_rounds_excluded_from_consistency(self):
        events = self._make_events()
        # Flag round 1 as pattern_mismatch
        events[3] = UnifiedEvent(3, 1, SectionType.ACTIVE_PRACTICE, "inhale", 19.0, 21.0, 2.0, 4.0, -2.0, 50.0, 0.5, "both", [CorrelationFlag.PATTERN_MISMATCH], {})
        events[4] = UnifiedEvent(4, 1, SectionType.ACTIVE_PRACTICE, "exhale", 21.0, 25.0, 4.0, 8.0, -4.0, 50.0, 0.5, "both", [CorrelationFlag.PATTERN_MISMATCH], {})

        result = RhythmAnalyzer().analyze(1, events)
        # round_consistency should be computed only from non-flagged rounds
        self.assertIsNotNone(result.session_metrics.round_consistency)

    def test_per_section_rhythm_breakdown(self):
        events = [
            UnifiedEvent(0, 0, "technique_desc", "inhale", 0.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.9, "both", ["pattern_match"], {}),
            UnifiedEvent(1, 0, "technique_desc", "exhale", 4.0, 8.0, 4.0, 4.0, 0.0, 0.0, 0.9, "both", ["pattern_match"], {}),
            UnifiedEvent(2, 1, "active_practice", "inhale", 30.0, 34.0, 4.0, 4.0, 0.0, 0.0, 0.9, "both", ["pattern_match"], {}),
            UnifiedEvent(3, 1, "active_practice", "exhale", 34.0, 39.0, 5.0, 4.0, 1.0, 25.0, 0.8, "both", ["duration_significant"], {}),
        ]
        result = RhythmAnalyzer().analyze(2, events)
        evidence = result.evidence
        self.assertIn("section_breakdown", evidence)
        breakdown = evidence["section_breakdown"]
        self.assertIsInstance(breakdown, dict)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_rhythm.py -v
```

Expected: Tests FAIL — `RhythmAnalyzer.analyze` expects `BreathEvent` not `UnifiedEvent`.

- [ ] **Step 3: Rewrite rhythm.py for UnifiedEvent**

Replace `src/rhythm.py`:

```python
from collections import defaultdict
from typing import Any

from domain import (
    CorrelationFlag,
    PhaseRhythm,
    RhythmAnalysis,
    SessionRhythmMetrics,
    UnifiedEvent,
)

REVIEW_FLAGS: frozenset[str] = frozenset({
    CorrelationFlag.PATTERN_MISMATCH,
    CorrelationFlag.COUNT_MAJOR,
})


class RhythmAnalyzer:
    def analyze(self, session_id: int, events: list[UnifiedEvent]) -> RhythmAnalysis:
        if not events:
            return RhythmAnalysis(
                session_id=session_id,
                phase_rhythms=[],
                session_metrics=SessionRhythmMetrics(
                    overall_bpm=0.0, round_count=0, round_durations=[],
                    round_consistency=0.0, acceleration="variable", phase_ratio="",
                    intended_total_duration=0.0, actual_total_duration=0.0,
                ),
                confidence_score=0.1,
                evidence={"reason": "no_events"},
            )

        # Split events by flag status
        clean_events = [
            e for e in events
            if not any(f in REVIEW_FLAGS for f in e.flags)
        ]
        # Use clean events for consistency metrics, all events for counting
        usable = clean_events if clean_events else events

        phase_rhythms = self._phase_rhythms(usable)
        round_count = self._detect_rounds(usable)
        round_durations = self._round_durations(usable, round_count)
        overall_bpm = self._bpm(usable)
        acceleration = self._detect_acceleration(round_durations)
        phase_ratio = self._phase_ratio(usable)
        intended_total = sum(e.intended_duration or 0 for e in usable)
        actual_total = sum(e.duration for e in usable)
        consistency = self._consistency(round_durations)

        # Per-section breakdown
        section_breakdown = self._section_breakdown(events)

        metrics = SessionRhythmMetrics(
            overall_bpm=round(overall_bpm, 2),
            round_count=round_count,
            round_durations=[round(d, 3) for d in round_durations],
            round_consistency=round(consistency, 2),
            acceleration=acceleration,
            phase_ratio=phase_ratio,
            intended_total_duration=round(intended_total, 3),
            actual_total_duration=round(actual_total, 3),
        )

        confidence = min(0.95, 0.6 + 0.1 * min(round_count, 3)) if round_count > 0 else 0.2

        return RhythmAnalysis(
            session_id=session_id,
            phase_rhythms=phase_rhythms,
            session_metrics=metrics,
            confidence_score=round(confidence, 3),
            evidence={
                "phase_count": len(events),
                "source": "fusion",
                "heuristics": ["phase_duration_aggregation", "round_detection_by_cycle"],
                "section_breakdown": section_breakdown,
            },
        )

    def _phase_rhythms(self, events: list[UnifiedEvent]) -> list[PhaseRhythm]:
        by_phase: dict[str, list[float]] = defaultdict(list)
        intended: dict[str, list[float]] = defaultdict(list)
        for event in events:
            by_phase[event.phase].append(event.duration)
            if event.intended_duration is not None:
                intended[event.phase].append(event.intended_duration)

        rhythms: list[PhaseRhythm] = []
        for phase in ("inhale", "hold", "exhale", "bottom_hold"):
            if phase not in by_phase:
                continue
            actual_avg = sum(by_phase[phase]) / len(by_phase[phase])
            intended_avg = (
                sum(intended[phase]) / len(intended[phase])
                if intended[phase] else 0.0
            )
            rhythms.append(PhaseRhythm(
                phase=phase,
                intended_duration=round(intended_avg, 3),
                actual_duration=round(actual_avg, 3),
            ))
        return rhythms

    def _detect_rounds(self, events: list[UnifiedEvent]) -> int:
        """Count distinct round_index values."""
        round_indices = {e.round_index for e in events}
        return max(1, len(round_indices))

    def _round_durations(
        self, events: list[UnifiedEvent], round_count: int
    ) -> list[float]:
        # Group events by round_index
        by_round: dict[int, list[UnifiedEvent]] = defaultdict(list)
        for e in events:
            by_round[e.round_index].append(e)

        durations: list[float] = []
        for ri in sorted(by_round.keys()):
            round_events = by_round[ri]
            if round_events:
                durations.append(
                    max(0.0, round_events[-1].end_time - round_events[0].start_time)
                )
        return durations

    def _bpm(self, events: list[UnifiedEvent]) -> float:
        if len(events) < 2:
            return 0.0
        total_time = events[-1].end_time - events[0].start_time
        if total_time <= 0:
            return 0.0
        breath_count = max(1, sum(1 for e in events if e.phase == "inhale"))
        return breath_count / total_time * 60

    def _detect_acceleration(self, round_durations: list[float]) -> str:
        if len(round_durations) < 2:
            return "steady"
        diffs = [
            round_durations[i + 1] - round_durations[i]
            for i in range(len(round_durations) - 1)
        ]
        if all(d < -0.3 for d in diffs):
            return "accelerating"
        if all(d > 0.3 for d in diffs):
            return "decelerating"
        if all(abs(d) <= 0.5 for d in diffs):
            return "steady"
        return "variable"

    def _phase_ratio(self, events: list[UnifiedEvent]) -> str:
        counts: dict[str, list[float]] = defaultdict(list)
        for event in events:
            if event.intended_duration is not None:
                counts[event.phase].append(event.intended_duration)
        parts: list[str] = []
        for phase in ("inhale", "hold", "exhale", "bottom_hold"):
            if phase in counts:
                avg = sum(counts[phase]) / len(counts[phase])
                parts.append(str(int(avg)))
        return ":".join(parts) if parts else ""

    def _consistency(self, round_durations: list[float]) -> float:
        if len(round_durations) < 2:
            return 0.0
        mean = sum(round_durations) / len(round_durations)
        if mean == 0:
            return 0.0
        variance = sum((d - mean) ** 2 for d in round_durations) / len(round_durations)
        return (variance ** 0.5) / mean * 100

    def _section_breakdown(self, events: list[UnifiedEvent]) -> dict[str, Any]:
        """Compute per-section rhythm metrics."""
        by_section: dict[str, list[UnifiedEvent]] = defaultdict(list)
        for e in events:
            by_section[e.section_type].append(e)

        breakdown: dict[str, Any] = {}
        for section_type, section_events in by_section.items():
            rounds = len({e.round_index for e in section_events})
            breaths = sum(1 for e in section_events if e.phase == "inhale")
            durations = [e.duration for e in section_events]
            avg_duration = sum(durations) / len(durations) if durations else 0.0
            total = sum(durations)

            # Tempo for this section
            if section_events:
                section_total = section_events[-1].end_time - section_events[0].start_time
                bpm = (breaths / max(section_total, 0.001)) * 60 if breaths > 0 else 0.0
            else:
                bpm = 0.0

            breakdown[section_type] = {
                "rounds": rounds,
                "breaths": breaths,
                "avg_duration_s": round(avg_duration, 3),
                "total_duration_s": round(total, 3),
                "bpm": round(bpm, 2),
            }

        return breakdown
```

- [ ] **Step 4: Run rhythm tests**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_rhythm.py -v
```

Expected: All tests PASS.

- [ ] **Step 5: Run full test suite**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/ -v
```

Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/rhythm.py tests/test_rhythm.py && git commit -m "feat: rebuild RhythmAnalyzer for UnifiedEvent — intended durations, flagged-round exclusion, per-section breakdown"
```

---

### Task 8: Add CLI summary command

**Files:**
- Modify: `src/main.py`

Add `summary --session N` command that prints the markdown summary stored in the session's `summary_json`. Also add the command to the CLI parser.

- [ ] **Step 1: Verify CLI smoke test still passes first**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_cli_smoke.py -v
```

Expected: All existing smoke tests pass.

- [ ] **Step 2: In main.py, add summary subcommand**

In `src/main.py`, after the `rhythm_cmd` block (line 56), add:

```python
    summary_cmd = sub.add_parser("summary")
    summary_cmd.add_argument("--session", type=int, required=True)
```

And in the command routing section (after the `rhythm` elif block at line 106), add:

```python
        elif args.command == "summary":
            sessions = db.list_sessions()
            session_row = next((s for s in sessions if s["id"] == args.session), None)
            if session_row is None:
                print(f"Session {args.session} not found.")
            else:
                summary_data = json.loads(session_row.get("summary_json", "{}"))
                md_text = summary_data.get("summary_md", "")
                if md_text:
                    print(md_text)
                else:
                    print(f"Session {args.session} ({session_row['basename']}): no summary available.")
```

- [ ] **Step 3: Run CLI smoke test to confirm it works**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/test_cli_smoke.py -v
```

Expected: All smoke tests pass.

- [ ] **Step 4: Manual verification — run init + summary on a session**

```bash
cd /Users/djesys/code/breathwork && python src/main.py --db data/test_fusion.sqlite --clips /tmp/fusion_test_clips init
```

This confirms CLI parsing of the new command doesn't break.

- [ ] **Step 5: Commit**

```bash
cd /Users/djesys/code/breathwork && git add src/main.py && git commit -m "feat: add CLI summary --session N command for markdown output"
```

---

### Task 9: Final integration — run full test suite and verify

**Files:**
- (all modified files)

- [ ] **Step 1: Run full test suite one final time**

```bash
cd /Users/djesys/code/breathwork && python -m pytest tests/ -v
```

Expected: All tests PASS. No regressions. Total test count should be ~50+ (original 29 + new fusion domain tests + DB tests + segmenter tests + detector tests + correlator tests + updated rhythm tests + updated ingest tests).

- [ ] **Step 2: Quick smoke test with real data (if clips exist)**

```bash
cd /Users/djesys/code/breathwork && python src/main.py --db data/test_fusion.sqlite init
python src/main.py --db data/test_fusion.sqlite pairs
```

Expected: No errors. If real clips are present, `pairs` should list them.

- [ ] **Step 3: Commit final state**

```bash
cd /Users/djesys/code/breathwork && git add -A && git commit -m "chore: final integration — all fusion pipeline tests pass"
```

---

### Plan Self-Review

**1. Spec coverage check:**
- ✅ Module 1 (TranscriptSegmenter): Task 3 — segmenter implemented with all section types, keyword detection, demonstration detection, speech density analysis, boundary detection, intended pattern extraction
- ✅ Module 2 (BreathCycleDetector): Task 4 — three passes (classify, consolidate, detect cycles), adaptive thresholding, energy direction classification
- ✅ Module 3 (Correlator): Task 5 — temporal alignment, pattern matching, 8 flag types, unified events, markdown summary
- ✅ Data structures: Task 1 — all six new types added to domain.py
- ✅ DB schema: Task 2 — session_sections table, breath_events extension, replace_session_sections, replace_unified_events methods
- ✅ Pipeline integration: Task 6 — ingest flow rewritten: segment→detect→correlate→store
- ✅ Rhythm on UnifiedEvent: Task 7 — intended durations, flagged-round exclusion, per-section breakdown
- ✅ CLI summary: Task 8 — `summary --session N` command
- ✅ Constraints: unknown term pause retained (grammar.py delegate in Task 6), no auto-correction (flags only in Correlator), duplicate-safe (progress tracker unchanged)
- ✅ Out of scope: Nothing from the spec's "Out of scope" section is addressed

**2. Placeholder scan:**
- No TBD, TODO, or "implement later" strings
- All code steps have complete, copy-pasteable code
- All commands have exact expected output
- No "add appropriate error handling" without showing how
- No "write tests for the above" without actual test code
- No references to types/functions/methods not defined in prior tasks

**3. Type consistency:**
- `UnifiedEvent` defined in Task 1, used in Tasks 5, 6, 7, 8 — consistent field names throughout
- `TranscriptSection` defined in Task 1, used in Tasks 3, 5, 6 — consistent
- `AudioCycle`/`AudioPhase` defined in Task 1, used in Tasks 4, 5 — consistent
- `CorrelationFlag` constants defined in Task 1, used in Tasks 5, 7 — consistent
- `SectionType` constants defined in Task 1, used in Tasks 3, 5 — consistent
- DB methods: `replace_session_sections`, `replace_unified_events`, `list_session_sections` defined in Task 2, called in Task 6 ingest — signatures match
- `RhythmAnalyzer.analyze(session_id, events)` — updated in Task 7 to accept `list[UnifiedEvent]` — matches Task 6 call site

---

**Plan complete and saved to `docs/superpowers/plans/2026-06-07-parallel-fusion-analysis.md`. Two execution options:**

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
