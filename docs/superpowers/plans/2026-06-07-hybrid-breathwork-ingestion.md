# Hybrid Breathwork Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a duplicate-safe breathwork ingestion pipeline that reads basename-matched `.mp3` + `.vtt` pairs and stores session summaries plus timed breath events with confidence and evidence.

**Architecture:** Use a local-first layered pipeline: pair scanning, progress tracking, VTT semantic parsing, local audio feature analysis, hybrid event merging, optional API fallback, strict unknown-term review, and SQLite persistence. Keep CLI orchestration separate from parsing and storage so each unit can be tested independently.

**Tech Stack:** Python 3.11+, SQLite, WebVTT parsing already in `src/vtt.py`, `ffmpeg`/`ffprobe`, `numpy`, `scipy`, `unittest`, optional HTTP JSON API adapter using stdlib `urllib`.

---

## Current Project State

- Project root: `/Users/djesys/code/breathwork`
- Existing CLI: `src/main.py`
- Existing storage: `src/db.py`
- Existing VTT parser: `src/vtt.py`
- Existing simple transcript parser: `src/parser.py`
- Existing extractor: `src/extractor.py`
- Existing tests: `tests/test_breathwork.py`
- Project is not a git repository. Do not run `git commit` unless the user explicitly initializes git or asks for commits.

## File Structure

Create or modify these files:

- Create `requirements.txt`: runtime dependencies for local audio analysis.
- Create `src/domain.py`: dataclasses and constants shared by parser, audio analyzer, merger, API adapter, and repository.
- Create `src/pairing.py`: exact basename `.mp3` + `.vtt` pairing and unpaired-file reporting.
- Create `src/progress.py`: JSON progress state keyed by basename and pair hash.
- Create `src/transcript_parser.py`: semantic VTT analysis into candidate transcript events and technique terms.
- Create `src/audio.py`: `ffmpeg`/`ffprobe` decoding and windowed feature extraction.
- Create `src/hybrid.py`: transcript/audio/API reconciliation into final `BreathEvent` rows.
- Create `src/api_audio.py`: optional API fallback interface, disabled unless configured.
- Create `src/ingest.py`: ingestion use case orchestration.
- Modify `src/db.py`: add pair/session/event/audio-feature tables and repository methods while preserving existing tables.
- Modify `src/main.py`: add `pairs`, `sessions`, `events`, and ingestion flags.
- Modify `README.md`: update setup and execution instructions.
- Add tests:
  - `tests/test_domain.py`
  - `tests/test_pairing_progress.py`
  - `tests/test_db_hybrid_storage.py`
  - `tests/test_transcript_parser.py`
  - `tests/test_audio.py`
  - `tests/test_hybrid.py`
  - `tests/test_api_audio.py`
  - `tests/test_ingest_pipeline.py`

---

### Task 1: Dependencies and domain model

**Files:**
- Create: `requirements.txt`
- Create: `src/domain.py`
- Test: `tests/test_domain.py`

- [ ] **Step 1: Write the failing domain tests**

Create `tests/test_domain.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import BreathEvent, FilePair, NumberParser, PairStatus


class DomainTest(unittest.TestCase):
    def test_number_parser_supports_digits_and_words(self):
        self.assertEqual(NumberParser.parse("4"), 4)
        self.assertEqual(NumberParser.parse("four"), 4)
        self.assertEqual(NumberParser.parse("twenty one"), 21)
        self.assertEqual(NumberParser.parse("sixty"), 60)
        self.assertIsNone(NumberParser.parse("many"))

    def test_breath_event_duration_is_calculated(self):
        event = BreathEvent(
            event_index=0,
            phase="inhale",
            symbol="I",
            start_time=1.25,
            end_time=5.75,
            count_value=4,
            count_unit="seconds",
            modifiers=["N"],
            technique_terms=["4-7-8 breathing"],
            confidence_score=0.9,
            source="hybrid",
            evidence={"heuristics": ["cue_word_phase"]},
        )
        self.assertEqual(event.duration_seconds, 4.5)

    def test_file_pair_hash_combines_audio_and_vtt(self):
        pair = FilePair(
            basename="clip-a",
            audio_path=Path("clip-a.mp3"),
            vtt_path=Path("clip-a.vtt"),
            audio_hash="aaa",
            vtt_hash="bbb",
        )
        self.assertEqual(pair.pair_hash, "aaa:bbb")
        self.assertEqual(PairStatus.PARSED, "parsed")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and verify it fails because `domain` does not exist**

Run:

```bash
python3 -m unittest tests/test_domain.py
```

Expected: failure with `ModuleNotFoundError: No module named 'domain'`.

- [ ] **Step 3: Add runtime dependencies**

Create `requirements.txt`:

```text
numpy>=1.26
scipy>=1.11
```

- [ ] **Step 4: Create the domain module**

Create `src/domain.py`:

```python
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class PairStatus:
    PARSED = "parsed"
    PENDING_REVIEW = "pending_review"
    FAILED = "failed"
    MISSING_PAIR = "missing_pair"
    SKIPPED = "skipped"


class EventPhase:
    INHALE = "inhale"
    EXHALE = "exhale"
    HOLD = "hold"
    BOTTOM_HOLD = "bottom_hold"
    REST = "rest"
    INSTRUCTION = "instruction"
    UNKNOWN = "unknown"


class EventSource:
    TRANSCRIPT = "transcript"
    AUDIO = "audio"
    HYBRID = "hybrid"
    API_HYBRID = "api_hybrid"


class NumberParser:
    UNITS = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
        "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
        "eighteen": 18, "nineteen": 19,
    }
    TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}

    @classmethod
    def parse(cls, value: str) -> int | None:
        token = " ".join(value.lower().replace("-", " ").split())
        if token.isdigit():
            number = int(token)
            return number if 0 <= number <= 60 else None
        if token in cls.UNITS:
            return cls.UNITS[token]
        if token in cls.TENS:
            return cls.TENS[token]
        parts = token.split()
        if len(parts) == 2 and parts[0] in cls.TENS and parts[1] in cls.UNITS:
            number = cls.TENS[parts[0]] + cls.UNITS[parts[1]]
            return number if number <= 60 else None
        return None


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True)
class FilePair:
    basename: str
    audio_path: Path
    vtt_path: Path
    audio_hash: str
    vtt_hash: str

    @property
    def pair_hash(self) -> str:
        return f"{self.audio_hash}:{self.vtt_hash}"


@dataclass(frozen=True)
class MissingPair:
    basename: str
    audio_path: Path | None
    vtt_path: Path | None


@dataclass(frozen=True)
class TranscriptEvent:
    phase: str
    symbol: str
    start_time: float
    end_time: float
    count_value: int | None
    count_unit: str
    modifiers: list[str]
    technique_terms: list[str]
    confidence_score: float
    evidence: dict[str, Any]


@dataclass(frozen=True)
class AudioWindowFeature:
    window_start: float
    window_end: float
    rms_energy: float
    peak_energy: float
    zero_crossing_rate: float
    spectral_centroid: float
    is_silence: bool
    feature_json: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioAnalysis:
    duration_seconds: float
    sample_rate: int
    features: list[AudioWindowFeature]
    boundary_times: list[float]
    confidence_score: float
    evidence: dict[str, Any]


@dataclass(frozen=True)
class BreathEvent:
    event_index: int
    phase: str
    symbol: str
    start_time: float
    end_time: float
    count_value: int | None
    count_unit: str
    modifiers: list[str]
    technique_terms: list[str]
    confidence_score: float
    source: str
    evidence: dict[str, Any]

    @property
    def duration_seconds(self) -> float:
        return round(max(0.0, self.end_time - self.start_time), 3)


@dataclass(frozen=True)
class SessionSummary:
    basename: str
    primary_technique: str
    canonical_notation: str
    rounds: int
    started_at: float
    ended_at: float
    confidence_score: float
    summary: dict[str, Any]

    @property
    def duration_seconds(self) -> float:
        return round(max(0.0, self.ended_at - self.started_at), 3)


@dataclass(frozen=True)
class TranscriptAnalysis:
    events: list[TranscriptEvent]
    unknown_terms: list[dict[str, Any]]
    approved_terms: list[str]
    canonical_notation: str
    rounds: int
    confidence_score: float
    evidence: dict[str, Any]


@dataclass(frozen=True)
class APIAnalysisResult:
    ran: bool
    provider: str
    model: str
    settings_hash: str
    events: list[BreathEvent]
    confidence_score: float
    evidence: dict[str, Any]
```

- [ ] **Step 5: Run the domain test and verify it passes**

Run:

```bash
python3 -m unittest tests/test_domain.py
```

Expected: all tests pass.

- [ ] **Step 6: Record checkpoint without committing**

Because this project is not a git repository and commits were not requested, do not commit. Record this task as complete in the plan checkbox.

---

### Task 2: Pair scanning and progress tracking

**Files:**
- Create: `src/pairing.py`
- Create: `src/progress.py`
- Test: `tests/test_pairing_progress.py`

- [ ] **Step 1: Write failing tests for exact pairing and progress skip decisions**

Create `tests/test_pairing_progress.py`:

```python
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import PairStatus
from pairing import PairScanner
from progress import ProgressTracker


class PairingProgressTest(unittest.TestCase):
    def test_scanner_matches_exact_basename_pairs_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            clips = Path(tmp)
            (clips / "a.mp3").write_bytes(b"audio-a")
            (clips / "a.vtt").write_text("WEBVTT\n", encoding="utf-8")
            (clips / "b.mp3").write_bytes(b"audio-b")
            (clips / "c.vtt").write_text("WEBVTT\n", encoding="utf-8")

            result = PairScanner(clips).scan()

            self.assertEqual([pair.basename for pair in result.pairs], ["a"])
            self.assertEqual({item.basename for item in result.missing}, {"b", "c"})

    def test_progress_skips_only_when_pair_hash_is_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            tracker = ProgressTracker(path)
            tracker.set_status("clip", "audio:vtt", PairStatus.PARSED, patterns=3)
            tracker.save()

            loaded = ProgressTracker(path)
            self.assertTrue(loaded.should_skip("clip", "audio:vtt", force=False))
            self.assertFalse(loaded.should_skip("clip", "changed:vtt", force=False))
            self.assertFalse(loaded.should_skip("clip", "audio:vtt", force=True))
            self.assertEqual(json.loads(path.read_text())["clip"]["status"], "parsed")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and verify it fails because modules do not exist**

Run:

```bash
python3 -m unittest tests/test_pairing_progress.py
```

Expected: failure with `ModuleNotFoundError` for `pairing` or `progress`.

- [ ] **Step 3: Create exact pair scanner**

Create `src/pairing.py`:

```python
from dataclasses import dataclass
from pathlib import Path

from domain import FilePair, MissingPair, sha256_file


@dataclass(frozen=True)
class PairScanResult:
    pairs: list[FilePair]
    missing: list[MissingPair]


class PairScanner:
    def __init__(self, clips_dir: str | Path):
        self.clips_dir = Path(clips_dir)

    def scan(self) -> PairScanResult:
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        audio_by_base = {path.stem: path for path in self.clips_dir.glob("*.mp3")}
        vtt_by_base = {path.stem: path for path in self.clips_dir.glob("*.vtt")}
        basenames = sorted(set(audio_by_base) | set(vtt_by_base))
        pairs: list[FilePair] = []
        missing: list[MissingPair] = []

        for basename in basenames:
            audio_path = audio_by_base.get(basename)
            vtt_path = vtt_by_base.get(basename)
            if audio_path and vtt_path:
                pairs.append(
                    FilePair(
                        basename=basename,
                        audio_path=audio_path,
                        vtt_path=vtt_path,
                        audio_hash=sha256_file(audio_path),
                        vtt_hash=sha256_file(vtt_path),
                    )
                )
            else:
                missing.append(MissingPair(basename=basename, audio_path=audio_path, vtt_path=vtt_path))
        return PairScanResult(pairs=pairs, missing=missing)
```

- [ ] **Step 4: Create progress tracker**

Create `src/progress.py`:

```python
import json
from pathlib import Path
from typing import Any

from domain import PairStatus


class ProgressTracker:
    def __init__(self, progress_path: str | Path):
        self.progress_path = Path(progress_path)
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.progress_path.exists():
            return {}
        return json.loads(self.progress_path.read_text(encoding="utf-8"))

    def should_skip(self, basename: str, pair_hash: str, force: bool) -> bool:
        if force:
            return False
        entry = self.entries.get(basename, {})
        return entry.get("pair_hash") == pair_hash and entry.get("status") == PairStatus.PARSED

    def set_status(self, basename: str, pair_hash: str, status: str, **extra: Any) -> None:
        self.entries[basename] = {"pair_hash": pair_hash, "status": status, **extra}

    def save(self) -> None:
        self.progress_path.write_text(json.dumps(self.entries, indent=2, sort_keys=True), encoding="utf-8")

    def summary(self) -> dict[str, int]:
        counts = {
            PairStatus.PARSED: 0,
            PairStatus.PENDING_REVIEW: 0,
            PairStatus.FAILED: 0,
            PairStatus.MISSING_PAIR: 0,
            PairStatus.SKIPPED: 0,
        }
        for entry in self.entries.values():
            status = entry.get("status")
            if status in counts:
                counts[status] += 1
        counts["tracked_files"] = len(self.entries)
        return counts
```

- [ ] **Step 5: Run pair/progress tests and verify they pass**

Run:

```bash
python3 -m unittest tests/test_pairing_progress.py
```

Expected: all tests pass.

- [ ] **Step 6: Record checkpoint without committing**

Do not commit unless the user explicitly requests git commits.

---

### Task 3: SQLite schema and repository methods for file pairs, sessions, events, and features

**Files:**
- Modify: `src/db.py`
- Test: `tests/test_db_hybrid_storage.py`

- [ ] **Step 1: Write failing storage tests**

Create `tests/test_db_hybrid_storage.py`:

```python
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from db import BreathworkDatabase
from domain import AudioWindowFeature, BreathEvent, EventSource, FilePair, PairStatus, SessionSummary


class HybridStorageTest(unittest.TestCase):
    def test_file_pair_session_events_and_features_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = BreathworkDatabase(Path(tmp) / "breathwork.sqlite")
            db.init_schema()
            pair = FilePair("clip", Path("clip.mp3"), Path("clip.vtt"), "audiohash", "vtthash")

            file_pair_id = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration=12.0, vtt_start=0.0, vtt_end=12.0)
            session = SessionSummary(
                basename="clip",
                primary_technique="4-7-8 breathing",
                canonical_notation="I4-H7-E8",
                rounds=1,
                started_at=0.0,
                ended_at=12.0,
                confidence_score=0.91,
                summary={"approved_terms": ["4-7-8 breathing"]},
            )
            session_id = db.replace_session(file_pair_id, session)
            db.replace_breath_events(session_id, [
                BreathEvent(0, "inhale", "I", 0.0, 4.0, 4, "seconds", ["N"], ["4-7-8 breathing"], 0.9, EventSource.HYBRID, {"heuristics": ["cue_word_phase"]}),
                BreathEvent(1, "hold", "H", 4.0, 11.0, 7, "seconds", [], ["4-7-8 breathing"], 0.88, EventSource.HYBRID, {"heuristics": ["count_after_phase"]}),
            ])
            db.replace_audio_features(file_pair_id, [AudioWindowFeature(0.0, 0.1, 0.1, 0.2, 0.01, 120.0, False)])

            self.assertEqual(db.list_file_pairs()[0]["basename"], "clip")
            self.assertEqual(db.list_sessions()[0]["canonical_notation"], "I4-H7-E8")
            self.assertEqual(len(db.list_events(session_id)), 2)
            self.assertEqual(db.list_events(session_id)[0]["duration_seconds"], 4.0)
            self.assertEqual(len(db.list_audio_features(file_pair_id)), 1)
            db.close()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the storage test and verify it fails because methods do not exist**

Run:

```bash
python3 -m unittest tests/test_db_hybrid_storage.py
```

Expected: failure with `AttributeError` for `upsert_file_pair`.

- [ ] **Step 3: Extend `init_schema` with new tables**

Modify `src/db.py` inside `init_schema()` and add this SQL after the existing table definitions:

```sql
CREATE TABLE IF NOT EXISTS file_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    basename TEXT UNIQUE NOT NULL,
    audio_filename TEXT NOT NULL,
    vtt_filename TEXT NOT NULL,
    audio_hash TEXT NOT NULL,
    vtt_hash TEXT NOT NULL,
    pair_hash TEXT NOT NULL,
    audio_duration REAL NOT NULL DEFAULT 0.0,
    vtt_start REAL NOT NULL DEFAULT 0.0,
    vtt_end REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK(status IN ('parsed', 'pending_review', 'failed', 'missing_pair', 'skipped')),
    error_message TEXT NOT NULL DEFAULT '',
    processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER UNIQUE NOT NULL,
    basename TEXT NOT NULL,
    primary_technique TEXT NOT NULL DEFAULT '',
    canonical_notation TEXT NOT NULL DEFAULT '',
    rounds INTEGER NOT NULL DEFAULT 1,
    started_at REAL NOT NULL DEFAULT 0.0,
    ended_at REAL NOT NULL DEFAULT 0.0,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    confidence_score REAL NOT NULL DEFAULT 0.0,
    summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(file_pair_id) REFERENCES file_pairs(id)
);

CREATE TABLE IF NOT EXISTS breath_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    event_index INTEGER NOT NULL,
    phase TEXT NOT NULL,
    symbol TEXT NOT NULL DEFAULT '',
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    duration_seconds REAL NOT NULL,
    count_value INTEGER,
    count_unit TEXT NOT NULL DEFAULT 'unknown',
    modifiers_json TEXT NOT NULL DEFAULT '[]',
    technique_terms_json TEXT NOT NULL DEFAULT '[]',
    confidence_score REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(session_id) REFERENCES sessions(id),
    UNIQUE(session_id, event_index)
);

CREATE TABLE IF NOT EXISTS audio_features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER NOT NULL,
    window_start REAL NOT NULL,
    window_end REAL NOT NULL,
    rms_energy REAL NOT NULL,
    peak_energy REAL NOT NULL,
    zero_crossing_rate REAL NOT NULL,
    spectral_centroid REAL NOT NULL,
    is_silence INTEGER NOT NULL DEFAULT 0,
    feature_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(file_pair_id) REFERENCES file_pairs(id)
);

CREATE INDEX IF NOT EXISTS idx_file_pairs_hash ON file_pairs(pair_hash);
CREATE INDEX IF NOT EXISTS idx_file_pairs_status ON file_pairs(status);
CREATE INDEX IF NOT EXISTS idx_sessions_basename ON sessions(basename);
CREATE INDEX IF NOT EXISTS idx_breath_events_session ON breath_events(session_id, event_index);
CREATE INDEX IF NOT EXISTS idx_audio_features_pair ON audio_features(file_pair_id, window_start);
```

- [ ] **Step 4: Add repository methods to `src/db.py`**

Add imports near the top:

```python
from domain import AudioWindowFeature, BreathEvent, FilePair, SessionSummary
```

Add these methods to `BreathworkDatabase`:

```python
    def upsert_file_pair(
        self,
        pair: FilePair,
        status: str,
        audio_duration: float = 0.0,
        vtt_start: float = 0.0,
        vtt_end: float = 0.0,
        error: str = "",
    ) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO file_pairs(
                basename, audio_filename, vtt_filename, audio_hash, vtt_hash, pair_hash,
                audio_duration, vtt_start, vtt_end, status, error_message, processed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(basename) DO UPDATE SET
                audio_filename = excluded.audio_filename,
                vtt_filename = excluded.vtt_filename,
                audio_hash = excluded.audio_hash,
                vtt_hash = excluded.vtt_hash,
                pair_hash = excluded.pair_hash,
                audio_duration = excluded.audio_duration,
                vtt_start = excluded.vtt_start,
                vtt_end = excluded.vtt_end,
                status = excluded.status,
                error_message = excluded.error_message,
                processed_at = CURRENT_TIMESTAMP
            """,
            (
                pair.basename,
                str(pair.audio_path.name),
                str(pair.vtt_path.name),
                pair.audio_hash,
                pair.vtt_hash,
                pair.pair_hash,
                audio_duration,
                vtt_start,
                vtt_end,
                status,
                error,
            ),
        )
        self._conn.commit()
        row = self._conn.execute("SELECT id FROM file_pairs WHERE basename = ?", (pair.basename,)).fetchone()
        return int(row[0])

    def replace_session(self, file_pair_id: int, session: SessionSummary) -> int:
        self._conn.execute("DELETE FROM sessions WHERE file_pair_id = ?", (file_pair_id,))
        cursor = self._conn.execute(
            """
            INSERT INTO sessions(
                file_pair_id, basename, primary_technique, canonical_notation, rounds,
                started_at, ended_at, duration_seconds, confidence_score, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                file_pair_id,
                session.basename,
                session.primary_technique,
                session.canonical_notation,
                session.rounds,
                session.started_at,
                session.ended_at,
                session.duration_seconds,
                session.confidence_score,
                json.dumps(session.summary),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def replace_breath_events(self, session_id: int, events: list[BreathEvent]) -> None:
        self._conn.execute("DELETE FROM breath_events WHERE session_id = ?", (session_id,))
        for event in events:
            self._conn.execute(
                """
                INSERT INTO breath_events(
                    session_id, event_index, phase, symbol, start_time, end_time,
                    duration_seconds, count_value, count_unit, modifiers_json,
                    technique_terms_json, confidence_score, source, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    event.event_index,
                    event.phase,
                    event.symbol,
                    event.start_time,
                    event.end_time,
                    event.duration_seconds,
                    event.count_value,
                    event.count_unit,
                    json.dumps(event.modifiers),
                    json.dumps(event.technique_terms),
                    event.confidence_score,
                    event.source,
                    json.dumps(event.evidence),
                ),
            )
        self._conn.commit()

    def replace_audio_features(self, file_pair_id: int, features: list[AudioWindowFeature]) -> None:
        self._conn.execute("DELETE FROM audio_features WHERE file_pair_id = ?", (file_pair_id,))
        for feature in features:
            self._conn.execute(
                """
                INSERT INTO audio_features(
                    file_pair_id, window_start, window_end, rms_energy, peak_energy,
                    zero_crossing_rate, spectral_centroid, is_silence, feature_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_pair_id,
                    feature.window_start,
                    feature.window_end,
                    feature.rms_energy,
                    feature.peak_energy,
                    feature.zero_crossing_rate,
                    feature.spectral_centroid,
                    1 if feature.is_silence else 0,
                    json.dumps(feature.feature_json),
                ),
            )
        self._conn.commit()

    def list_file_pairs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM file_pairs ORDER BY basename").fetchall()
        return [dict(row) for row in rows]

    def list_sessions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM sessions ORDER BY created_at DESC, id DESC").fetchall()
        return [dict(row) for row in rows]

    def list_events(self, session_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM breath_events WHERE session_id = ? ORDER BY event_index",
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_audio_features(self, file_pair_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audio_features WHERE file_pair_id = ? ORDER BY window_start",
            (file_pair_id,),
        ).fetchall()
        return [dict(row) for row in rows]
```

- [ ] **Step 5: Run storage tests and existing tests**

Run:

```bash
python3 -m unittest tests/test_db_hybrid_storage.py
python3 -m unittest discover -s tests
```

Expected: all tests pass.

- [ ] **Step 6: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 4: Transcript semantic parser

**Files:**
- Create: `src/transcript_parser.py`
- Test: `tests/test_transcript_parser.py`

- [ ] **Step 1: Write failing transcript parser tests**

Create `tests/test_transcript_parser.py`:

```python
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from db import BreathworkDatabase
from grammar import BreathworkGrammar
from transcript_parser import TranscriptSemanticParser
from vtt import parse_vtt


class TranscriptSemanticParserTest(unittest.TestCase):
    def make_db(self):
        tmp = tempfile.TemporaryDirectory()
        db = BreathworkDatabase(Path(tmp.name) / "breathwork.sqlite")
        db.init_schema()
        db.init_default_techniques()
        return tmp, db

    def test_parses_phase_cues_written_counts_and_rounds(self):
        tmp, db = self.make_db()
        try:
            transcript = parse_vtt("""WEBVTT

00:00:01.000 --> 00:00:04.000
<00:00:01.000>inhale <00:00:01.500>for <00:00:02.000>four

00:00:04.000 --> 00:00:11.000
<00:00:04.000>hold <00:00:05.000>seven

00:00:11.000 --> 00:00:19.000
<00:00:11.000>exhale <00:00:12.000>eight <00:00:13.000>for <00:00:14.000>three <00:00:15.000>rounds
""")
            result = TranscriptSemanticParser(BreathworkGrammar(db)).analyze(transcript, "clip.vtt")

            self.assertEqual([event.phase for event in result.events], ["inhale", "hold", "exhale"])
            self.assertEqual([event.count_value for event in result.events], [4, 7, 8])
            self.assertEqual(result.rounds, 3)
            self.assertEqual(result.canonical_notation, "I4-H7-E8 x3")
        finally:
            db.close()
            tmp.cleanup()

    def test_unknown_technique_is_reported(self):
        tmp, db = self.make_db()
        try:
            transcript = parse_vtt("""WEBVTT

00:00:00.000 --> 00:00:05.000
Practice kapalabhati breathing. Inhale two and exhale two.
""")
            result = TranscriptSemanticParser(BreathworkGrammar(db)).analyze(transcript, "clip.vtt")
            self.assertEqual(result.unknown_terms[0]["term"], "kapalabhati breathing")
            self.assertIn("kapalabhati breathing", result.unknown_terms[0]["context"])
        finally:
            db.close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and verify it fails because `transcript_parser` does not exist**

Run:

```bash
python3 -m unittest tests/test_transcript_parser.py
```

Expected: `ModuleNotFoundError: No module named 'transcript_parser'`.

- [ ] **Step 3: Create `TranscriptSemanticParser`**

Create `src/transcript_parser.py` with this implementation:

```python
import re
from typing import Any

from db import normalize_term
from domain import EventPhase, NumberParser, TranscriptAnalysis, TranscriptEvent
from grammar import BreathworkGrammar
from parser import BreathworkParser
from vtt import TimedTranscript


PHASES = [
    (EventPhase.INHALE, "I", re.compile(r"\b(inhale|breathe\s+in)\b", re.IGNORECASE)),
    (EventPhase.EXHALE, "E", re.compile(r"\b(exhale|breathe\s+out)\b", re.IGNORECASE)),
    (EventPhase.BOTTOM_HOLD, "B", re.compile(r"\b(bottom\s+hold|hold\s+out)\b", re.IGNORECASE)),
    (EventPhase.HOLD, "H", re.compile(r"\b(hold|retain|retention)\b", re.IGNORECASE)),
    (EventPhase.REST, "R", re.compile(r"\b(rest|recover|relax)\b", re.IGNORECASE)),
]


class TranscriptSemanticParser:
    def __init__(self, grammar: BreathworkGrammar):
        self.grammar = grammar
        self.legacy_parser = BreathworkParser(grammar)

    def analyze(self, transcript: TimedTranscript, source_clip: str) -> TranscriptAnalysis:
        text = " ".join(transcript.text.split())
        unknown_terms = self.legacy_parser._unknown_terms(text, source_clip)
        approved_terms = [term for term in self.legacy_parser._candidate_terms(text) if self.grammar.resolve_term(term)]
        rounds = self._extract_rounds(text)
        events = self._events_from_words(transcript, approved_terms)
        if not events:
            events = self._events_from_exact_pattern(text, transcript, approved_terms)
        canonical = self._notation(events, rounds)
        confidence = 0.88 if all(event.count_value for event in events) else 0.65 if events else 0.2
        return TranscriptAnalysis(
            events=events,
            unknown_terms=unknown_terms,
            approved_terms=approved_terms,
            canonical_notation=canonical,
            rounds=rounds,
            confidence_score=confidence,
            evidence={"source": "vtt", "word_count": len(transcript.words)},
        )

    def _events_from_words(self, transcript: TimedTranscript, approved_terms: list[str]) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        words = transcript.words
        lower_words = [word.word.lower() for word in words]
        for index, word in enumerate(words):
            phrase_window = " ".join(lower_words[index:index + 3])
            phase_tuple = self._phase_for_text(phrase_window)
            if not phase_tuple:
                continue
            phase, symbol = phase_tuple
            count_value = self._count_near(lower_words, index)
            next_start = self._next_phase_start(words, lower_words, index + 1)
            end_time = next_start if next_start is not None else word.end + float(count_value or 3)
            events.append(
                TranscriptEvent(
                    phase=phase,
                    symbol=symbol,
                    start_time=word.start,
                    end_time=round(max(word.end, end_time), 3),
                    count_value=count_value,
                    count_unit="seconds" if count_value is not None else "unknown",
                    modifiers=self._modifiers(" ".join(lower_words[max(0, index - 6):index + 8])),
                    technique_terms=approved_terms,
                    confidence_score=0.86 if count_value is not None else 0.62,
                    evidence={"transcript_word": word.__dict__, "heuristics": ["cue_word_phase"]},
                )
            )
        return self._dedupe_adjacent(events)

    def _events_from_exact_pattern(self, text: str, transcript: TimedTranscript, approved_terms: list[str]) -> list[TranscriptEvent]:
        match = re.search(r"(?<!\d)(\d+)\s*[-:]\s*(\d+)\s*[-:]\s*(\d+)(?:\s*[-:]\s*(\d+))?(?!\d)", text)
        if not match:
            return []
        counts = [int(value) for value in match.groups() if value is not None]
        symbols = [(EventPhase.INHALE, "I"), (EventPhase.HOLD, "H"), (EventPhase.EXHALE, "E"), (EventPhase.BOTTOM_HOLD, "B")]
        start = transcript.segments[0]["start"] if transcript.segments else 0.0
        events: list[TranscriptEvent] = []
        cursor = start
        for phase_index, count in enumerate(counts):
            phase, symbol = symbols[phase_index]
            events.append(TranscriptEvent(phase, symbol, round(cursor, 3), round(cursor + count, 3), count, "seconds", [], approved_terms, 0.84, {"heuristics": ["exact_count_pattern"]}))
            cursor += count
        return events

    def _phase_for_text(self, text: str) -> tuple[str, str] | None:
        for phase, symbol, pattern in PHASES:
            if pattern.search(text):
                return phase, symbol
        return None

    def _count_near(self, lower_words: list[str], index: int) -> int | None:
        for width in (1, 2):
            for offset in range(1, 5):
                token = " ".join(lower_words[index + offset:index + offset + width])
                value = NumberParser.parse(token)
                if value is not None:
                    return value
        return None

    def _next_phase_start(self, words: list[Any], lower_words: list[str], start_index: int) -> float | None:
        for index in range(start_index, len(words)):
            if self._phase_for_text(" ".join(lower_words[index:index + 3])):
                return words[index].start
        return None

    def _modifiers(self, text: str) -> list[str]:
        modifiers: list[str] = []
        if re.search(r"\b(nose|nasal|nostril)\b", text):
            modifiers.append("N")
        if re.search(r"\bmouth\b", text):
            modifiers.append("M")
        if re.search(r"\b(forceful|sharp|active)\b", text):
            modifiers.append("F")
        if re.search(r"\b(rapid|fast)\b", text):
            modifiers.append("Rpd")
        return sorted(set(modifiers))

    def _extract_rounds(self, text: str) -> int:
        match = re.search(r"\b(?:for\s+)?([a-z\s-]+|\d+)\s+(rounds|cycles|times)\b", text, re.IGNORECASE)
        if not match:
            return 1
        return NumberParser.parse(match.group(1)) or 1

    def _notation(self, events: list[TranscriptEvent], rounds: int) -> str:
        if not events:
            return ""
        body = "-".join(f"{event.symbol}{event.count_value or 0}" for event in events if event.symbol in {"I", "H", "E", "B"})
        return f"{body} x{rounds}" if body and rounds > 1 else body

    def _dedupe_adjacent(self, events: list[TranscriptEvent]) -> list[TranscriptEvent]:
        deduped: list[TranscriptEvent] = []
        for event in events:
            if deduped and deduped[-1].phase == event.phase and event.start_time - deduped[-1].start_time < 1.0:
                continue
            deduped.append(event)
        return deduped
```

- [ ] **Step 4: Run transcript parser tests and existing tests**

Run:

```bash
python3 -m unittest tests/test_transcript_parser.py
python3 -m unittest discover -s tests
```

Expected: all tests pass.

- [ ] **Step 5: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 5: Local MP3 audio analyzer

**Files:**
- Create: `src/audio.py`
- Test: `tests/test_audio.py`

- [ ] **Step 1: Write failing audio analyzer test**

Create `tests/test_audio.py`:

```python
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audio import AudioAnalyzer, AudioToolError


class AudioAnalyzerTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_analyzes_generated_mp3_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_path = tmp_path / "tone.wav"
            mp3_path = tmp_path / "tone.mp3"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                frames = []
                for index in range(16000):
                    value = int(12000 * math.sin(2 * math.pi * 440 * index / 16000))
                    frames.append(struct.pack("<h", value))
                handle.writeframes(b"".join(frames))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), str(mp3_path)], check=True)

            analysis = AudioAnalyzer(sample_rate=16000, window_seconds=0.1).analyze(mp3_path)

            self.assertGreater(analysis.duration_seconds, 0.9)
            self.assertGreater(len(analysis.features), 5)
            self.assertGreater(analysis.features[0].rms_energy, 0.0)
            self.assertGreaterEqual(analysis.confidence_score, 0.5)

    def test_missing_ffmpeg_raises_clear_error_when_tools_absent(self):
        analyzer = AudioAnalyzer(ffmpeg_bin="missing-ffmpeg", ffprobe_bin="missing-ffprobe")
        with self.assertRaises(AudioToolError):
            analyzer.analyze(Path("missing.mp3"))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and verify it fails because `audio` does not exist**

Run:

```bash
python3 -m unittest tests/test_audio.py
```

Expected: failure with `ModuleNotFoundError: No module named 'audio'`.

- [ ] **Step 3: Create audio analyzer**

Create `src/audio.py`:

```python
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from domain import AudioAnalysis, AudioWindowFeature


class AudioToolError(RuntimeError):
    pass


class AudioAnalyzer:
    def __init__(self, sample_rate: int = 16000, window_seconds: float = 0.1, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe"):
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    def analyze(self, path: str | Path) -> AudioAnalysis:
        path = Path(path)
        self._require_tools()
        duration = self.duration(path)
        samples = self._decode(path)
        features = self._features(samples)
        boundaries = self._boundary_times(features)
        confidence = 0.75 if features else 0.1
        return AudioAnalysis(duration, self.sample_rate, features, boundaries, confidence, {"analyzer": "ffmpeg_numpy", "window_seconds": self.window_seconds})

    def duration(self, path: str | Path) -> float:
        path = Path(path)
        self._require_tools()
        proc = subprocess.run(
            [self.ffprobe_bin, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AudioToolError(proc.stderr.strip() or "ffprobe failed")
        payload = json.loads(proc.stdout)
        return round(float(payload["format"]["duration"]), 3)

    def _require_tools(self) -> None:
        if not shutil.which(self.ffmpeg_bin) or not shutil.which(self.ffprobe_bin):
            raise AudioToolError("ffmpeg and ffprobe are required for MP3 audio analysis")

    def _decode(self, path: Path) -> np.ndarray:
        proc = subprocess.run(
            [self.ffmpeg_bin, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(self.sample_rate), "-f", "f32le", "pipe:1"],
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise AudioToolError(proc.stderr.decode("utf-8", errors="ignore").strip() or "ffmpeg decode failed")
        return np.frombuffer(proc.stdout, dtype=np.float32)

    def _features(self, samples: np.ndarray) -> list[AudioWindowFeature]:
        if samples.size == 0:
            return []
        window_size = max(1, int(self.sample_rate * self.window_seconds))
        features: list[AudioWindowFeature] = []
        global_rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        silence_threshold = max(0.005, global_rms * 0.25)
        for start in range(0, len(samples), window_size):
            window = samples[start:start + window_size]
            if window.size == 0:
                continue
            rms = float(np.sqrt(np.mean(window * window)))
            peak = float(np.max(np.abs(window)))
            zcr = float(np.mean(np.abs(np.diff(np.signbit(window))))) if window.size > 1 else 0.0
            centroid = self._spectral_centroid(window)
            start_time = round(start / self.sample_rate, 3)
            end_time = round(min(len(samples), start + window_size) / self.sample_rate, 3)
            features.append(AudioWindowFeature(start_time, end_time, rms, peak, zcr, centroid, rms < silence_threshold, {"silence_threshold": silence_threshold}))
        return features

    def _spectral_centroid(self, window: np.ndarray) -> float:
        magnitudes = np.abs(np.fft.rfft(window))
        if not np.any(magnitudes):
            return 0.0
        freqs = np.fft.rfftfreq(window.size, d=1.0 / self.sample_rate)
        return round(float(np.sum(freqs * magnitudes) / np.sum(magnitudes)), 3)

    def _boundary_times(self, features: list[AudioWindowFeature]) -> list[float]:
        if len(features) < 3:
            return []
        energies = np.array([feature.rms_energy for feature in features])
        changes = np.abs(np.diff(energies))
        threshold = float(np.mean(changes) + np.std(changes))
        return [features[index + 1].window_start for index, change in enumerate(changes) if change >= threshold and threshold > 0]
```

- [ ] **Step 4: Run audio tests**

Run:

```bash
python3 -m unittest tests/test_audio.py
```

Expected: tests pass when `ffmpeg`, `ffprobe`, `numpy`, and `scipy` are installed. The generated MP3 test is skipped if `ffmpeg` or `ffprobe` is unavailable.

- [ ] **Step 5: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 6: Hybrid timeline merger

**Files:**
- Create: `src/hybrid.py`
- Test: `tests/test_hybrid.py`

- [ ] **Step 1: Write failing hybrid merger tests**

Create `tests/test_hybrid.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import AudioAnalysis, AudioWindowFeature, TranscriptAnalysis, TranscriptEvent
from hybrid import HybridTimelineMerger


class HybridTimelineMergerTest(unittest.TestCase):
    def test_merges_transcript_events_with_audio_boundaries(self):
        transcript = TranscriptAnalysis(
            events=[TranscriptEvent("inhale", "I", 1.0, 5.0, 4, "seconds", ["N"], [], 0.86, {"heuristics": ["cue_word_phase"]})],
            unknown_terms=[],
            approved_terms=[],
            canonical_notation="I4",
            rounds=1,
            confidence_score=0.86,
            evidence={},
        )
        audio = AudioAnalysis(
            duration_seconds=10.0,
            sample_rate=16000,
            features=[AudioWindowFeature(0.9, 1.0, 0.01, 0.02, 0.01, 100.0, True)],
            boundary_times=[0.95, 5.1],
            confidence_score=0.75,
            evidence={"analyzer": "test"},
        )

        session, events, needs_api = HybridTimelineMerger().merge("clip", transcript, audio, api_result=None)

        self.assertFalse(needs_api)
        self.assertEqual(session.basename, "clip")
        self.assertEqual(events[0].phase, "inhale")
        self.assertEqual(events[0].source, "hybrid")
        self.assertIn("audio_boundary_refined", events[0].evidence["heuristics"])

    def test_low_confidence_transcript_requests_api_help(self):
        transcript = TranscriptAnalysis([], [], [], "", 1, 0.2, {})
        audio = AudioAnalysis(10.0, 16000, [], [], 0.75, {})
        session, events, needs_api = HybridTimelineMerger().merge("clip", transcript, audio, api_result=None)
        self.assertTrue(needs_api)
        self.assertEqual(events, [])
        self.assertLess(session.confidence_score, 0.5)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and verify it fails because `hybrid` does not exist**

Run:

```bash
python3 -m unittest tests/test_hybrid.py
```

Expected: `ModuleNotFoundError: No module named 'hybrid'`.

- [ ] **Step 3: Create hybrid merger**

Create `src/hybrid.py`:

```python
from domain import APIAnalysisResult, AudioAnalysis, BreathEvent, EventSource, SessionSummary, TranscriptAnalysis


class HybridTimelineMerger:
    def merge(
        self,
        basename: str,
        transcript: TranscriptAnalysis,
        audio: AudioAnalysis,
        api_result: APIAnalysisResult | None,
    ) -> tuple[SessionSummary, list[BreathEvent], bool]:
        needs_api = self._needs_api(transcript, audio)
        if api_result and api_result.ran and api_result.events:
            events = self._merge_api_events(transcript, audio, api_result)
            source = EventSource.API_HYBRID
        else:
            events = self._merge_local_events(transcript, audio)
            source = EventSource.HYBRID

        if events:
            started_at = min(event.start_time for event in events)
            ended_at = max(event.end_time for event in events)
            confidence = round(sum(event.confidence_score for event in events) / len(events), 3)
        else:
            started_at = 0.0
            ended_at = audio.duration_seconds
            confidence = min(transcript.confidence_score, 0.4)

        session = SessionSummary(
            basename=basename,
            primary_technique=transcript.approved_terms[0] if transcript.approved_terms else "",
            canonical_notation=transcript.canonical_notation,
            rounds=transcript.rounds,
            started_at=started_at,
            ended_at=ended_at,
            confidence_score=confidence,
            summary={
                "approved_terms": transcript.approved_terms,
                "source": source,
                "needs_api_analysis": needs_api,
                "audio_duration": audio.duration_seconds,
            },
        )
        return session, events, needs_api

    def _merge_local_events(self, transcript: TranscriptAnalysis, audio: AudioAnalysis) -> list[BreathEvent]:
        events: list[BreathEvent] = []
        for index, event in enumerate(transcript.events):
            start = self._nearest_boundary(event.start_time, audio.boundary_times, tolerance=0.35) or event.start_time
            end = self._nearest_boundary(event.end_time, audio.boundary_times, tolerance=0.35) or event.end_time
            heuristics = list(event.evidence.get("heuristics", []))
            if start != event.start_time or end != event.end_time:
                heuristics.append("audio_boundary_refined")
            confidence = min(0.99, event.confidence_score + (0.06 if "audio_boundary_refined" in heuristics else 0.0))
            evidence = dict(event.evidence)
            evidence["heuristics"] = heuristics
            evidence["audio"] = {"boundary_times": audio.boundary_times[:20], "confidence_score": audio.confidence_score}
            events.append(BreathEvent(index, event.phase, event.symbol, round(start, 3), round(max(start, end), 3), event.count_value, event.count_unit, event.modifiers, event.technique_terms, round(confidence, 3), EventSource.HYBRID, evidence))
        return events

    def _merge_api_events(self, transcript: TranscriptAnalysis, audio: AudioAnalysis, api_result: APIAnalysisResult) -> list[BreathEvent]:
        merged: list[BreathEvent] = []
        for index, event in enumerate(api_result.events):
            evidence = dict(event.evidence)
            evidence["api_audio_analysis"] = {
                "provider": api_result.provider,
                "model": api_result.model,
                "settings_hash": api_result.settings_hash,
                "raw_confidence": api_result.confidence_score,
            }
            evidence["local_audio"] = {"duration_seconds": audio.duration_seconds}
            merged.append(BreathEvent(index, event.phase, event.symbol, event.start_time, event.end_time, event.count_value, event.count_unit, event.modifiers, event.technique_terms, min(0.99, event.confidence_score), EventSource.API_HYBRID, evidence))
        return merged

    def _needs_api(self, transcript: TranscriptAnalysis, audio: AudioAnalysis) -> bool:
        if transcript.confidence_score < 0.55:
            return True
        if not transcript.events:
            return True
        low_event_count = sum(1 for event in transcript.events if event.confidence_score < 0.6)
        return low_event_count >= max(1, len(transcript.events) // 2)

    def _nearest_boundary(self, value: float, boundaries: list[float], tolerance: float) -> float | None:
        candidates = [boundary for boundary in boundaries if abs(boundary - value) <= tolerance]
        if not candidates:
            return None
        return min(candidates, key=lambda boundary: abs(boundary - value))
```

- [ ] **Step 4: Run hybrid tests**

Run:

```bash
python3 -m unittest tests/test_hybrid.py
python3 -m unittest discover -s tests
```

Expected: all tests pass.

- [ ] **Step 5: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 7: Optional API audio-analysis adapter

**Files:**
- Create: `src/api_audio.py`
- Test: `tests/test_api_audio.py`

- [ ] **Step 1: Write failing API adapter tests**

Create `tests/test_api_audio.py`:

```python
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from api_audio import APIAudioAnalysisAdapter, APIAudioConfig
from domain import AudioAnalysis, TranscriptAnalysis


class APIAudioAnalysisAdapterTest(unittest.TestCase):
    def test_disabled_without_flag(self):
        config = APIAudioConfig(enabled=False, provider="", model="", api_url="", api_key="")
        adapter = APIAudioAnalysisAdapter(config)
        result = adapter.analyze_if_needed(Path("x.mp3"), TranscriptAnalysis([], [], [], "", 1, 0.2, {}), AudioAnalysis(1.0, 16000, [], [], 0.5, {}), needs_api=True)
        self.assertFalse(result.ran)

    def test_enabled_without_url_records_failure_evidence(self):
        config = APIAudioConfig(enabled=True, provider="generic", model="audio-model", api_url="", api_key="secret")
        adapter = APIAudioAnalysisAdapter(config)
        result = adapter.analyze_if_needed(Path("x.mp3"), TranscriptAnalysis([], [], [], "", 1, 0.2, {}), AudioAnalysis(1.0, 16000, [], [], 0.5, {}), needs_api=True)
        self.assertFalse(result.ran)
        self.assertEqual(result.evidence["failure"], "api_url_not_configured")

    def test_settings_hash_is_stable(self):
        config = APIAudioConfig(enabled=True, provider="generic", model="m", api_url="https://example.invalid", api_key="secret")
        self.assertEqual(config.settings_hash(), config.settings_hash())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and verify it fails because `api_audio` does not exist**

Run:

```bash
python3 -m unittest tests/test_api_audio.py
```

Expected: `ModuleNotFoundError: No module named 'api_audio'`.

- [ ] **Step 3: Create API adapter with explicit disabled behavior**

Create `src/api_audio.py`:

```python
import base64
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from domain import APIAnalysisResult, AudioAnalysis, BreathEvent, EventSource, TranscriptAnalysis


@dataclass(frozen=True)
class APIAudioConfig:
    enabled: bool
    provider: str
    model: str
    api_url: str
    api_key: str
    failure_mode: str = "local-low-confidence"

    @classmethod
    def from_env(cls, enabled: bool) -> "APIAudioConfig":
        return cls(
            enabled=enabled,
            provider=os.environ.get("BREATHWORK_AUDIO_API_PROVIDER", "generic-json"),
            model=os.environ.get("BREATHWORK_AUDIO_API_MODEL", ""),
            api_url=os.environ.get("BREATHWORK_AUDIO_API_URL", ""),
            api_key=os.environ.get("BREATHWORK_AUDIO_API_KEY", ""),
            failure_mode=os.environ.get("BREATHWORK_AUDIO_API_FAILURE_MODE", "local-low-confidence"),
        )

    def settings_hash(self) -> str:
        payload = {"provider": self.provider, "model": self.model, "api_url": self.api_url, "failure_mode": self.failure_mode}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class APIAudioAnalysisAdapter:
    def __init__(self, config: APIAudioConfig):
        self.config = config

    def analyze_if_needed(self, audio_path: Path, transcript: TranscriptAnalysis, audio: AudioAnalysis, needs_api: bool) -> APIAnalysisResult:
        if not self.config.enabled or not needs_api:
            return self._not_run({"reason": "disabled_or_not_needed"})
        if not self.config.api_url:
            return self._not_run({"failure": "api_url_not_configured", "failure_mode": self.config.failure_mode})
        if not self.config.api_key:
            return self._not_run({"failure": "api_key_not_configured", "failure_mode": self.config.failure_mode})
        try:
            payload = self._request_payload(audio_path, transcript, audio)
            response = self._post_json(payload)
            events = self._events_from_response(response)
            confidence = float(response.get("confidence_score", 0.0))
            return APIAnalysisResult(True, self.config.provider, self.config.model, self.config.settings_hash(), events, confidence, {"response_keys": sorted(response.keys())})
        except Exception as exc:
            return self._not_run({"failure": "api_call_failed", "message": str(exc), "failure_mode": self.config.failure_mode})

    def _request_payload(self, audio_path: Path, transcript: TranscriptAnalysis, audio: AudioAnalysis) -> dict[str, Any]:
        audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
        return {
            "model": self.config.model,
            "task": "breathwork_audio_timeline",
            "audio_base64": audio_b64,
            "local_analysis": {
                "duration_seconds": audio.duration_seconds,
                "confidence_score": audio.confidence_score,
                "transcript_confidence_score": transcript.confidence_score,
                "canonical_notation": transcript.canonical_notation,
            },
            "output_schema": {
                "events": ["phase", "symbol", "start_time", "end_time", "count_value", "count_unit", "confidence_score", "evidence"]
            },
        }

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.config.api_url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.config.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))

    def _events_from_response(self, response: dict[str, Any]) -> list[BreathEvent]:
        events: list[BreathEvent] = []
        for index, item in enumerate(response.get("events", [])):
            events.append(
                BreathEvent(
                    event_index=index,
                    phase=str(item.get("phase", "unknown")),
                    symbol=str(item.get("symbol", "")),
                    start_time=float(item.get("start_time", 0.0)),
                    end_time=float(item.get("end_time", 0.0)),
                    count_value=item.get("count_value"),
                    count_unit=str(item.get("count_unit", "unknown")),
                    modifiers=list(item.get("modifiers", [])),
                    technique_terms=list(item.get("technique_terms", [])),
                    confidence_score=float(item.get("confidence_score", 0.0)),
                    source=EventSource.API_HYBRID,
                    evidence=dict(item.get("evidence", {})),
                )
            )
        return events

    def _not_run(self, evidence: dict[str, Any]) -> APIAnalysisResult:
        return APIAnalysisResult(False, self.config.provider, self.config.model, self.config.settings_hash(), [], 0.0, evidence)
```

- [ ] **Step 4: Run API tests**

Run:

```bash
python3 -m unittest tests/test_api_audio.py
python3 -m unittest discover -s tests
```

Expected: all tests pass, with no network calls.

- [ ] **Step 5: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 8: Ingestion orchestration use case

**Files:**
- Create: `src/ingest.py`
- Test: `tests/test_ingest_pipeline.py`

- [ ] **Step 1: Write failing end-to-end ingestion tests with mocked audio**

Create `tests/test_ingest_pipeline.py`:

```python
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from db import BreathworkDatabase
from domain import AudioAnalysis
from ingest import HybridBreathworkIngestor


class FakeAudioAnalyzer:
    def analyze(self, path):
        return AudioAnalysis(duration_seconds=20.0, sample_rate=16000, features=[], boundary_times=[1.0, 4.0, 11.0, 19.0], confidence_score=0.75, evidence={"fake": True})


class IngestPipelineTest(unittest.TestCase):
    def test_ingests_pair_skips_duplicate_and_writes_session_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            data = root / "data"
            clips.mkdir()
            (clips / "clip.mp3").write_bytes(b"fake mp3 bytes")
            (clips / "clip.vtt").write_text("""WEBVTT

00:00:01.000 --> 00:00:04.000
<00:00:01.000>inhale <00:00:02.000>four

00:00:04.000 --> 00:00:11.000
<00:00:04.000>hold <00:00:05.000>seven

00:00:11.000 --> 00:00:19.000
<00:00:11.000>exhale <00:00:12.000>eight
""", encoding="utf-8")
            db = BreathworkDatabase(data / "breathwork.sqlite")
            db.init_schema()
            db.init_default_techniques()

            ingestor = HybridBreathworkIngestor(db, clips, data / "progress.json", audio_analyzer=FakeAudioAnalyzer())
            first = ingestor.ingest()
            second = ingestor.ingest()

            self.assertEqual(first["processed"], 1)
            self.assertEqual(first["patterns_found"], 3)
            self.assertEqual(second["skipped"], 1)
            self.assertEqual(len(db.list_sessions()), 1)
            self.assertEqual(len(db.list_events(db.list_sessions()[0]["id"])), 3)
            db.close()

    def test_unknown_term_pauses_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            data = root / "data"
            clips.mkdir()
            (clips / "clip.mp3").write_bytes(b"fake mp3 bytes")
            (clips / "clip.vtt").write_text("WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nPractice kapalabhati breathing. Inhale two.\n", encoding="utf-8")
            db = BreathworkDatabase(data / "breathwork.sqlite")
            db.init_schema()
            db.init_default_techniques()

            result = HybridBreathworkIngestor(db, clips, data / "progress.json", audio_analyzer=FakeAudioAnalyzer()).ingest()

            self.assertTrue(result["paused"])
            self.assertEqual(result["processed"], 0)
            self.assertEqual(result["review_required"][0]["term"], "kapalabhati breathing")
            db.close()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the ingestion tests and verify failure because `ingest` does not exist**

Run:

```bash
python3 -m unittest tests/test_ingest_pipeline.py
```

Expected: `ModuleNotFoundError: No module named 'ingest'`.

- [ ] **Step 3: Create ingestion orchestrator**

Create `src/ingest.py`:

```python
from pathlib import Path
from typing import Any

from api_audio import APIAudioAnalysisAdapter, APIAudioConfig
from audio import AudioAnalyzer
from db import BreathworkDatabase
from domain import PairStatus
from grammar import BreathworkGrammar
from hybrid import HybridTimelineMerger
from pairing import PairScanner
from progress import ProgressTracker
from transcript_parser import TranscriptSemanticParser
from vtt import load_transcript


class HybridBreathworkIngestor:
    def __init__(
        self,
        db: BreathworkDatabase,
        clips_dir: str | Path,
        progress_path: str | Path,
        audio_analyzer: Any | None = None,
    ):
        self.db = db
        self.clips_dir = Path(clips_dir)
        self.progress = ProgressTracker(progress_path)
        self.audio_analyzer = audio_analyzer or AudioAnalyzer()

    def ingest(self, force: bool = False, api_audio_analysis: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"processed": 0, "skipped": 0, "failed": 0, "patterns_found": 0, "paused": False, "review_required": [], "missing_pairs": []}
        scan = PairScanner(self.clips_dir).scan()

        for missing in scan.missing:
            result["missing_pairs"].append({"basename": missing.basename, "audio": str(missing.audio_path) if missing.audio_path else None, "vtt": str(missing.vtt_path) if missing.vtt_path else None})

        grammar = BreathworkGrammar(self.db)
        transcript_parser = TranscriptSemanticParser(grammar)
        merger = HybridTimelineMerger()
        api_adapter = APIAudioAnalysisAdapter(APIAudioConfig.from_env(api_audio_analysis))

        for pair in scan.pairs:
            if self.progress.should_skip(pair.basename, pair.pair_hash, force):
                result["skipped"] += 1
                continue
            try:
                transcript = load_transcript(pair.vtt_path)
                transcript_analysis = transcript_parser.analyze(transcript, pair.vtt_path.name)
                if transcript_analysis.unknown_terms:
                    for unknown in transcript_analysis.unknown_terms:
                        self.db.upsert_pending_term(unknown["term"], pair.vtt_path.name, unknown["context"])
                    self.progress.set_status(pair.basename, pair.pair_hash, PairStatus.PENDING_REVIEW, unknown_terms=transcript_analysis.unknown_terms)
                    self.db.upsert_file_pair(pair, PairStatus.PENDING_REVIEW)
                    self.progress.save()
                    result["paused"] = True
                    result["review_required"] = transcript_analysis.unknown_terms
                    return result

                audio_analysis = self.audio_analyzer.analyze(pair.audio_path)
                session, events, needs_api = merger.merge(pair.basename, transcript_analysis, audio_analysis, api_result=None)
                if api_audio_analysis and needs_api:
                    api_result = api_adapter.analyze_if_needed(pair.audio_path, transcript_analysis, audio_analysis, needs_api=True)
                    session, events, needs_api = merger.merge(pair.basename, transcript_analysis, audio_analysis, api_result=api_result)

                file_pair_id = self.db.upsert_file_pair(
                    pair,
                    PairStatus.PARSED,
                    audio_duration=audio_analysis.duration_seconds,
                    vtt_start=transcript.segments[0]["start"] if transcript.segments else 0.0,
                    vtt_end=transcript.segments[-1]["end"] if transcript.segments else 0.0,
                )
                session_id = self.db.replace_session(file_pair_id, session)
                self.db.replace_breath_events(session_id, events)
                self.db.replace_audio_features(file_pair_id, audio_analysis.features)
                self.progress.set_status(pair.basename, pair.pair_hash, PairStatus.PARSED, patterns=len(events))
                result["processed"] += 1
                result["patterns_found"] += len(events)
            except Exception as exc:
                self.progress.set_status(pair.basename, pair.pair_hash, PairStatus.FAILED, error=str(exc))
                self.db.upsert_file_pair(pair, PairStatus.FAILED, error=str(exc))
                result["failed"] += 1

        self.progress.save()
        return result

    def status(self) -> dict[str, int]:
        return self.progress.summary()
```

- [ ] **Step 4: Run ingestion tests and full test suite**

Run:

```bash
python3 -m unittest tests/test_ingest_pipeline.py
python3 -m unittest discover -s tests
```

Expected: all tests pass.

- [ ] **Step 5: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 9: CLI commands and project documentation

**Files:**
- Modify: `src/main.py`
- Modify: `README.md`
- Test: `tests/test_cli_smoke.py`

- [ ] **Step 1: Write CLI smoke tests**

Create `tests/test_cli_smoke.py`:

```python
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CLISmokeTest(unittest.TestCase):
    def test_pairs_sessions_and_events_commands_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            data = root / "data"
            clips.mkdir()
            commands = [
                [sys.executable, str(ROOT / "src" / "main.py"), "--clips", str(clips), "--db", str(data / "breathwork.sqlite"), "--progress", str(data / "progress.json"), "init"],
                [sys.executable, str(ROOT / "src" / "main.py"), "--clips", str(clips), "--db", str(data / "breathwork.sqlite"), "--progress", str(data / "progress.json"), "pairs"],
                [sys.executable, str(ROOT / "src" / "main.py"), "--clips", str(clips), "--db", str(data / "breathwork.sqlite"), "--progress", str(data / "progress.json"), "sessions"],
            ]
            for command in commands:
                proc = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run CLI smoke test and verify failure before CLI changes**

Run:

```bash
python3 -m unittest tests/test_cli_smoke.py
```

Expected: failure because `pairs` and `sessions` commands are unknown.

- [ ] **Step 3: Modify `src/main.py` parser options**

In `src/main.py`, import the new ingestor and pair scanner:

```python
from ingest import HybridBreathworkIngestor
from pairing import PairScanner
```

Add ingestion flags after the existing `ingest = sub.add_parser("ingest")` block:

```python
    ingest.add_argument("--api-audio-analysis", action="store_true")
```

Add new subcommands after `sub.add_parser("review")`:

```python
    sub.add_parser("pairs")
    sub.add_parser("sessions")
    events = sub.add_parser("events")
    events.add_argument("--session", type=int, required=True)
```

- [ ] **Step 4: Replace `ingest`, `status`, and add inspection command handling**

In `main()`, replace the old `ingest` and `status` branches with:

```python
        elif args.command == "ingest":
            result = HybridBreathworkIngestor(db, args.clips, args.progress).ingest(
                force=args.force,
                api_audio_analysis=args.api_audio_analysis,
            )
            print(json.dumps(result, indent=2))
            if result["paused"]:
                print("\nIngestion paused. Approve or reject pending terms, then run ingest again.")
                print("Use: python3 src/main.py review")
        elif args.command == "status":
            ingestor = HybridBreathworkIngestor(db, args.clips, args.progress)
            print(json.dumps({"progress": ingestor.status(), "database": db.counts()}, indent=2))
```

Add these branches before `approve-term`:

```python
        elif args.command == "pairs":
            scan = PairScanner(args.clips).scan()
            payload = {
                "pairs": [{"basename": pair.basename, "audio": str(pair.audio_path), "vtt": str(pair.vtt_path), "pair_hash": pair.pair_hash} for pair in scan.pairs],
                "missing": [{"basename": item.basename, "audio": str(item.audio_path) if item.audio_path else None, "vtt": str(item.vtt_path) if item.vtt_path else None} for item in scan.missing],
                "database": db.list_file_pairs(),
            }
            print(json.dumps(payload, indent=2))
        elif args.command == "sessions":
            print(json.dumps(db.list_sessions(), indent=2))
        elif args.command == "events":
            print(json.dumps(db.list_events(args.session), indent=2))
```

- [ ] **Step 5: Update README execution instructions**

Modify `README.md` so the workflow section includes:

```markdown
## MP3 + VTT Pair Workflow

1. Install system dependency: `ffmpeg` with `ffprobe` available on PATH.
2. Create and activate a virtual environment.
3. Install Python dependencies with `pip install -r requirements.txt`.
4. Put exact basename pairs into `clips/`, for example `session-001.mp3` and `session-001.vtt`.
5. Run `python3 src/main.py init`.
6. Run `python3 src/main.py pairs` to confirm all files are paired.
7. Run `python3 src/main.py ingest` for local-first ingestion.
8. If ingestion pauses, run `python3 src/main.py terms` or `python3 src/main.py review`, approve or reject the pending term, then run ingest again.
9. Inspect results with `python3 src/main.py sessions` and `python3 src/main.py events --session SESSION_ID`.

Optional API fallback is explicit and off by default:

```bash
export BREATHWORK_AUDIO_API_PROVIDER="generic-json"
export BREATHWORK_AUDIO_API_URL="https://your-provider.example/analyze"
export BREATHWORK_AUDIO_API_KEY="your-key"
export BREATHWORK_AUDIO_API_MODEL="your-model"
python3 src/main.py ingest --api-audio-analysis
```
```

- [ ] **Step 6: Run CLI and full tests**

Run:

```bash
python3 -m unittest tests/test_cli_smoke.py
python3 -m unittest discover -s tests
```

Expected: all tests pass.

- [ ] **Step 7: Record checkpoint without committing**

Do not commit unless requested.

---

### Task 10: Final verification and OpenCode execution instructions

**Files:**
- Modify: `README.md` if final commands differ from the implemented CLI

- [ ] **Step 1: Install dependencies in a virtual environment**

Run from `/Users/djesys/code/breathwork`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected: `numpy` and `scipy` install successfully.

- [ ] **Step 2: Verify `ffmpeg` and `ffprobe` are available**

Run:

```bash
ffmpeg -version
ffprobe -version
```

Expected: both commands print version information. If either command is missing, install ffmpeg before testing MP3 ingestion.

- [ ] **Step 3: Run full unit tests**

Run:

```bash
python3 -m unittest discover -s tests
```

Expected: all tests pass.

- [ ] **Step 4: Initialize the database and inspect empty pair state**

Run:

```bash
python3 src/main.py init
python3 src/main.py pairs
python3 src/main.py status
```

Expected:

- `init` prints initialized database and clips directory.
- `pairs` prints JSON with `pairs` and `missing` arrays.
- `status` prints progress and database counts.

- [ ] **Step 5: Execute local ingestion after user places files**

After the user places exact basename pairs in `clips/`, run:

```bash
python3 src/main.py pairs
python3 src/main.py ingest
python3 src/main.py status
python3 src/main.py sessions
```

Expected:

- `pairs` shows matched `.mp3` + `.vtt` pairs.
- `ingest` reports processed, skipped, failed, paused, and review-required counts.
- `sessions` shows one session row per parsed pair.

- [ ] **Step 6: Resolve strict unknown-term pauses**

If `ingest` returns `"paused": true`, run:

```bash
python3 src/main.py terms
python3 src/main.py review
```

Or approve directly:

```bash
python3 src/main.py approve-term "kapalabhati breathing" KPB "Kapalabhati breathing" --description "Forceful cleansing breath technique"
python3 src/main.py ingest
```

Expected: ingestion resumes after the term is approved or rejected.

- [ ] **Step 7: Inspect event timelines**

Find a session id from `sessions`, then run:

```bash
python3 src/main.py events --session 1
```

Expected: JSON array of timed breath events with phase, symbol, start/end time, duration, confidence, source, and evidence.

- [ ] **Step 8: Execute optional API fallback only when explicitly requested**

Run only after setting provider configuration:

```bash
export BREATHWORK_AUDIO_API_PROVIDER="generic-json"
export BREATHWORK_AUDIO_API_URL="https://your-provider.example/analyze"
export BREATHWORK_AUDIO_API_KEY="your-key"
export BREATHWORK_AUDIO_API_MODEL="your-model"
python3 src/main.py ingest --api-audio-analysis
```

Expected: API is attempted only for low-confidence or conflicting local analysis. If API settings are incomplete, local-low-confidence fallback records evidence and does not block ingestion.

- [ ] **Step 9: Confirm duplicate safety**

Run local ingestion twice without changing files:

```bash
python3 src/main.py ingest
python3 src/main.py ingest
python3 src/main.py status
```

Expected: second ingestion reports skipped pairs and does not duplicate sessions or events.

---

## Self-Review Results

- Spec coverage: covered exact MP3/VTT pairing, progress tracking, duplicate safety, strict unknown-term pause, local audio features, hybrid events, optional API fallback, session/event storage, inspection CLI, tests, and OpenCode execution commands.
- Type consistency: shared types are defined in `src/domain.py` and referenced consistently by parser, audio, hybrid, API, ingest, and DB tasks.
- Git constraint: plan records checkpoints without committing because this project is not a git repository and commits were not explicitly requested.
