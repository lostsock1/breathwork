# Rhythm Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add rhythm analysis as a first-class pipeline step that computes intended vs actual timing metrics for every session with MP3 audio.

**Architecture:** Post-merger analysis pass. After hybrid merger writes breath events and audio features, rhythm analysis reads them, computes per-phase and session-level metrics, and writes one row to a new `rhythm_analyses` table.

**Tech Stack:** Python 3.11+, SQLite, numpy (already a dependency), existing domain.py dataclasses.

---

## Current State

- Project root: `/Users/djesys/code/breathwork`
- 23 tests passing
- All ingestion tasks (1-10) complete
- Existing modules: domain.py, db.py, ingest.py, audio.py, hybrid.py, main.py
- NOT a git repository. Do not commit.

## File Structure

- Create: `src/rhythm.py` — rhythm analysis logic
- Create: `tests/test_rhythm.py` — rhythm tests
- Modify: `src/domain.py` — add RhythmAnalysis dataclass
- Modify: `src/db.py` — add `rhythm_analyses` table + upsert/list methods
- Modify: `src/ingest.py` — call rhythm analysis after merger
- Modify: `src/main.py` — add `rhythm` CLI command

---

### Task R1: Domain model for rhythm

**Files:**
- Modify: `src/domain.py`
- Modify: `tests/test_domain.py`

- [ ] **Step 1: Add rhythm domain tests**

Add to `tests/test_domain.py`:

```python
from domain import PhaseRhythm, SessionRhythmMetrics, RhythmAnalysis


class RhythmDomainTest(unittest.TestCase):
    def test_phase_rhythm_deviation(self):
        phase = PhaseRhythm(
            phase="inhale", intended_duration=4.0, actual_duration=4.3,
        )
        self.assertEqual(phase.deviation_seconds, 0.3)
        self.assertAlmostEqual(phase.deviation_pct, 7.5)

    def test_session_rhythm_metrics_defaults(self):
        metrics = SessionRhythmMetrics(
            overall_bpm=5.0, round_count=3, round_durations=[19.0, 19.2, 18.8],
            round_consistency=1.05, acceleration="steady", phase_ratio="4:7:8",
            intended_total_duration=57.0, actual_total_duration=57.3,
        )
        self.assertEqual(metrics.acceleration, "steady")
        self.assertAlmostEqual(metrics.round_consistency, 1.05)
```

- [ ] **Step 2: Run test, confirm failure**

- [ ] **Step 3: Add to `src/domain.py`**

```python
@dataclass(frozen=True)
class PhaseRhythm:
    phase: str
    intended_duration: float
    actual_duration: float

    @property
    def deviation_seconds(self) -> float:
        return round(self.actual_duration - self.intended_duration, 3)

    @property
    def deviation_pct(self) -> float:
        if self.intended_duration == 0:
            return 0.0
        return round(abs(self.deviation_seconds) / self.intended_duration * 100, 2)


@dataclass(frozen=True)
class SessionRhythmMetrics:
    overall_bpm: float
    round_count: int
    round_durations: list[float]
    round_consistency: float
    acceleration: str  # accelerating, decelerating, steady, variable
    phase_ratio: str
    intended_total_duration: float
    actual_total_duration: float


@dataclass(frozen=True)
class RhythmAnalysis:
    session_id: int
    phase_rhythms: list[PhaseRhythm]
    session_metrics: SessionRhythmMetrics
    confidence_score: float
    evidence: dict[str, Any]
```

- [ ] **Step 4: Run all tests**

Run: `python3 -m unittest discover -s tests`
Expected: all pass.

---

### Task R2: Database table and repository methods

**Files:**
- Modify: `src/db.py`
- Create: `tests/test_rhythm_storage.py`

- [ ] **Step 1: Write storage test**

Create `tests/test_rhythm_storage.py`:

```python
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from db import BreathworkDatabase
from domain import (
    BreathEvent, EventSource, FilePair, PairStatus,
    PhaseRhythm, RhythmAnalysis, SessionRhythmMetrics, SessionSummary,
)


class RhythmStorageTest(unittest.TestCase):
    def test_rhythm_analysis_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = BreathworkDatabase(Path(tmp) / "test.sqlite")
            db.init_schema()
            pair = FilePair("clip", Path("clip.mp3"), Path("clip.vtt"), "ah", "vh")
            fpid = db.upsert_file_pair(pair, PairStatus.PARSED, audio_duration=19.0)
            sid = db.replace_session(fpid, SessionSummary(
                "clip", "", "I4-H7-E8", 1, 0.0, 19.0, 0.9, {},
            ))
            analysis = RhythmAnalysis(
                session_id=sid,
                phase_rhythms=[
                    PhaseRhythm("inhale", 4.0, 4.3),
                    PhaseRhythm("hold", 7.0, 6.8),
                    PhaseRhythm("exhale", 8.0, 8.2),
                ],
                session_metrics=SessionRhythmMetrics(
                    overall_bpm=3.16, round_count=1, round_durations=[19.0],
                    round_consistency=0.0, acceleration="steady", phase_ratio="4:7:8",
                    intended_total_duration=19.0, actual_total_duration=19.3,
                ),
                confidence_score=0.85,
                evidence={"source": "audio"},
            )
            db.upsert_rhythm_analysis(analysis)
            loaded = db.get_rhythm_analysis(sid)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded["phase_rhythms"]["phases"]), 3)
            self.assertAlmostEqual(loaded["session_metrics"]["overall_bpm"], 3.16)
            db.close()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test, confirm failure**

- [ ] **Step 3: Add table to `db.py` `init_schema()`**

```sql
CREATE TABLE IF NOT EXISTS rhythm_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER UNIQUE NOT NULL,
    phase_rhythms_json TEXT NOT NULL DEFAULT '{}',
    session_metrics_json TEXT NOT NULL DEFAULT '{}',
    confidence_score REAL NOT NULL DEFAULT 0.0,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS idx_rhythm_session ON rhythm_analyses(session_id);
```

- [ ] **Step 4: Add methods to `BreathworkDatabase`**

```python
    def upsert_rhythm_analysis(self, analysis: RhythmAnalysis) -> int:
        import dataclasses
        phases_data = {
            "phases": [
                {"phase": pr.phase, "intended_duration": pr.intended_duration,
                 "actual_duration": pr.actual_duration,
                 "deviation_seconds": pr.deviation_seconds,
                 "deviation_pct": pr.deviation_pct}
                for pr in analysis.phase_rhythms
            ]
        }
        metrics_data = dataclasses.asdict(analysis.session_metrics)
        cursor = self._conn.execute(
            """
            INSERT INTO rhythm_analyses(session_id, phase_rhythms_json, session_metrics_json, confidence_score, evidence_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                phase_rhythms_json = excluded.phase_rhythms_json,
                session_metrics_json = excluded.session_metrics_json,
                confidence_score = excluded.confidence_score,
                evidence_json = excluded.evidence_json,
                computed_at = CURRENT_TIMESTAMP
            """,
            (analysis.session_id, json.dumps(phases_data), json.dumps(metrics_data),
             analysis.confidence_score, json.dumps(analysis.evidence)),
        )
        self._conn.commit()
        return cursor.lastrowid

    def get_rhythm_analysis(self, session_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM rhythm_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["phase_rhythms"] = json.loads(result["phase_rhythms_json"])
        result["session_metrics"] = json.loads(result["session_metrics_json"])
        return result
```

Add import: `from domain import ... RhythmAnalysis` (alongside existing domain imports).

- [ ] **Step 5: Run all tests**

---

### Task R3: Rhythm analysis logic

**Files:**
- Create: `src/rhythm.py`
- Create: `tests/test_rhythm.py`

- [ ] **Step 1: Write rhythm analysis tests**

Create `tests/test_rhythm.py`:

```python
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain import BreathEvent, EventSource, PhaseRhythm, RhythmAnalysis, SessionRhythmMetrics
from rhythm import RhythmAnalyzer


class RhythmAnalyzerTest(unittest.TestCase):
    def _make_events(self):
        return [
            BreathEvent(0, "inhale", "I", 0.0, 4.0, 4, "seconds", [], [], 0.9, EventSource.HYBRID, {}),
            BreathEvent(1, "hold", "H", 4.0, 11.0, 7, "seconds", [], [], 0.88, EventSource.HYBRID, {}),
            BreathEvent(2, "exhale", "E", 11.0, 19.0, 8, "seconds", [], [], 0.91, EventSource.HYBRID, {}),
            BreathEvent(3, "inhale", "I", 19.0, 23.1, 4, "seconds", [], [], 0.9, EventSource.HYBRID, {}),
            BreathEvent(4, "hold", "H", 23.1, 30.0, 7, "seconds", [], [], 0.88, EventSource.HYBRID, {}),
            BreathEvent(5, "exhale", "E", 30.0, 38.2, 8, "seconds", [], [], 0.91, EventSource.HYBRID, {}),
        ]

    def test_computes_intended_actual_deviation_per_phase(self):
        events = self._make_events()
        result = RhythmAnalyzer().analyze(1, events)

        inhale_rhythm = [pr for pr in result.phase_rhythms if pr.phase == "inhale"][0]
        self.assertEqual(inhale_rhythm.intended_duration, 4.0)
        # first inhale: 4.0s actual, second: 4.1s actual -> averaged
        self.assertGreaterEqual(inhale_rhythm.actual_duration, 3.9)
        self.assertLessEqual(inhale_rhythm.actual_duration, 4.2)

    def test_session_metrics_bpm_and_acceleration(self):
        events = self._make_events()
        result = RhythmAnalyzer().analyze(1, events)

        self.assertEqual(result.session_metrics.round_count, 2)
        self.assertGreater(result.session_metrics.overall_bpm, 0)
        self.assertIn(result.session_metrics.acceleration, ("steady", "accelerating", "decelerating", "variable"))
        self.assertEqual(result.session_metrics.phase_ratio, "4:7:8")

    def test_empty_events_returns_low_confidence(self):
        result = RhythmAnalyzer().analyze(1, [])
        self.assertLess(result.confidence_score, 0.3)
        self.assertEqual(result.session_metrics.round_count, 0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test, confirm failure**

- [ ] **Step 3: Create `src/rhythm.py`**

```python
from collections import defaultdict
from typing import Any

from domain import BreathEvent, EventSource, PhaseRhythm, RhythmAnalysis, SessionRhythmMetrics


class RhythmAnalyzer:
    def analyze(self, session_id: int, events: list[BreathEvent]) -> RhythmAnalysis:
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

        phase_rhythms = self._phase_rhythms(events)
        round_count = self._detect_rounds(events)
        round_durations = self._round_durations(events, round_count)
        overall_bpm = self._bpm(events)
        acceleration = self._detect_acceleration(round_durations)
        phase_ratio = self._phase_ratio(events)
        intended_total = sum(getattr(e, "count_value", 0) or 0 for e in events)
        actual_total = sum(e.duration_seconds for e in events)
        consistency = self._consistency(round_durations)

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
                "source": "audio",
                "heuristics": ["phase_duration_aggregation", "round_detection_by_cycle"],
            },
        )

    def _phase_rhythms(self, events: list[BreathEvent]) -> list[PhaseRhythm]:
        by_phase: dict[str, list[float]] = defaultdict(list)
        intended: dict[str, list[float]] = defaultdict(list)
        for event in events:
            actual_dur = event.duration_seconds
            intended_dur = float(event.count_value) if event.count_value is not None else 0.0
            by_phase[event.phase].append(actual_dur)
            intended[event.phase].append(intended_dur)

        rhythms: list[PhaseRhythm] = []
        for phase in ("inhale", "hold", "exhale", "bottom_hold"):
            if phase not in by_phase:
                continue
            actual_avg = sum(by_phase[phase]) / len(by_phase[phase])
            intended_avg = sum(intended[phase]) / len(intended[phase]) if intended[phase] else 0.0
            rhythms.append(PhaseRhythm(
                phase=phase,
                intended_duration=round(intended_avg, 3),
                actual_duration=round(actual_avg, 3),
            ))
        return rhythms

    def _detect_rounds(self, events: list[BreathEvent]) -> int:
        cycle_phases = {"inhale", "exhale"}
        cycle_count = sum(1 for e in events if e.phase in cycle_phases)
        return max(1, cycle_count // 2)

    def _round_durations(self, events: list[BreathEvent], round_count: int) -> list[float]:
        if round_count == 0:
            return []
        phases_per_round = max(1, len(events) // round_count)
        durations: list[float] = []
        for i in range(round_count):
            start_idx = i * phases_per_round
            end_idx = min(start_idx + phases_per_round, len(events))
            if start_idx >= len(events):
                break
            round_events = events[start_idx:end_idx]
            if round_events:
                start_t = round_events[0].start_time
                end_t = round_events[-1].end_time
                durations.append(max(0.0, end_t - start_t))
        return durations

    def _bpm(self, events: list[BreathEvent]) -> float:
        if len(events) < 2:
            return 0.0
        total_time = events[-1].end_time - events[0].start_time
        if total_time <= 0:
            return 0.0
        breath_count = sum(1 for e in events if e.phase == "inhale")
        if breath_count == 0:
            breath_count = 1
        return breath_count / total_time * 60

    def _detect_acceleration(self, round_durations: list[float]) -> str:
        if len(round_durations) < 2:
            return "steady"
        diffs = [round_durations[i + 1] - round_durations[i] for i in range(len(round_durations) - 1)]
        mean_diff = sum(diffs) / len(diffs)
        if all(d < -0.3 for d in diffs):
            return "accelerating"
        if all(d > 0.3 for d in diffs):
            return "decelerating"
        if all(abs(d) <= 0.5 for d in diffs):
            return "steady"
        return "variable"

    def _phase_ratio(self, events: list[BreathEvent]) -> str:
        counts: dict[str, list[int]] = defaultdict(list)
        for event in events:
            if event.count_value is not None:
                counts[event.phase].append(event.count_value)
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
```

- [ ] **Step 4: Run all tests**

---

### Task R4: Wire rhythm into ingestion and CLI

**Files:**
- Modify: `src/ingest.py`
- Modify: `src/main.py`
- Test: `tests/test_ingest_pipeline.py`

- [ ] **Step 1: Add rhythm assertion to existing ingest test**

In `tests/test_ingest_pipeline.py`, after the session/events assertions in `test_ingests_pair_skips_duplicate_and_writes_session_events`, add:

```python
            rhythm = db.get_rhythm_analysis(db.list_sessions()[0]["id"])
            self.assertIsNotNone(rhythm)
            self.assertGreater(rhythm["session_metrics"]["overall_bpm"], 0)
```

- [ ] **Step 2: Run test, confirm failure (rhythm not computed yet)**

- [ ] **Step 3: Modify `src/ingest.py`**

After the `replace_breath_events` and `replace_audio_features` calls, add:

```python
                from rhythm import RhythmAnalyzer
                stored_events_rows = db.list_events(session_id)
                rhythm_events = [
                    BreathEvent(
                        event_index=row["event_index"],
                        phase=row["phase"],
                        symbol=row["symbol"],
                        start_time=row["start_time"],
                        end_time=row["end_time"],
                        count_value=row["count_value"],
                        count_unit=row["count_unit"],
                        modifiers=json.loads(row["modifiers_json"]),
                        technique_terms=json.loads(row["technique_terms_json"]),
                        confidence_score=row["confidence_score"],
                        source=row["source"],
                        evidence=json.loads(row["evidence_json"]),
                    )
                    for row in stored_events_rows
                ]
                if rhythm_events and audio_analysis.duration_seconds > 0:
                    rhythm_result = RhythmAnalyzer().analyze(session_id, rhythm_events)
                    db.upsert_rhythm_analysis(rhythm_result)
```

Add import at top: `import json` and `from domain import BreathEvent` (if not already imported).

- [ ] **Step 4: Add `rhythm` CLI command to `src/main.py`**

Add subparser:

```python
    rhythm = sub.add_parser("rhythm")
    rhythm.add_argument("--session", type=int, required=True)
```

Add handler:

```python
        elif args.command == "rhythm":
            row = db.get_rhythm_analysis(args.session)
            if row:
                print(json.dumps(row, indent=2))
            else:
                print(json.dumps({"error": "no rhythm analysis found for session", "session_id": args.session}))
```

- [ ] **Step 5: Run all tests**

Run: `python3 -m unittest discover -s tests`
Expected: all pass.

---

### Task R5: Verify rhythm end-to-end

- [ ] **Step 1: Run full test suite**

```bash
python3 -m unittest discover -s tests
```

- [ ] **Step 2: Test CLI rhythm command**

```bash
python3 src/main.py --db /tmp/breathwork-rt.sqlite --clips /tmp/rt-clips --progress /tmp/rt-progress.json init
# Create a test pair
mkdir -p /tmp/rt-clips
echo "fake" > /tmp/rt-clips/test.mp3
cat > /tmp/rt-clips/test.vtt << 'EOF'
WEBVTT

00:00:01.000 --> 00:00:04.000
<00:00:01.000>inhale <00:00:02.000>four

00:00:04.000 --> 00:00:11.000
<00:00:04.000>hold <00:00:05.000>seven

00:00:11.000 --> 00:00:19.000
<00:00:11.000>exhale <00:00:12.000>eight
EOF
python3 src/main.py --db /tmp/breathwork-rt.sqlite --clips /tmp/rt-clips --progress /tmp/rt-progress.json ingest
python3 src/main.py --db /tmp/breathwork-rt.sqlite --clips /tmp/rt-clips --progress /tmp/rt-progress.json sessions
python3 src/main.py --db /tmp/breathwork-rt.sqlite --clips /tmp/rt-clips --progress /tmp/rt-progress.json rhythm --session 1
```

Expected: rhythm command outputs JSON with phase_rhythms, session_metrics, and confidence.
