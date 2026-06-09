"""Breathwork v2 SQLite repository.

Schema is purpose-built for LLM-produced SessionAnalysis. There is no legacy
backward-compat path: callers should delete the old .sqlite file before first
use of v2.

Tables (all in one breathwork.sqlite file):
  file_pairs              -- one row per .mp3/.vtt pair
  sessions                -- one row per analyzed session (LLM output rolled up)
  intended_round_patterns -- N rows per session, one per phase of one round
  session_sections        -- N rows per session (sequential, gap-free timeline)
  session_terms           -- N rows per session, glossary of breathwork terms used
  audio_features          -- M rows per file_pair, raw per-window features
  audio_cycles            -- N rows per file_pair, detected breath cycles
  audio_validations       -- N rows per session, per-section audio cross-checks
  rhythm_analyses         -- 1 row per session, aggregated rhythm metrics
  techniques              -- canonical symbol table (seeded with defaults)
  terms                   -- learned natural-language terms, status tracked
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from domain import (
    AudioCycle,
    AudioValidation,
    AudioWindowFeature,
    FilePair,
    PairStatus,
    RhythmAnalysis,
    SessionAnalysis,
)


SCHEMA_VERSION = 3


SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS techniques (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    type TEXT NOT NULL CHECK(type IN ('phase', 'modifier', 'posture', 'technique', 'other')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT UNIQUE NOT NULL,
    symbol TEXT,
    name TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    type TEXT NOT NULL DEFAULT 'technique',
    status TEXT NOT NULL CHECK(status IN ('pending', 'approved', 'rejected')),
    source_pair TEXT NOT NULL DEFAULT '',
    context TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_terms_status ON terms(status);

CREATE TABLE IF NOT EXISTS file_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    basename TEXT UNIQUE NOT NULL,
    audio_path TEXT NOT NULL,
    vtt_path TEXT NOT NULL,
    audio_hash TEXT NOT NULL,
    vtt_hash TEXT NOT NULL,
    pair_hash TEXT NOT NULL,
    audio_duration_seconds REAL,
    status TEXT NOT NULL CHECK(status IN ('parsed', 'pending_review', 'failed', 'missing_pair', 'skipped')),
    error_message TEXT NOT NULL DEFAULT '',
    processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_file_pairs_pair_hash ON file_pairs(pair_hash);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER UNIQUE NOT NULL REFERENCES file_pairs(id),
    basename TEXT NOT NULL,
    technique_family TEXT NOT NULL,
    technique_name TEXT NOT NULL,
    canonical_notation TEXT NOT NULL,
    intent TEXT NOT NULL,
    intended_rounds INTEGER NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL NOT NULL,
    duration_seconds REAL NOT NULL,
    posture_cues_json TEXT NOT NULL DEFAULT '[]',
    safety_notes_json TEXT NOT NULL DEFAULT '[]',
    contraindications_json TEXT NOT NULL DEFAULT '[]',
    closing_message TEXT NOT NULL DEFAULT '',
    llm_model TEXT NOT NULL DEFAULT '',
    llm_prompt_hash TEXT NOT NULL DEFAULT '',
    llm_raw_response TEXT NOT NULL DEFAULT '',
    llm_confidence REAL NOT NULL DEFAULT 0.0,
    llm_confidence_rationale TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_sessions_basename ON sessions(basename);

CREATE TABLE IF NOT EXISTS intended_round_patterns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    phase_index INTEGER NOT NULL,
    phase TEXT NOT NULL,
    duration_seconds REAL,
    breath_count INTEGER,
    modifiers_json TEXT NOT NULL DEFAULT '[]',
    UNIQUE(session_id, phase_index)
);
CREATE INDEX IF NOT EXISTS idx_round_patterns_session ON intended_round_patterns(session_id);

CREATE TABLE IF NOT EXISTS session_sections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    sort_order INTEGER NOT NULL,
    section_type TEXT NOT NULL,
    round_index INTEGER,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    duration_seconds REAL NOT NULL,
    intended_duration REAL,
    intended_breath_count INTEGER,
    observed_breath_count INTEGER,
    breath_count_method TEXT,
    breath_count_evidence TEXT,
    modifiers_json TEXT NOT NULL DEFAULT '[]',
    narrative_summary TEXT NOT NULL DEFAULT '',
    quoted_cues_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.0,
    UNIQUE(session_id, sort_order)
);
CREATE INDEX IF NOT EXISTS idx_sections_session ON session_sections(session_id, sort_order);
CREATE INDEX IF NOT EXISTS idx_sections_type ON session_sections(section_type);

CREATE TABLE IF NOT EXISTS session_terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    term TEXT NOT NULL,
    definition TEXT NOT NULL DEFAULT '',
    symbol TEXT,
    UNIQUE(session_id, term)
);

CREATE TABLE IF NOT EXISTS audio_features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER NOT NULL REFERENCES file_pairs(id),
    window_start REAL NOT NULL,
    window_end REAL NOT NULL,
    rms_energy REAL NOT NULL,
    peak_energy REAL NOT NULL,
    zero_crossing_rate REAL NOT NULL,
    spectral_centroid REAL NOT NULL,
    is_silence INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_features_pair ON audio_features(file_pair_id, window_start);

CREATE TABLE IF NOT EXISTS audio_cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER NOT NULL REFERENCES file_pairs(id),
    round_index INTEGER NOT NULL,
    phase_index INTEGER NOT NULL,
    phase TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    mean_energy REAL NOT NULL,
    mean_zcr REAL NOT NULL,
    spectral_centroid REAL NOT NULL,
    energy_direction TEXT NOT NULL,
    UNIQUE(file_pair_id, round_index, phase_index)
);
CREATE INDEX IF NOT EXISTS idx_cycles_pair ON audio_cycles(file_pair_id, round_index, phase_index);

CREATE TABLE IF NOT EXISTS audio_validations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    section_index INTEGER NOT NULL,
    check_kind TEXT NOT NULL,
    expected_json TEXT NOT NULL DEFAULT '{}',
    observed_json TEXT NOT NULL DEFAULT '{}',
    match_score REAL NOT NULL,
    flags_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_validations_session ON audio_validations(session_id, section_index);

CREATE TABLE IF NOT EXISTS rhythm_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER UNIQUE NOT NULL REFERENCES sessions(id),
    phase_rhythms_json TEXT NOT NULL DEFAULT '[]',
    round_rhythms_json TEXT NOT NULL DEFAULT '[]',
    session_metrics_json TEXT NOT NULL DEFAULT '{}',
    section_breakdown_json TEXT NOT NULL DEFAULT '{}',
    confidence_score REAL NOT NULL DEFAULT 0.0,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS narrator_cues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER NOT NULL REFERENCES file_pairs(id),
    time REAL NOT NULL,
    kind TEXT NOT NULL,
    value_json TEXT NOT NULL DEFAULT 'null',
    raw_text TEXT NOT NULL DEFAULT '',
    word_start INTEGER NOT NULL DEFAULT 0,
    word_end INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_cues_pair ON narrator_cues(file_pair_id, time);
CREATE INDEX IF NOT EXISTS idx_cues_kind ON narrator_cues(kind);

CREATE TABLE IF NOT EXISTS joint_boundaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_pair_id INTEGER NOT NULL REFERENCES file_pairs(id),
    time REAL NOT NULL,
    confidence TEXT NOT NULL CHECK(confidence IN ('high', 'medium', 'low')),
    cue_kinds_json TEXT NOT NULL DEFAULT '[]',
    audio_evidence TEXT,
    audio_time REAL,
    raw_text TEXT NOT NULL DEFAULT '',
    cue_times_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_jbound_pair ON joint_boundaries(file_pair_id, time);
CREATE INDEX IF NOT EXISTS idx_jbound_conf ON joint_boundaries(confidence);
"""

_MIGRATIONS = """
ALTER TABLE session_sections ADD COLUMN observed_breath_count INTEGER;
ALTER TABLE session_sections ADD COLUMN breath_count_method TEXT;
ALTER TABLE session_sections ADD COLUMN breath_count_evidence TEXT;
"""


DEFAULT_TECHNIQUES: list[tuple[str, str, str, str]] = [
    ("I", "Inhale", "Breathe in", "phase"),
    ("E", "Exhale", "Breathe out", "phase"),
    ("H", "Hold", "Hold after inhale", "phase"),
    ("B", "Bottom hold", "Hold after exhale (retention)", "phase"),
    ("A", "Active breathing", "Rapid, forceful breathing in cycle", "phase"),
    ("Rec", "Recovery breath", "Single calming breath between rounds", "phase"),
    ("Rst", "Rest", "Quiet rest, no instructed breathing", "phase"),
    ("Nin", "Nose in", "Inhale through nose", "modifier"),
    ("Mout", "Mouth out", "Exhale through mouth", "modifier"),
    ("Mnose", "Through nose", "Through nose (in and out)", "modifier"),
    ("F", "Forceful", "Forceful breath", "modifier"),
    ("Sigh", "Sigh", "Audible sigh exhale", "modifier"),
    ("DS", "Double speed", "Accelerated tempo", "modifier"),
    ("PF", "Pelvic floor", "Squeeze pelvic floor (mula bandha)", "modifier"),
    ("AB", "Abdominal", "Squeeze abdominal muscles (uddiyana)", "modifier"),
    ("Smile", "Smile", "Gentle smile during practice", "modifier"),
    ("WHB", "Wim Hof-style breathing", "Active breathing + retention rounds", "technique"),
    ("BOX", "Box breathing", "Equal-count four-part breath", "technique"),
    ("478", "4-7-8 breathing", "Inhale 4, hold 7, exhale 8", "technique"),
]


class BreathworkDatabase:
    """SQLite repository for SessionAnalysis + audio cross-validations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")

    def close(self) -> None:
        self._conn.close()

    # ── Schema ──────────────────────────────────────────────────────

    def init_schema(self) -> None:
        self._conn.executescript(SCHEMA_DDL)
        # Run migrations (ALTER TABLE — ignore "duplicate column" errors)
        for stmt in _MIGRATIONS.strip().split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            try:
                self._conn.execute(stmt)
            except Exception:
                pass  # Column already exists
        self._conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES('version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(SCHEMA_VERSION),),
        )
        self._conn.commit()

    def init_default_techniques(self) -> None:
        for symbol, name, description, kind in DEFAULT_TECHNIQUES:
            self._conn.execute(
                """
                INSERT INTO techniques(symbol, name, description, type)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    type = excluded.type
                """,
                (symbol, name, description, kind),
            )
        self._conn.commit()

    # ── Techniques + terms ──────────────────────────────────────────

    def get_techniques(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM techniques ORDER BY type, symbol"
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_pending_term(self, term: str, source_pair: str, context: str) -> None:
        term = _normalize_term(term)
        existing = self._get_term(term)
        if existing and existing["status"] != "pending":
            return
        self._conn.execute(
            """
            INSERT INTO terms(term, status, source_pair, context)
            VALUES (?, 'pending', ?, ?)
            ON CONFLICT(term) DO UPDATE SET
                status = 'pending',
                source_pair = excluded.source_pair,
                context = excluded.context
            """,
            (term, source_pair, context),
        )
        self._conn.commit()

    def approve_term(
        self,
        term: str,
        symbol: str,
        name: str,
        description: str = "",
        technique_type: str = "technique",
    ) -> None:
        term = _normalize_term(term)
        self._conn.execute(
            """
            INSERT INTO techniques(symbol, name, description, type)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                name = excluded.name,
                description = excluded.description,
                type = excluded.type
            """,
            (symbol, name, description, technique_type),
        )
        self._conn.execute(
            """
            INSERT INTO terms(term, symbol, name, description, type, status, reviewed_at)
            VALUES (?, ?, ?, ?, ?, 'approved', CURRENT_TIMESTAMP)
            ON CONFLICT(term) DO UPDATE SET
                symbol = excluded.symbol,
                name = excluded.name,
                description = excluded.description,
                type = excluded.type,
                status = 'approved',
                reviewed_at = CURRENT_TIMESTAMP
            """,
            (term, symbol, name, description, technique_type),
        )
        self._conn.commit()

    def reject_term(self, term: str) -> None:
        self._conn.execute(
            """
            INSERT INTO terms(term, status, reviewed_at)
            VALUES (?, 'rejected', CURRENT_TIMESTAMP)
            ON CONFLICT(term) DO UPDATE SET status = 'rejected', reviewed_at = CURRENT_TIMESTAMP
            """,
            (_normalize_term(term),),
        )
        self._conn.commit()

    def pending_terms(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM terms WHERE status = 'pending' ORDER BY created_at"
        ).fetchall()
        return [dict(r) for r in rows]

    def _get_term(self, term: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM terms WHERE term = ?", (_normalize_term(term),)
        ).fetchone()
        return dict(row) if row else None

    # ── File pairs ──────────────────────────────────────────────────

    def upsert_file_pair(
        self,
        pair: FilePair,
        status: str = PairStatus.PENDING_REVIEW,
        *,
        audio_duration_seconds: float | None = None,
        error: str = "",
    ) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO file_pairs(
                basename, audio_path, vtt_path,
                audio_hash, vtt_hash, pair_hash,
                audio_duration_seconds, status, error_message, processed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(basename) DO UPDATE SET
                audio_path = excluded.audio_path,
                vtt_path = excluded.vtt_path,
                audio_hash = excluded.audio_hash,
                vtt_hash = excluded.vtt_hash,
                pair_hash = excluded.pair_hash,
                audio_duration_seconds = excluded.audio_duration_seconds,
                status = excluded.status,
                error_message = excluded.error_message,
                processed_at = CURRENT_TIMESTAMP
            """,
            (
                pair.basename,
                str(pair.audio_path),
                str(pair.vtt_path),
                pair.audio_hash,
                pair.vtt_hash,
                pair.pair_hash,
                audio_duration_seconds,
                status,
                error,
            ),
        )
        self._conn.commit()
        # Never use cur.lastrowid here: on the ON CONFLICT DO UPDATE branch,
        # Python's sqlite3 sets it to sqlite3_last_insert_rowid(conn), which is
        # the connection's last actual INSERT rowid — from a different table
        # (e.g. sessions) after the first persist. basename is UNIQUE, so the
        # SELECT is authoritative.
        row = self._conn.execute(
            "SELECT id FROM file_pairs WHERE basename = ?", (pair.basename,)
        ).fetchone()
        return int(row["id"])

    def list_file_pairs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM file_pairs ORDER BY processed_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Session analysis storage ────────────────────────────────────

    def replace_session(
        self, file_pair_id: int, basename: str, analysis: SessionAnalysis
    ) -> int:
        """Insert (or replace) the session row and clear dependent rows."""
        existing = self._conn.execute(
            "SELECT id FROM sessions WHERE file_pair_id = ?", (file_pair_id,)
        ).fetchone()
        if existing:
            self._clear_session_children(existing["id"])
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (existing["id"],))

        cur = self._conn.execute(
            """
            INSERT INTO sessions(
                file_pair_id, basename,
                technique_family, technique_name, canonical_notation, intent,
                intended_rounds, started_at, ended_at, duration_seconds,
                posture_cues_json, safety_notes_json, contraindications_json,
                closing_message,
                llm_model, llm_prompt_hash, llm_raw_response,
                llm_confidence, llm_confidence_rationale
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                file_pair_id,
                basename,
                analysis.technique_family,
                analysis.technique_name,
                analysis.canonical_notation,
                analysis.intent,
                analysis.intended_rounds,
                analysis.started_at,
                analysis.ended_at,
                analysis.duration_seconds,
                json.dumps(analysis.posture_cues),
                json.dumps(analysis.safety_notes),
                json.dumps(analysis.contraindications),
                analysis.closing_message,
                analysis.model,
                analysis.prompt_hash,
                analysis.raw_response,
                analysis.confidence,
                analysis.confidence_rationale,
            ),
        )
        session_id = int(cur.lastrowid)

        self._insert_round_pattern(session_id, analysis)
        self._insert_sections(session_id, analysis)
        self._insert_terms(session_id, analysis)
        self._conn.commit()
        return session_id

    def _clear_session_children(self, session_id: int) -> None:
        for table in (
            "intended_round_patterns",
            "session_sections",
            "session_terms",
            "audio_validations",
            "rhythm_analyses",
        ):
            self._conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))

    def _insert_round_pattern(self, session_id: int, analysis: SessionAnalysis) -> None:
        self._conn.executemany(
            """
            INSERT INTO intended_round_patterns(
                session_id, phase_index, phase, duration_seconds, breath_count, modifiers_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    i,
                    spec.phase,
                    spec.duration_seconds,
                    spec.breath_count,
                    json.dumps(spec.modifiers),
                )
                for i, spec in enumerate(analysis.intended_round_pattern)
            ],
        )

    def _insert_sections(self, session_id: int, analysis: SessionAnalysis) -> None:
        self._conn.executemany(
            """
            INSERT INTO session_sections(
                session_id, sort_order,
                section_type, round_index,
                start_time, end_time, duration_seconds,
                intended_duration, intended_breath_count,
                modifiers_json, narrative_summary, quoted_cues_json, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    i,
                    s.section_type,
                    s.round_index,
                    s.start_time,
                    s.end_time,
                    s.duration_seconds,
                    s.intended_duration,
                    s.intended_breath_count,
                    json.dumps(s.modifiers),
                    s.narrative_summary,
                    json.dumps(s.quoted_cues),
                    s.confidence,
                )
                for i, s in enumerate(analysis.sections)
            ],
        )

    def update_breath_counts(
        self,
        session_id: int,
        counts: list[tuple[int, int | None, str | None, str | None]],
    ) -> None:
        """Update observed breath counts for sections.

        Args:
            counts: list of (sort_order, count, method, evidence) tuples.
        """
        self._conn.executemany(
            """
            UPDATE session_sections
            SET observed_breath_count = ?,
                breath_count_method = ?,
                breath_count_evidence = ?
            WHERE session_id = ? AND sort_order = ?
            """,
            [
                (count, method, evidence, session_id, sort_order)
                for sort_order, count, method, evidence in counts
            ],
        )

    def _insert_terms(self, session_id: int, analysis: SessionAnalysis) -> None:
        seen: set[str] = set()
        rows: list[tuple[int, str, str, str | None]] = []
        for term in analysis.terms_used:
            key = _normalize_term(term.term)
            if key in seen:
                continue
            seen.add(key)
            rows.append((session_id, key, term.definition, term.symbol))
        if rows:
            self._conn.executemany(
                """
                INSERT INTO session_terms(session_id, term, definition, symbol)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

    def list_sessions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_sections(self, session_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM session_sections WHERE session_id = ? ORDER BY sort_order",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_round_pattern(self, session_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM intended_round_patterns WHERE session_id = ? ORDER BY phase_index",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_session_terms(self, session_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM session_terms WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Audio storage ───────────────────────────────────────────────

    def replace_audio_features(
        self, file_pair_id: int, features: list[AudioWindowFeature]
    ) -> None:
        self._conn.execute(
            "DELETE FROM audio_features WHERE file_pair_id = ?", (file_pair_id,)
        )
        self._conn.executemany(
            """
            INSERT INTO audio_features(
                file_pair_id, window_start, window_end,
                rms_energy, peak_energy, zero_crossing_rate,
                spectral_centroid, is_silence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    file_pair_id,
                    f.window_start,
                    f.window_end,
                    f.rms_energy,
                    f.peak_energy,
                    f.zero_crossing_rate,
                    f.spectral_centroid,
                    int(f.is_silence),
                )
                for f in features
            ],
        )
        self._conn.commit()

    def replace_audio_cycles(self, file_pair_id: int, cycles: list[AudioCycle]) -> None:
        self._conn.execute(
            "DELETE FROM audio_cycles WHERE file_pair_id = ?", (file_pair_id,)
        )
        rows: list[tuple] = []
        for c in cycles:
            for pi, p in enumerate(c.phases):
                rows.append((
                    file_pair_id,
                    c.round_index,
                    pi,
                    p.phase,
                    p.start_time,
                    p.end_time,
                    p.mean_energy,
                    p.mean_zcr,
                    p.spectral_centroid,
                    p.energy_direction,
                ))
        if rows:
            self._conn.executemany(
                """
                INSERT INTO audio_cycles(
                    file_pair_id, round_index, phase_index, phase,
                    start_time, end_time, mean_energy, mean_zcr,
                    spectral_centroid, energy_direction
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        self._conn.commit()

    def list_audio_cycles(self, file_pair_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audio_cycles WHERE file_pair_id = ? "
            "ORDER BY round_index, phase_index",
            (file_pair_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Validations ─────────────────────────────────────────────────

    def replace_validations(
        self, session_id: int, validations: list[AudioValidation]
    ) -> None:
        self._conn.execute(
            "DELETE FROM audio_validations WHERE session_id = ?", (session_id,)
        )
        self._conn.executemany(
            """
            INSERT INTO audio_validations(
                session_id, section_index, check_kind,
                expected_json, observed_json, match_score, flags_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    v.section_index,
                    v.check_kind,
                    json.dumps(v.expected),
                    json.dumps(v.observed),
                    v.match_score,
                    json.dumps(v.flags),
                )
                for v in validations
            ],
        )
        self._conn.commit()

    def list_validations(self, session_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM audio_validations WHERE session_id = ? "
            "ORDER BY section_index, id",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Narrator cues + joint boundaries (per file_pair) ────────────

    def replace_narrator_cues(
        self,
        file_pair_id: int,
        cues: list[Any],   # list[NarratorCue]; typed Any to keep db.py decoupled
    ) -> None:
        self._conn.execute(
            "DELETE FROM narrator_cues WHERE file_pair_id = ?", (file_pair_id,)
        )
        if not cues:
            self._conn.commit()
            return
        rows = []
        for c in cues:
            rows.append((
                file_pair_id,
                float(c.time),
                str(c.kind),
                json.dumps(c.value),
                str(c.raw_text),
                int(c.word_span[0]),
                int(c.word_span[1]),
                float(c.confidence),
            ))
        self._conn.executemany(
            """
            INSERT INTO narrator_cues(
                file_pair_id, time, kind, value_json, raw_text,
                word_start, word_end, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def list_narrator_cues(self, file_pair_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM narrator_cues WHERE file_pair_id = ? ORDER BY time, id",
            (file_pair_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["value"] = json.loads(d.pop("value_json"))
            out.append(d)
        return out

    def replace_joint_boundaries(
        self,
        file_pair_id: int,
        boundaries: list[Any],  # list[JointBoundary]
    ) -> None:
        self._conn.execute(
            "DELETE FROM joint_boundaries WHERE file_pair_id = ?", (file_pair_id,)
        )
        if not boundaries:
            self._conn.commit()
            return
        rows = []
        for b in boundaries:
            rows.append((
                file_pair_id,
                float(b.time),
                str(b.confidence),
                json.dumps(list(b.cue_kinds)),
                b.audio_evidence,
                b.audio_time,
                str(b.raw_text),
                json.dumps(list(b.cue_times)),
            ))
        self._conn.executemany(
            """
            INSERT INTO joint_boundaries(
                file_pair_id, time, confidence, cue_kinds_json,
                audio_evidence, audio_time, raw_text, cue_times_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def list_joint_boundaries(self, file_pair_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM joint_boundaries WHERE file_pair_id = ? ORDER BY time, id",
            (file_pair_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["cue_kinds"] = json.loads(d.pop("cue_kinds_json"))
            d["cue_times"] = json.loads(d.pop("cue_times_json"))
            out.append(d)
        return out

    # ── Rhythm ──────────────────────────────────────────────────────

    def upsert_rhythm_analysis(self, analysis: RhythmAnalysis) -> int:
        phases_data = [
            {
                "phase": pr.phase,
                "intended_duration": pr.intended_duration,
                "actual_duration": pr.actual_duration,
                "deviation_seconds": pr.deviation_seconds,
                "deviation_pct": pr.deviation_pct,
            }
            for pr in analysis.phase_rhythms
        ]
        round_data = [asdict(r) for r in analysis.round_rhythms]
        metrics_data = asdict(analysis.session_metrics)
        cur = self._conn.execute(
            """
            INSERT INTO rhythm_analyses(
                session_id, phase_rhythms_json, round_rhythms_json,
                session_metrics_json, section_breakdown_json,
                confidence_score, evidence_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                phase_rhythms_json = excluded.phase_rhythms_json,
                round_rhythms_json = excluded.round_rhythms_json,
                session_metrics_json = excluded.session_metrics_json,
                section_breakdown_json = excluded.section_breakdown_json,
                confidence_score = excluded.confidence_score,
                evidence_json = excluded.evidence_json,
                computed_at = CURRENT_TIMESTAMP
            """,
            (
                analysis.session_id,
                json.dumps(phases_data),
                json.dumps(round_data),
                json.dumps(metrics_data),
                json.dumps(analysis.section_breakdown),
                analysis.confidence_score,
                json.dumps(analysis.evidence),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_rhythm_analysis(self, session_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM rhythm_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["phase_rhythms"] = json.loads(result["phase_rhythms_json"])
        result["round_rhythms"] = json.loads(result["round_rhythms_json"])
        result["session_metrics"] = json.loads(result["session_metrics_json"])
        result["section_breakdown"] = json.loads(result["section_breakdown_json"])
        return result

    # ── Deletion ─────────────────────────────────────────────────────

    def delete_session(self, session_id: int) -> bool:
        """Delete a session and all dependent rows. Returns True if found."""
        row = self._conn.execute(
            "SELECT file_pair_id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not row:
            return False
        file_pair_id = int(row["file_pair_id"])

        self._clear_session_children(session_id)
        self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

        # Clean up audio data tied to this file pair (may be shared if
        # re-ingested, but we wipe them so the pair can be cleanly re-scanned).
        self._conn.execute("DELETE FROM audio_cycles WHERE file_pair_id = ?", (file_pair_id,))
        self._conn.execute("DELETE FROM audio_features WHERE file_pair_id = ?", (file_pair_id,))
        self._conn.execute("DELETE FROM narrator_cues WHERE file_pair_id = ?", (file_pair_id,))
        self._conn.execute("DELETE FROM joint_boundaries WHERE file_pair_id = ?", (file_pair_id,))
        self._conn.execute("DELETE FROM file_pairs WHERE id = ?", (file_pair_id,))

        self._conn.commit()
        return True

    # ── Misc ────────────────────────────────────────────────────────

    def counts(self) -> dict[str, int]:
        tables = (
            "file_pairs",
            "sessions",
            "session_sections",
            "intended_round_patterns",
            "session_terms",
            "audio_features",
            "audio_cycles",
            "audio_validations",
            "rhythm_analyses",
            "narrator_cues",
            "joint_boundaries",
            "techniques",
            "terms",
        )
        return {
            t: int(self._conn.execute(f"SELECT COUNT(*) AS c FROM {t}").fetchone()["c"])
            for t in tables
        }


def _normalize_term(term: str) -> str:
    return " ".join(term.lower().strip().replace("_", " ").split())


