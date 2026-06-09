"""Breathwork ingest pipeline (v3).

Per file pair:

  1. Hash-dedup check (progress.json keyed by pair_hash + prompt_hash + model).
  2. Load VTT transcript.
  3. Run AudioAnalyzer for duration + per-window features.
  4. Extract acoustic anchors from audio (silence gaps, energy edges, speech).
  5. Extract NARRATOR CUES deterministically from the VTT.
  6. Reconcile cues + anchors into JOINT BOUNDARIES (narrator-authoritative,
     audio-corroborated).
  7. Run LLMAnalyst on (annotated VTT, audio anchors, cues, boundaries) ->
     SessionAnalysis. The analyst snaps LLM section boundaries to HIGH
     joint boundaries and emits boundary-evidence validations.
  8. Run BreathCycleDetector on audio features -> AudioCycle[].
  9. Run CrossValidator on (SessionAnalysis, AudioAnalysis) -> AudioValidation[].
 10. Run RhythmAnalyzer on (SessionAnalysis, cycles) -> RhythmAnalysis.
 11. Persist everything in one transaction: sessions, sections, cues,
     joint boundaries, audio features/cycles, validations, rhythm.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from audio import AudioAnalyzer
from audio_anchors import extract_anchors
from breath_cycle_detector import BreathCycleDetector
from cross_validator import CrossValidator
from db import BreathworkDatabase
from domain import FilePair, PairStatus
from joint_boundaries import reconcile
from llm_analyst import AnalystError, LLMAnalyst
from llm_transport import LLMTransport, TransportError
from narrator_cues import extract_cues, format_cues_summary
from pairing import PairScanner
from progress import ProgressTracker
from rhythm import RhythmAnalyzer

log = logging.getLogger(__name__)


@dataclass
class _PairResult:
    """Holds the full analysis output for one pair (before DB write)."""
    pair: FilePair
    cache_key: str
    audio: Any
    analysis: Any
    cycles: list
    validations: list
    breath_counts: list
    narrator_cues: list
    joint_boundaries: list
    parsed_words: list


class Ingestor:
    """End-to-end ingest from clips/ to DB."""

    def __init__(
        self,
        db: BreathworkDatabase,
        clips_dir: Path,
        progress_path: Path,
        transport: LLMTransport,
        *,
        audio_analyzer: AudioAnalyzer | None = None,
        cycle_detector: BreathCycleDetector | None = None,
        cross_validator: CrossValidator | None = None,
        rhythm_analyzer: RhythmAnalyzer | None = None,
        max_workers: int = 4,
    ) -> None:
        self.db = db
        self.clips_dir = Path(clips_dir)
        self.progress = ProgressTracker(progress_path)
        self.transport = transport
        self.analyst = LLMAnalyst(transport)
        self.audio = audio_analyzer or AudioAnalyzer()
        self.cycle_detector = cycle_detector or BreathCycleDetector()
        self.validator = cross_validator or CrossValidator(cycle_detector=self.cycle_detector)
        self.rhythm = rhythm_analyzer or RhythmAnalyzer()
        self._max_workers = max(1, min(8, max_workers))
        self._cancel_event: threading.Event | None = None
        self._progress_lock = threading.Lock()
        # New-style callbacks
        self._on_global: Callable[[str, str], None] | None = None
        self._on_pair: Callable[[str, str, str], None] | None = None
        self._on_pairs_discovered: Callable[[list[str]], None] | None = None
        self._on_pair_done: Callable[[str, str, str], None] | None = None

    def ingest(
        self,
        *,
        force: bool = False,
        on_global: Callable[[str, str], None] | None = None,
        on_pair: Callable[[str, str, str], None] | None = None,
        on_pairs_discovered: Callable[[list[str]], None] | None = None,
        on_pair_done: Callable[[str, str, str], None] | None = None,
        on_progress: Callable[[str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        # Backward compat: old on_progress maps to on_global
        if on_progress and not on_global:
            on_global = on_progress

        self._on_global = on_global
        self._on_pair = on_pair
        self._on_pairs_discovered = on_pairs_discovered
        self._on_pair_done = on_pair_done
        self._cancel_event = cancel_event

        scan = PairScanner(self.clips_dir).scan()

        result: dict[str, Any] = {
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "errors": [],
            "missing_pairs": [
                {
                    "basename": m.basename,
                    "has_audio": m.audio_path is not None,
                    "has_vtt": m.vtt_path is not None,
                }
                for m in scan.missing
            ],
        }

        total = len(scan.pairs)
        pair_names = [p.basename for p in scan.pairs]
        self._emit_global("scanning", f"Found {total} pair(s) in clips/")
        if on_pairs_discovered:
            on_pairs_discovered(pair_names)

        # Mark skipped pairs
        work_pairs: list[tuple[FilePair, str]] = []
        for pair in scan.pairs:
            cache_key = self._cache_key(pair)
            if self.progress.should_skip(pair.basename, cache_key, force=force):
                result["skipped"] += 1
                self._emit_pair_done(pair.basename, "skipped")
            else:
                work_pairs.append((pair, cache_key))

        if not work_pairs:
            self._emit_global("done", f"All {total} pair(s) already processed")
            self.progress.save()
            return result

        # Analyze pairs in parallel
        analyzed: list[_PairResult] = []
        n_workers = min(self._max_workers, len(work_pairs))

        self._emit_global("llm", f"Analyzing {len(work_pairs)} clip(s) with {n_workers} worker(s)")

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {}
            for pair, cache_key in work_pairs:
                self._emit_pair(pair.basename, "pending", "Waiting for worker")
                futures[executor.submit(self._analyze_pair, pair, cache_key)] = (pair, cache_key)

            for future in as_completed(futures):
                pair, cache_key = futures[future]
                if self._cancel_event and self._cancel_event.is_set():
                    break
                try:
                    pair_result = future.result()
                    analyzed.append(pair_result)
                except (AnalystError, TransportError) as exc:
                    log.exception("LLM analysis failed for %s", pair.basename)
                    self.db.upsert_file_pair(pair, PairStatus.FAILED, error=str(exc))
                    self.progress.set_status(pair.basename, cache_key, "failed", error=str(exc))
                    result["failed"] += 1
                    result["errors"].append({"basename": pair.basename, "stage": "llm", "error": str(exc)})
                    self._emit_pair_done(pair.basename, "failed", str(exc))
                except Exception as exc:  # noqa: BLE001
                    log.exception("Pipeline failed for %s", pair.basename)
                    self.db.upsert_file_pair(pair, PairStatus.FAILED, error=str(exc))
                    self.progress.set_status(pair.basename, cache_key, "failed", error=str(exc))
                    result["failed"] += 1
                    result["errors"].append({"basename": pair.basename, "stage": "pipeline", "error": str(exc)})
                    self._emit_pair_done(pair.basename, "failed", str(exc))

        # Cancel remaining futures if aborted
        if self._cancel_event and self._cancel_event.is_set():
            self._emit_global("done", "Cancelled")
            self.progress.save()
            return result

        # Persist results sequentially (SQLite serialized)
        for pr in analyzed:
            try:
                self._emit_pair(pr.pair.basename, "persist", "Writing DB")
                self._persist_pair(pr)
                self.progress.set_status(pr.pair.basename, pr.cache_key, "parsed")
                result["processed"] += 1
                self._emit_pair_done(pr.pair.basename, "done")
            except Exception as exc:  # noqa: BLE001
                log.exception("DB persist failed for %s", pr.pair.basename)
                # Roll back the file_pair status to FAILED (upsert_file_pair
                # already committed status=PARSED before the session insert failed)
                try:
                    self.db.upsert_file_pair(pr.pair, PairStatus.FAILED, error=str(exc))
                except Exception:
                    pass  # Best effort - don't mask the original error
                result["failed"] += 1
                result["errors"].append({"basename": pr.pair.basename, "stage": "persist", "error": str(exc)})
                self._emit_pair_done(pr.pair.basename, "failed", str(exc))

        self._emit_global("done", f"Processed {result['processed']}, skipped {result['skipped']}, failed {result['failed']}")
        self.progress.save()
        return result

    def status(self) -> dict[str, Any]:
        return self.progress.summary()

    # ------------------------------------------------------------------

    def _analyze_pair(self, pair: FilePair, cache_key: str) -> _PairResult:
        """Run all analysis for one pair (CPU + LLM). No DB writes."""
        if self._cancel_event and self._cancel_event.is_set():
            raise RuntimeError("Cancelled")

        vtt_text = Path(pair.vtt_path).read_text(encoding="utf-8")

        self._emit_pair(pair.basename, "audio", "Decoding audio")

        # 1. Audio decode + features.
        audio = self.audio.analyze(pair.audio_path)

        # 2. Extract acoustic anchors.
        anchors = extract_anchors(audio)

        # 3. Extract narrator cues.
        narrator_cues, parsed_words, cue_stats = extract_cues(
            vtt_text, audio_duration_seconds=audio.duration_seconds,
        )
        log.info("Narrator cues for %s: %s", pair.basename, format_cues_summary(cue_stats))

        # 4. Reconcile cues + anchors into joint boundaries.
        joint_boundaries, reconcile_stats = reconcile(narrator_cues, anchors)
        log.info(
            "Joint boundaries for %s: total=%d high=%d medium=%d low=%d",
            pair.basename,
            reconcile_stats.boundary_count,
            reconcile_stats.high_confidence,
            reconcile_stats.medium_confidence,
            reconcile_stats.low_confidence,
        )

        # 5. LLM analysis (the slow part).
        self._emit_pair(pair.basename, "llm", "LLM analysis")
        analyst_result = self.analyst.analyze_full(
            vtt_text,
            audio.duration_seconds,
            audio_anchors=anchors,
            narrator_cues=narrator_cues,
            joint_boundaries=joint_boundaries,
        )
        analysis = analyst_result.analysis
        boundary_validations = analyst_result.boundary_validations

        # 6. Detect audio cycles.
        cycles = self.cycle_detector.detect(audio)

        # 7. Cross-validate.
        validations = list(self.validator.validate(analysis, audio)) + list(boundary_validations)

        # 8. Breath counts.
        section_dicts = [
            {
                "section_type": s.section_type,
                "round_index": s.round_index,
                "start_time": s.start_time,
                "end_time": s.end_time,
            }
            for s in analysis.sections
        ]
        from breath_counter import count_breaths_in_sections
        breath_counts = count_breaths_in_sections(parsed_words, narrator_cues, section_dicts)

        return _PairResult(
            pair=pair,
            cache_key=cache_key,
            audio=audio,
            analysis=analysis,
            cycles=cycles,
            validations=validations,
            breath_counts=breath_counts,
            narrator_cues=narrator_cues,
            joint_boundaries=joint_boundaries,
            parsed_words=parsed_words,
        )

    def _persist_pair(self, pr: _PairResult) -> None:
        """Write analysis results to DB (serialized)."""
        pair = pr.pair
        audio = pr.audio
        analysis = pr.analysis

        self._emit_pair(pair.basename, "persist", "Writing DB")

        file_pair_id = self.db.upsert_file_pair(
            pair, PairStatus.PARSED, audio_duration_seconds=audio.duration_seconds,
        )

        session_id = self.db.replace_session(file_pair_id, pair.basename, analysis)
        self.db.replace_audio_features(file_pair_id, audio.features)
        self.db.replace_audio_cycles(file_pair_id, pr.cycles)
        self.db.replace_validations(session_id, pr.validations)
        self.db.replace_narrator_cues(file_pair_id, pr.narrator_cues)
        self.db.replace_joint_boundaries(file_pair_id, pr.joint_boundaries)

        # Re-run rhythm with real session_id (frozen dataclass, can't mutate).
        rhythm = self.rhythm.analyze(session_id, analysis, pr.cycles)
        self.db.upsert_rhythm_analysis(rhythm)

        # Breath counts.
        count_updates = []
        for i, bc in enumerate(pr.breath_counts):
            if bc is not None:
                count_updates.append((i, bc.count, bc.method, bc.evidence))
        if count_updates:
            self.db.update_breath_counts(session_id, count_updates)

        # Auto-populate terms.
        for term in analysis.terms_used:
            self.db.upsert_pending_term(
                term.term, source_pair=pair.basename, context=term.definition,
            )

    def _cache_key(self, pair: FilePair) -> str:
        return f"{pair.pair_hash}::{getattr(self.transport, 'model_label', 'unknown')}"

    def _emit_global(self, stage: str, detail: str) -> None:
        """Thread-safe global progress callback."""
        if self._on_global:
            with self._progress_lock:
                self._on_global(stage, detail)

    def _emit_pair(self, basename: str, stage: str, detail: str) -> None:
        """Thread-safe per-pair progress callback."""
        if self._on_pair:
            with self._progress_lock:
                self._on_pair(basename, stage, detail)

    def _emit_pair_done(self, basename: str, outcome: str, error: str = "") -> None:
        """Thread-safe per-pair completion callback."""
        if self._on_pair_done:
            with self._progress_lock:
                self._on_pair_done(basename, outcome, error)
