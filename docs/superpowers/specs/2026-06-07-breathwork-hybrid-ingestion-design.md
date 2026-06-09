# Breathwork Hybrid Ingestion Design

Date: 2026-06-07

## Purpose

Prepare the breathwork project to ingest hundreds of basename-matched `.mp3` and `.vtt` file pairs and produce accurate structured, time-sensitive breathwork data. The system must preserve duplicate safety, track progress, pause when unknown technique terms are discovered, and produce both session-level summaries and detailed timed breath-event timelines.

## Scope

The ingestion system will support:

- Exact basename pairing, for example `session-001.mp3` with `session-001.vtt`.
- Incremental ingestion with pair-level progress tracking.
- Duplicate prevention using hashes of both audio and VTT files.
- Local-first hybrid analysis using VTT transcript evidence plus MP3 audio features.
- Optional API audio-analysis fallback only when explicitly enabled and local confidence is low or evidence conflicts.
- Strict human review for unknown technique terms before ingestion continues.
- SQLite storage for file pairs, sessions, timed breath events, audio features, techniques, terms, and extraction evidence.

The initial implementation will not train a breath classifier from scratch. Audio analysis will provide timing evidence and confidence support, not definitive inhale/exhale classification without transcript or API evidence.

## Architecture

The project will evolve from a flat parser into a simple layered local pipeline:

```text
clips/
  session-a.mp3
  session-a.vtt
  session-b.mp3
  session-b.vtt
        ↓
Pair scanner
        ↓
Progress / duplicate check
        ↓
VTT semantic parser + audio feature analyzer
        ↓
Hybrid timeline merger
        ↓
Unknown technique review gate
        ↓
SQLite storage
```

Recommended source layout:

```text
src/
  main.py                  # CLI only
  domain.py                # dataclasses and value objects
  ingest.py                # orchestration use case
  pairing.py               # mp3/vtt basename pairing
  progress.py              # progress tracking
  vtt.py                   # VTT parsing
  audio.py                 # ffmpeg + audio feature extraction
  transcript_parser.py     # semantic extraction from transcript
  hybrid.py                # transcript/audio/API reconciliation
  db.py                    # SQLite schema + repository
  reviewer.py              # human review loop
```

Parsing modules return structured domain objects. They do not write SQLite directly. The ingestion use case decides whether to store, pause, skip, or fail a pair.

## Components

### PairScanner

- Finds exact basename pairs only.
- Treats `name.mp3` and `name.vtt` as a valid pair.
- Reports unpaired files as warnings with status `missing_pair`.
- Does not perform fuzzy matching in this version.

### ProgressTracker

- Computes `audio_hash`, `vtt_hash`, and combined `pair_hash`.
- Skips unchanged parsed pairs unless `--force` is used.
- Tracks statuses such as `parsed`, `pending_review`, `failed`, `missing_pair`, and `skipped`.
- Resumes from the pair that paused after the user approves or rejects the pending term.

### TranscriptParser

- Reads word-level and cue-level WebVTT data.
- Detects phase cue words: inhale, breathe in, exhale, breathe out, hold, retain, bottom hold, hold out, rest, recover, relax.
- Detects route and modifier words: nose, nasal, nostril, mouth, forceful, sharp, slow, rapid, active, left nostril, right nostril.
- Extracts numeric patterns and written numbers from zero through sixty.
- Detects technique terms and separates approved terms from unknown candidates.

### AudioAnalyzer

- Uses `ffmpeg` to decode MP3 locally.
- Uses Python scientific packages, primarily `numpy` and `scipy`, for audio features.
- Computes windowed features such as RMS energy, peak energy, zero-crossing rate, spectral centroid, silence flags, and boundary-change scores.
- Provides timing evidence only. It does not independently claim definitive phase labels unless corroborated by transcript or API evidence.

### HybridTimelineMerger

- Uses transcript words and cues as semantic anchors.
- Uses local audio features to refine event boundaries and confidence.
- Expands exact numeric patterns such as `4-7-8` into structured phases.
- Creates lower-confidence inferred events when a transcript has phase cues but no exact count pattern.
- Stores conflicts and supporting evidence in event metadata.

### TechniqueReviewGate

- Preserves the chosen strict behavior: unknown technique terms pause ingestion immediately.
- Stores the pending term, source pair, context, suggested symbol, confidence, and evidence.
- Requires the user to approve or reject the term before ingestion continues.

### Optional APIAnalysisAdapter

- Disabled by default.
- Runs only when `--api-audio-analysis` is provided and local analysis flags low confidence or conflicting evidence.
- Sends only the selected pair's audio/transcript data to the configured provider.
- Returns candidate events, phase labels, technique candidates, timing, and confidence.
- The local reconciler compares API output against VTT and local audio features before storing final data.
- API output never silently bypasses unknown-term review.

## Database Schema

Existing tables `techniques`, `terms`, `clips`, and `patterns` can remain for compatibility. The schema will be expanded with normalized pair/session/event storage.

### `file_pairs`

One row per exact basename pair.

Fields:

- `id`
- `basename`
- `audio_filename`
- `vtt_filename`
- `audio_hash`
- `vtt_hash`
- `pair_hash`
- `audio_duration`
- `vtt_start`
- `vtt_end`
- `status`
- `error_message`
- `processed_at`

Constraints and indexes:

- Unique `basename`.
- Indexed `pair_hash`.
- Status values include `parsed`, `pending_review`, `failed`, `missing_pair`, and `skipped`.

### `sessions`

One row per parsed file pair.

Fields:

- `id`
- `file_pair_id`
- `basename`
- `primary_technique`
- `canonical_notation`
- `rounds`
- `started_at`
- `ended_at`
- `duration_seconds`
- `confidence_score`
- `summary_json`
- `created_at`

### `breath_events`

Many rows per session, ordered by `event_index`.

Fields:

- `id`
- `session_id`
- `event_index`
- `phase`: `inhale`, `exhale`, `hold`, `bottom_hold`, `rest`, `instruction`, or `unknown`
- `symbol`: for example `I`, `E`, `H`, or `B`
- `start_time`
- `end_time`
- `duration_seconds`
- `count_value`
- `count_unit`: `seconds`, `beats`, `cycles`, or `unknown`
- `modifiers_json`
- `technique_terms_json`
- `confidence_score`
- `source`: `transcript`, `audio`, `hybrid`, or `api_hybrid`
- `evidence_json`

Example event evidence:

```json
{
  "transcript_words": [
    {"word": "inhale", "start": 10.2, "end": 10.7},
    {"word": "four", "start": 10.8, "end": 11.1}
  ],
  "audio_features": {
    "energy_change": 0.42,
    "silence_probability": 0.08
  },
  "heuristics": ["cue_word_phase", "count_after_phase", "audio_boundary_refined"]
}
```

### `audio_features`

Stores windowed derived features, not raw audio.

Fields:

- `id`
- `file_pair_id`
- `window_start`
- `window_end`
- `rms_energy`
- `peak_energy`
- `zero_crossing_rate`
- `spectral_centroid`
- `is_silence`
- `feature_json`

### Terms and techniques

The existing term review model remains, with additional confidence and evidence fields added to `terms` when needed.

## Parsing and Heuristic Behavior

### Pair validation

For each `basename.mp3` and `basename.vtt` pair, the ingestor verifies:

- Both files exist.
- Both hashes are computed.
- `ffmpeg` can decode the MP3.
- Audio duration is available.
- VTT timestamps are parseable.
- VTT end time is plausibly close to audio duration.

Severe validation problems mark the pair `failed`. Minor timing mismatches lower confidence and remain visible in evidence.

### Transcript semantic parsing

The VTT is the primary source for semantic labels and timing anchors. The parser detects phase cues, modifiers, counts, rounds, and technique terms. It supports both digits and written numbers from zero through sixty.

### Local audio feature analysis

Audio analysis is local-only unless API fallback is enabled. The audio analyzer decodes MP3 using `ffmpeg`, then computes features in 50-100 ms windows. Features support timing refinement, silence detection, and confidence scoring.

### Hybrid event construction

Rules:

- If transcript gives phase and count, use that as primary evidence.
- If an audio boundary near the transcript cue is clear, refine start or end time.
- If transcript has a phase cue but no count, infer duration from the next cue and nearby audio boundary.
- If transcript has an exact pattern such as `4-7-8`, expand it into phases.
- If no exact numeric pattern exists, infer approximate phase events and mark them with lower confidence.
- If evidence conflicts, store both sides in `evidence_json` and lower confidence.

### Confidence model

Confidence is deterministic and explainable.

High-confidence events usually have:

- Phase cue present.
- Count present.
- Word timestamp present.
- Audio boundary support.

Medium-confidence events usually have:

- Phase cue present.
- No explicit count.
- Timing inferred from next cue.

Low-confidence events usually have:

- Audio-only boundary evidence.
- Sparse transcript evidence.
- VTT/audio duration mismatch.

Each event and each session receives its own confidence score.

## Optional API Fallback

API analysis changes the mode from strictly offline to local-first with optional fallback. It is off by default.

API fallback runs only when both conditions are true:

1. The user passes `--api-audio-analysis`.
2. Local analysis flags the pair as low-confidence or internally inconsistent.

Example trigger reasons:

- VTT cues are sparse.
- Transcript phase timing conflicts with audio boundaries.
- No count pattern exists and inferred timeline confidence is low.
- Audio duration and VTT duration are close enough to trust the pair, but event boundaries are uncertain.
- Local parser produces too many `unknown` or low-confidence events.

API-assisted evidence stored on final events includes provider, model, settings hash, trigger reason, raw API confidence, and reconciler decision. Duplicate tracking includes the API provider, model, settings hash, and parser version when API output affects stored data.

API credentials are read from environment variables. They are never stored in project files.

Recommended default failure behavior for API mode is `local-low-confidence`: if API fallback fails, store local low-confidence output rather than blocking the whole batch.

## CLI Design

Existing commands remain:

```bash
python3 src/main.py init
python3 src/main.py ingest
python3 src/main.py ingest --force
python3 src/main.py status
python3 src/main.py terms
python3 src/main.py review
python3 src/main.py approve-term "kapalabhati breathing" KPB "Kapalabhati breathing" --description "Forceful cleansing breath"
python3 src/main.py reject-term "bad phrase breathing"
```

New ingestion option:

```bash
python3 src/main.py ingest --api-audio-analysis
```

New inspection commands:

```bash
python3 src/main.py pairs
python3 src/main.py sessions
python3 src/main.py events --session SESSION_ID
```

## OpenCode Execution Workflow

From OpenCode after implementation:

```bash
cd /Users/djesys/code/breathwork
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/main.py init
python3 src/main.py pairs
python3 src/main.py ingest
python3 src/main.py status
python3 src/main.py terms
python3 -m unittest discover -s tests
```

For optional API fallback:

```bash
export BREATHWORK_AUDIO_API_PROVIDER="..."
export BREATHWORK_AUDIO_API_KEY="..."
export BREATHWORK_AUDIO_API_MODEL="..."
python3 src/main.py ingest --api-audio-analysis
```

## Testing Strategy

Tests will cover:

- Exact MP3/VTT basename pairing.
- Unpaired files reported but not parsed.
- Pair hash changes when either file changes.
- Duplicate-safe rerun.
- `--force` upsert without duplicate sessions/events.
- Word-level VTT event extraction.
- Cue-level VTT fallback timing.
- Number-word parsing: `four`, `seven`, `eight`.
- Unknown technique pauses ingestion.
- Resume after approve/reject.
- Inferred timeline when no exact count exists.
- Local audio analyzer on tiny fixture audio.
- API fallback mocked so no network is required in tests.
- API fallback runs only for low-confidence local analysis.
- API fallback does not run by default.
- API provider/model/settings evidence is stored when used.
- Failed API calls fall back according to failure mode.

## Acceptance Criteria

The project is ready for user test data when:

- Hundreds of basename-matched `.mp3` and `.vtt` pairs can be dropped into `clips/`.
- `pairs` shows matched and unmatched files.
- `ingest` processes pairs incrementally.
- Unchanged reruns skip already parsed pairs.
- Changed MP3 or VTT content reprocesses only that pair.
- Unknown techniques pause ingestion immediately.
- After approve/reject, ingestion resumes from the paused pair.
- Every parsed pair has a session summary.
- Every parsed pair has a timed event timeline.
- Every event includes confidence and evidence.
- Optional API fallback is explicit, off by default, and only runs for low-confidence or conflicting local results.
- Unit tests pass locally.

## Rhythm Analysis

Rhythm is a first-class analysis dimension. Every parsed session receives a rhythmic profile describing the timing structure at both phase and session level.

### Source of truth

- **Intended rhythm** comes from transcript counts (e.g., "inhale 4, hold 7, exhale 8").
- **Actual rhythm** comes from audio-measured durations derived from the waveform.
- Both are stored separately. Deviation between them is computed and reported.
- Rhythm analysis requires MP3 audio. It does not run on VTT-only data.

### Per-phase rhythm metrics

For each breath phase within a session:

- `phase`: inhale, exhale, hold, bottom_hold, etc.
- `intended_duration`: from transcript count in seconds.
- `actual_duration`: from audio-measured start/end in seconds.
- `deviation_seconds`: actual minus intended.
- `deviation_pct`: percentage deviation from intended.
- `tempo_bpm`: breaths per minute for this phase type across the session.

### Session-level rhythm metrics

- `overall_bpm`: total breaths per minute across the session.
- `round_count`: number of detected rounds.
- `round_duration_seconds`: duration of each round.
- `round_consistency`: standard deviation of round durations as a percentage of mean.
- `acceleration`: whether the session speeds up, slows down, or stays steady. Values: `accelerating`, `decelerating`, `steady`, `variable`.
- `phase_ratio`: inhale:hold:exhale proportion string, for example `4:7:8`.
- `intended_total_duration`: sum of intended phase durations.
- `actual_total_duration`: sum of actual phase durations.

### Database storage

A dedicated `rhythm_analyses` table stores one row per session:

- `id`
- `session_id` FK -> sessions
- `intended_rhythm_json`: per-phase intended durations and counts.
- `actual_rhythm_json`: per-phase audio-measured durations.
- `deviation_json`: per-phase deviation (seconds and percentage).
- `session_metrics_json`: overall BPM, round consistency, acceleration, phase ratio.
- `confidence_score`
- `evidence_json`: heuristics, source features, calculation details.

### Pipeline position

Rhythm analysis runs after the hybrid merger produces final breath events and audio features. It reads stored events and audio features, computes metrics, and writes one row to `rhythm_analyses`.

### CLI

```bash
python3 src/main.py rhythm --session SESSION_ID
```

Shows the full rhythmic profile for one session.

Rhythm analysis is computed automatically during ingestion when audio is present. The `rhythm` CLI command is for inspection only.

## Implementation Constraints

- The baseline ingestion path remains deterministic and local.
- MP3 analysis requires `ffmpeg`, `numpy`, and `scipy`.
- API credentials must come from environment variables.
- Raw audio is not stored in SQLite.
- Parser output must be explainable through evidence JSON.
- The code should keep domain parsing separate from SQLite writes and CLI handling.
- Rhythm analysis requires MP3 audio and does not run on VTT-only data.
