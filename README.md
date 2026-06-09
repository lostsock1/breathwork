# Breathwork Session Analyzer

Local-first pipeline that turns guided-breathwork **MP3 + word-level VTT** pairs into
a precise structured database entry. An LLM analyst is the primary intelligence;
audio analysis runs as a corroboration layer.

## Architecture

```
clips/name.mp3 + clips/name.vtt
            |
            v
   +------------------------------------------------------------+
   |  VttAnnotator                                              |
   |  Parses word-level VTT, annotates silence gaps,            |
   |  long-span words. Produces ParsedWord[].                   |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  NarratorCueExtractor                                      |
   |  Regex-based cue detection: countdowns, holds, sighs,      |
   |  durations, breath counts, intro/closing. -> NarratorCue[] |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  AudioAnalyzer (ffmpeg + numpy)                            |
   |  -> AudioAnalysis (duration + per-window features)         |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  JointBoundaryComputer                                     |
   |  Reconciles narrator cues against audio edges (energy      |
   |  rise/fall, silence gaps). -> JointBoundary[] with         |
   |  confidence: HIGH / MEDIUM / LOW                           |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  LLMAnalyst (shell-out to ANY LLM; JSON in / JSON out)     |
   |  Receives: annotated VTT + narrator cues + joint           |
   |  boundaries + audio anchors. Prompt is technique-agnostic  |
   |  (discovers round structure from transcript).              |
   |  -> SessionAnalysis                                        |
   |     - technique_family, intent, intended_rounds            |
   |     - intended_round_pattern: PhaseSpec[]                  |
   |     - sections: SessionSection[]  (sequential, gap-free)   |
   |     - posture_cues, safety_notes, contraindications        |
   |     - terms_used: TermDefinition[]                         |
   |     - confidence + rationale                               |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  BreathCycleDetector (audio only)                          |
   |  -> AudioCycle[]  (rounds of inhale/exhale phases)         |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  BreathCounter (VTT-derived)                               |
   |  Counts breaths in active sections from silence gaps.      |
   |  Three methods: explicit (narrator says count), countdown  |
   |  (numbered sequence), silence_gap (duration / cycle time). |
   |  Self-calibrates cycle time from first round.              |
   |  -> BreathCount[] with method + confidence + evidence      |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  CrossValidator + SpeechDetector                           |
   |  Audits each LLM section against the audio waveform.       |
   |  -> AudioValidation[]                                      |
   |     - retention_duration, active_breath_count              |
   |     - recovery_breath_cycle, silence_window                |
   |     - section_energy                                       |
   |  Flags: match | marginal | mismatch | no_audio_evidence    |
   +------------------------------------------------------------+
            |
            v
   +------------------------------------------------------------+
   |  RhythmAnalyzer                                            |
   |  -> RhythmAnalysis (per-phase, per-round, per-section)     |
   +------------------------------------------------------------+
            |
            v
                    SQLite v2
```

### Why LLM-first

Regex/keyword segmenters break on natural narration. A clip that says *"three rounds
of breathing in through the nose out through the mouth full active breath and then
double speed"* has none of the trigger phrases a regex parser looks for. An LLM reads
the entire transcript, identifies the session structure (technique family, rounds,
phase boundaries, intended durations, modifiers), and emits a typed JSON object.

Audio is no longer the primary detector. Energy thresholding cannot tell speech from
forceful breathing from background music. Instead, the audio side is used to
**audit** the LLM's claims: does the audio actually show ~30s of silence where the
LLM said a retention belongs? does the active-breathing window contain energy
pulses consistent with the breath count?

Disagreement is always **flagged, never silently overridden**.

### Technique-agnostic prompting

The LLM prompt does **not** assume any particular round structure. Instead, it
instructs the model to discover the technique from the transcript: read what the
narrator describes in round 1, build a phase template, then enforce that template
across all subsequent rounds. This means the same pipeline handles Wim Hof,
box breathing, 4-7-8, kapalabhati, or any guided breathwork technique without
prompt changes.

The prompt is versioned (`PROMPT_VERSION` in `prompt_templates.py`). Bumping the
version invalidates cached LLM responses so they get re-analyzed.

## Installation

```bash
brew install ffmpeg              # macOS  (or `apt install ffmpeg`)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `numpy>=1.26`, `scipy>=1.11`. All other modules are stdlib.

## Quick start

```bash
# 1. Init DB + launch viewer
python3 src/main.py init

# 2. Drop matching MP3 + VTT pairs into clips/  (same basename)
cp my-session.mp3 my-session.vtt clips/

# 3. Configure your LLM command
# Recommended: the bundled direct-API wrapper. Reads your opencode provider
# API key from ~/.config/opencode/opencode.json (or BREATHWORK_LLM_API_KEY)
# and calls the OpenAI-compatible /chat/completions endpoint directly.
# Parallel-safe (no shared state), fast (~4s/call), no agent indirection.
export BREATHWORK_LLM_CMD="python3 scripts/llm_direct.py"
# Optional overrides:
#   BREATHWORK_LLM_BASE_URL   default: https://api.ppq.ai/v1
#   BREATHWORK_LLM_MODEL      default: deepseek/deepseek-v4-flash
#   BREATHWORK_LLM_PROVIDER   default: ppq        (which opencode.json block holds the key)
#   BREATHWORK_LLM_API_KEY                        (bypass opencode.json lookup)
#   BREATHWORK_LLM_MAX_TOKENS default: 8192
#   BREATHWORK_LLM_TIMEOUT    default: 600 seconds
#
# Alternatively, any command that reads prompt-from-stdin (or takes it as
# argv) and emits JSON-to-stdout works:
#   claude -p
#   ollama run <model>
#   opencode run --pure -m <model>   # see note below
#   any wrapper script
#
# WARNING — opencode run: not recommended for parallel ingest. Even with
# --pure, every call is wrapped by whatever ``default_agent`` is set in
# ~/.config/opencode/opencode.json and goes through opencode's session
# SQLite DB. Under parallel load and large prompts, the agent's system
# prompt makes the model emit tool-use messages with no extractable text
# content → empty stdout. The direct wrapper (above) avoids all this.

# 4. Run the pipeline
python3 src/main.py ingest

# 5. Inspect
python3 src/main.py sessions
python3 src/main.py session 1
python3 src/main.py sections   --session 1
python3 src/main.py rhythm     --session 1
python3 src/main.py validations --session 1
python3 src/main.py terms
```

## CLI reference

| Command | Description |
|---------|-------------|
| `init` | Create v2 DB schema, seed default techniques, launch viewer |
| `init --no-serve` | Init DB only, don't launch the viewer |
| `pairs` | Scan `clips/` for `.mp3`/`.vtt` pairs (no DB writes) |
| `ingest [--llm-cmd CMD] [--force]` | Full pipeline. CMD defaults to `$BREATHWORK_LLM_CMD`. |
| `serve [--host H] [--port P]` | Launch the session viewer at `http://127.0.0.1:8788` |
| `status` | Per-file processing state + DB row counts |
| `sessions` | List all analyzed sessions |
| `session ID` | Full detail for one session (sections, pattern, validations, terms, rhythm) |
| `sections --session ID` | Per-section timeline |
| `rhythm --session ID` | Rhythm analysis output |
| `validations --session ID` | All audio cross-checks for a session |
| `terms` | List terms emitted by the LLM that are not yet approved |
| `approve-term TERM SYMBOL NAME [--description] [--type]` | Approve a term |
| `reject-term TERM` | Reject a term |

## Input format

Each session = two files with identical basenames in `clips/`:

```
clips/session-01.mp3
clips/session-01.vtt
```

The VTT should have word-level timestamp tags. The pipeline tolerates either
inline word tags or one-word-per-cue VTTs. Timestamps are passed through to the
LLM verbatim — the model is instructed to copy them, not invent them.

## LLM transport: shell-out

The pipeline never imports a specific LLM SDK. Instead it pipes the prompt to
**stdin of any command** and parses JSON from **stdout**. This makes the
analyst totally agnostic — you control the model entirely from the CLI:

```bash
# DeepSeek via OpenCode (default)
BREATHWORK_LLM_CMD="opencode run --pure -m deepseek/deepseek-v4-flash" python3 src/main.py ingest

# Anthropic via OpenCode
BREATHWORK_LLM_CMD="opencode run --pure -m claude-opus-4-7" python3 src/main.py ingest

# Local Ollama
BREATHWORK_LLM_CMD="ollama run llama3.1:70b" python3 src/main.py ingest

# Custom wrapper that adds auth, retries, etc.
BREATHWORK_LLM_CMD="./scripts/llm-wrapper.sh" python3 src/main.py ingest
```

Markdown fences around the JSON are tolerated. Trailing commas and truncated JSON
are repaired when possible. Bad JSON or non-zero exits raise `TransportError`,
the file pair is marked `failed`, and ingest continues with the next pair.

## What the LLM produces

For each session, a single JSON object matching `SessionAnalysis`:

```jsonc
{
  "technique_family": "wim_hof_style",
  "technique_name": "3-Round Wim Hof with Double Speed and 30s Retention",
  "canonical_notation": "[Active~30 -> Double-speed -> Hold(squeeze) -> Sigh -> Ret30s -> Recovery]x3",
  "intent": "energizing",
  "intended_rounds": 3,

  "intended_round_pattern": [
    {"phase": "active_breathing", "modifiers": ["nose_in_mouth_out"]},
    {"phase": "active_breathing", "modifiers": ["double_speed"]},
    {"phase": "hold",             "modifiers": ["top_hold", "squeeze"]},
    {"phase": "exhale",           "modifiers": ["sigh"]},
    {"phase": "bottom_hold",      "duration_seconds": 30.0, "modifiers": ["exhale_retention"]},
    {"phase": "recovery_breath",  "modifiers": ["inhale", "hold", "sigh"]}
  ],

  "sections": [
    {"index": 0, "section_type": "intro", "start_time": 0.0, "end_time": 2.0, ...},
    {"index": 1, "section_type": "intro", "start_time": 2.0, "end_time": 10.3, ...},
    {"index": 2, "section_type": "technique_description", "start_time": 10.3, ...},
    {"index": 3, "section_type": "technique_description", "start_time": 12.32, ...},
    {"index": 4, "section_type": "round_active",          "round_index": 1, ...},
    {"index": 5, "section_type": "round_active_double",   "round_index": 1, ...},
    {"index": 6, "section_type": "round_retention",       "round_index": 1, "modifiers": ["top_hold"], ...},
    {"index": 7, "section_type": "round_exhale",          "round_index": 1, ...},
    {"index": 8, "section_type": "round_retention",       "round_index": 1, "modifiers": ["bottom_hold"], ...},
    {"index": 9, "section_type": "round_recovery_breath", "round_index": 1, ...},
    // ... rounds 2 and 3 follow the same structure ...
  ],

  "posture_cues": ["comfortable seated position", "bring a smile to your face"],
  "safety_notes": ["practice breath retention in a safe environment"],
  "contraindications": ["pregnancy", "epilepsy", "cardiovascular conditions"],
  "closing_message": "go enjoy the rest of your day. Remember to breathe and remember to laugh.",
  "terms_used": [
    {"term": "breath retention", "definition": "Holding the breath after exhaling", "symbol": "Ret"},
    {"term": "double speed",     "definition": "Active breathing at doubled pace",  "symbol": "2x"}
  ],
  "confidence": 0.92,
  "confidence_rationale": "Clean 3-round structure with 22 HIGH joint boundaries."
}
```

### Section types

| Type | Meaning |
|---|---|
| `intro` | Welcome, setup |
| `technique_description` | Narrator describes the technique to come |
| `round_active` | Active breathing inside a round (any pace) |
| `round_active_double` | Tempo-shifted faster breathing (narrator-cued) |
| `round_retention` | Breath held — top hold, bottom hold, or any pause in breathing |
| `round_exhale` | Brief exhale release (e.g. "let it out with a sigh") |
| `post_hold_rest` | Quiet rest after a hold |
| `round_recovery_breath` | Single inhale-hold-exhale cycle between rounds |
| `transition` | Brief speech between rounds |
| `closing` | Wrap-up |

### Round retention (holds)

`round_retention` is used for ALL holds — top hold (after inhale), bottom hold
(after exhale), and any instructed pause in breathing. They are distinguished by
their position in the round sequence and their `modifiers` array:

| Modifier | Meaning |
|---|---|
| `top_hold` | Breath held in at the top of inhale |
| `bottom_hold` | Breath held out after exhale |
| `exhale_retention` | Formal exhale retention |
| `squeeze` | Narrator cues muscle engagement during hold |
| `recovery_hold` | Hold at top of recovery breath |

### Normalization

The analyst guarantees:
- Sections are **sorted, gap-free, non-overlapping**.
- Final section is **clamped to audio duration**.
- Invalid `section_type` falls back to `intro`.
- All field types are coerced safely.

## Breath counting

`BreathCounter` estimates breaths in `round_active` and `round_active_double`
sections using three methods in priority order:

1. **Explicit** (confidence 0.95): narrator says "five more breaths"
2. **Countdown** (0.90): narrator counts "five, four, three, two, last one" — each number = one breath
3. **Silence gap** (0.6): longest silence window duration / calibrated breath cycle time
4. **Estimated** (0.4): full section duration / cycle time (fallback)

The counter **self-calibrates** breath cycle time from the first round's active
section: if the narrator gives an explicit count, cycle = section_duration / count;
otherwise it uses the median silence-gap duration. This adapts to any technique's
tempo automatically.

Cross-round consistency: if one round has a reliable (explicit/countdown) count,
lower-confidence estimates in other rounds are refined using the duration ratio.

## Joint boundaries

`JointBoundaryComputer` reconciles narrator cues against audio edges to produce
section boundary anchors with confidence levels:

| Confidence | Meaning |
|---|---|
| HIGH | Narrator cue matches an audio edge (energy rise/fall, silence gap) within tolerance |
| MEDIUM | Narrator cue found but no corroborating audio edge |
| LOW | Audio edge with no matching narrator cue |

The LLM is instructed to snap section boundaries to HIGH joint boundaries within
+/-0.3s. MEDIUM boundaries should also produce section boundaries unless the
narrative strongly indicates otherwise. LOW boundaries are advisory.

## Session viewer

A lean stdlib-only web app for visually exploring stored sessions.

```bash
python3 src/main.py serve              # http://127.0.0.1:8788
```

What it shows:

- **Session index** at `/` with one row per analyzed session.
- **Session view** with three sticky tracks driven by `<audio>` playback:
  - **Hero** with technique family, intent, canonical notation, LLM confidence.
  - **Now panel** centered on a circular countdown ring that fills against the
    section's intended duration (when narrator-stated) or its observed
    duration; tinted with the section's color; shows modifiers, narrative
    summary, the verbatim quoted cue that justified the classification, and
    per-section audio validations with flag chips.
  - **Side panel** with intended round pattern, posture cues, safety notes,
    contraindications, glossary, per-round detail (active / hold / recovery
    durations + observed vs intended breath counts + active BPM), closing
    message.
- **Visual timeline** with four overlaid tracks (top -> bottom):
  1. **Round band** showing each round's full span.
  2. **Sections band** colored by section type. Hover for tooltip, click to seek.
  3. **Waveform** — downsampled RMS envelope (peak per bucket).
  4. **Validations** — per-section flag dots (green/yellow/red/gray for
     match/marginal/mismatch/no_audio_evidence).
- **Cursor** that animates at requestAnimationFrame rate during playback and
  snaps on `seek` events.
- **Playback rate** toggle (0.75x / 1x / 1.25x / 1.5x / 2x).

The audio file is streamed with HTTP Range support so scrubbing is instant.
All section-aware state updates happen client-side from `audio.currentTime` —
no server-pushed state, no websockets.

### API routes

| Route | Purpose |
|---|---|
| `GET /` | Session index (SPA) |
| `GET /static/{file}` | Static assets |
| `GET /api/sessions` | List all sessions |
| `GET /api/session/{id}` | Full session bundle |
| `GET /api/session/{id}/waveform?buckets=N` | Downsampled RMS envelope |
| `GET /api/audio/{file_pair_id}` | MP3 with HTTP Range support |
| `POST /api/ingest` | Trigger ingest (body: `{"force": bool}`) |
| `GET /api/ingest/status` | Poll ingest progress |
| `GET /api/ingest/log` | Detailed log with subprocess info |
| `DELETE /api/session/{id}` | Delete a session |

## Audio cross-validation

After parsing the LLM response, every section is checked against the actual
audio.

### Speech-vs-music detection

`SpeechDetector` classifies each 100ms audio window into one of three energy
bands, calibrated against the **session-wide** RMS distribution:

| Label | Condition |
|---|---|
| `loud` | RMS >= ~75% of session median |
| `background` | between quiet floor and loud floor (music, ambient, quiet breath) |
| `quiet` | below 30% of median |

`loud` windows are sub-classified using zero-crossing-rate bursts (fricative
density) into:

| Sub-kind | Condition |
|---|---|
| `speech` | LOUD with ZCR burst > 0.15 in surrounding ~0.8s window |
| `active_breath` | LOUD but smooth ZCR (sustained breath whoosh) |

This solves the music-underneath problem: a 30-second retention with background
music is no longer mistaken for narration, and forceful active-breathing is no
longer mistaken for speech.

### Per-section checks

| Section type | Check | What it measures |
|---|---|---|
| `round_retention` | `retention_duration` | Longest no-speech span in the window |
| `round_retention` | `section_energy` | Non-speech ratio (target >=0.6) |
| `round_active` | `active_breath_count` | Detected inhales vs intended count |
| `round_active` | `section_energy` | LOUD ratio (target >=0.5) |
| `round_active_double` | `active_breath_count` | Detected inhales vs intended count |
| `round_active_double` | `section_energy` | LOUD ratio (target >=0.5) |
| `round_recovery_breath` | `recovery_breath_cycle` | Presence of one inhale + one exhale |
| `post_hold_rest` | `silence_window` | Non-speech ratio (target >=0.7) |
| others | `section_energy` | Informational |

### Validation flags

| Flag | Meaning |
|---|---|
| `match` | Within tolerance |
| `marginal` | Outside primary tolerance, within 2x |
| `mismatch` | Outside 2x tolerance |
| `no_audio_evidence` | Audio couldn't support or refute |

## Rhythm analysis

`RhythmAnalyzer` aggregates the LLM sections + audio cycles into:

- **PhaseRhythm[]** — per phase: intended duration, actual duration, deviation
- **RoundRhythm[]** — per round: active duration, retention duration, recovery duration, observed inhale count, intended count (if narrated), active BPM
- **SessionRhythmMetrics** — overall BPM, round count, round durations, consistency (CoV%), acceleration (`accelerating`/`decelerating`/`steady`/`variable`), phase ratio, intended vs actual totals
- **section_breakdown** — per section type: count, total duration, avg duration, detected inhales

## Database schema

Single SQLite file (default `data/breathwork.sqlite`):

| Table | Purpose |
|---|---|
| `file_pairs` | One row per MP3+VTT pair, status + hashes |
| `sessions` | Top-level LLM analysis for one pair |
| `intended_round_patterns` | N rows per session — phases of one round |
| `session_sections` | N rows per session — sequential timeline + breath counts |
| `session_terms` | Per-session glossary emitted by LLM |
| `narrator_cues` | Raw cue inventory per file pair |
| `joint_boundaries` | Reconciled cue+audio boundaries per file pair |
| `audio_features` | Per-window RMS / ZCR / centroid |
| `audio_cycles` | Detected breath cycles (raw, for validation) |
| `audio_validations` | Per-section audit results |
| `rhythm_analyses` | Aggregated rhythm metrics per session |
| `techniques` | Canonical symbol table (seeded with defaults) |
| `terms` | Pending / approved / rejected natural-language terms |
| `schema_meta` | Schema version tracking for migrations |

`sessions` also stores LLM provenance: `llm_model`, `llm_prompt_hash`,
`llm_raw_response`, `llm_confidence`, `llm_confidence_rationale`.

`session_sections` also stores breath count data: `observed_breath_count`,
`breath_count_method`, `breath_count_evidence`.

## Duplicate protection

`data/progress.json` tracks per-pair processing keyed by `pair_hash + model_label`.
Re-runs with the same content and the same LLM are skipped. Switching LLMs (or
passing `--force`) triggers re-analysis.

## Terms workflow

The LLM emits a glossary (`terms_used`) for each session. Each term is
auto-inserted into `terms` as `pending`. There's no blocking gate — ingestion
never pauses on novel terms.

```bash
python3 src/main.py terms                                 # list pending
python3 src/main.py approve-term "wim hof breathing" WHB "Wim Hof" \
    --description "Hyperventilation + breath holds"
python3 src/main.py reject-term "noisy phrase"
```

## Development

```bash
python3 -m pytest tests/ -v                # full suite (112 tests, ~15s)
python3 -m pytest tests/test_llm_analyst.py -v
```

### Test layout

| File | Covers |
|---|---|
| `test_llm_analyst.py` | LLM response parsing + section normalization |
| `test_llm_transport.py` | Subprocess transport, JSON extraction edge cases |
| `test_llm_snap.py` | Snapshot tests for LLM output regression |
| `test_speech_detector.py` | Speech vs music vs quiet classification (synthetic + real audio) |
| `test_cross_validator.py` | Per-section audio audits |
| `test_db_v2.py` | Schema round-trip, session replace semantics |
| `test_rhythm.py` | Per-round + per-section rhythm |
| `test_audio.py` | ffmpeg decoding on the real clip |
| `test_breath_cycle_detector.py` | Energy-direction cycle detection |
| `test_narrator_cues.py` | Narrator cue extraction (countdowns, holds, sighs, durations) |
| `test_joint_boundaries.py` | Joint boundary computation and cue-audio reconciliation |
| `test_pairing_progress.py` | Pair scanner + progress tracker |
| `test_webserver.py` | HTTP routes + audio Range support |
| `test_ingest_e2e.py` | End-to-end with canned transport |
| `test_cli_smoke.py` | Subprocess CLI smoke |

### Architectural decisions

- **LLM is the primary analyst.** All structural understanding (technique family,
  rounds, phase boundaries, intended durations, modifiers) comes from a single
  LLM call. The model is told to copy timestamps from the VTT, not invent them.
- **Technique-agnostic prompting.** The LLM discovers the round structure from
  the transcript rather than assuming a fixed template. Round 1 is the template;
  all subsequent rounds follow the same structure.
- **LLM-agnostic via subprocess.** No SDK dependency. Configure via
  `$BREATHWORK_LLM_CMD` or `--llm-cmd`.
- **Audio is corroboration, not detection.** Used only by `CrossValidator` and
  `RhythmAnalyzer` to audit + count, never to assign section types.
- **VTT-derived breath counting.** Breath counts come from silence gaps in the
  word-level transcript, not from audio energy analysis. The counter
  self-calibrates cycle time from the first round.
- **Session-wide calibration.** Speech/quiet thresholds are computed from the
  full session and re-used per sub-section, so a section with quieter music
  doesn't recalibrate "music" to "loud."
- **No silent overrides.** When transcript and audio disagree, the disagreement
  lands in `audio_validations` with a flag and observed measurements. The DB
  exposes the evidence; the user decides.
- **Deterministic re-analysis.** Cache key is `pair_hash + model_label`. Same
  file + same model = skip. New model = re-run.
- **Immutable domain types.** All dataclasses are `frozen=True`. State changes
  go through repository methods.

## Project structure

```
breathwork/
├── clips/                              # MP3 + VTT pairs here
├── data/
│   ├── breathwork.sqlite               # SQLite database
│   └── progress.json                   # Per-pair cache key
├── src/
│   ├── main.py                         # CLI entry point (15 subcommands)
│   ├── domain.py                       # Frozen dataclasses
│   ├── db.py                           # SQLite v2 repository
│   ├── ingest.py                       # Pipeline orchestrator
│   ├── llm_transport.py                # SubprocessTransport + InMemoryTransport
│   ├── llm_analyst.py                  # Prompt -> LLM -> SessionAnalysis
│   ├── prompt_templates.py             # System prompt + JSON schema + rules (v10)
│   ├── vtt_annotator.py               # VTT parsing + silence annotation
│   ├── narrator_cues.py                # Regex-based narrator cue extraction
│   ├── joint_boundaries.py             # Cue + audio edge reconciliation
│   ├── audio.py                        # ffmpeg-based feature extractor
│   ├── audio_anchors.py                # Raw audio edge detection
│   ├── speech_detector.py              # Speech/music/quiet classification
│   ├── breath_cycle_detector.py        # Audio cycle detection
│   ├── breath_counter.py              # VTT-derived breath counting
│   ├── cross_validator.py              # Per-section audio audits
│   ├── rhythm.py                       # Aggregated rhythm metrics
│   ├── pairing.py                      # MP3+VTT pair scanner
│   ├── progress.py                     # Hash-based per-pair cache
│   ├── webserver.py                    # Stdlib HTTP server + IngestManager
│   └── static/                         # index.html, style.css, app.js
├── tests/                              # 112 tests across 15 files
├── requirements.txt
└── README.md
```
