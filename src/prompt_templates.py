"""Prompt templates for the LLM analyst.

The prompt is provider-agnostic. It instructs the model to emit a single
JSON object matching the schema in `domain.SessionAnalysis`.

The prompt now layers THREE evidence channels:

  1. NARRATOR_CUES   — deterministically extracted from the VTT.
                       Countdowns, phase verbs, durations, breath counts,
                       round announcements, bookends. PRIMARY TRUTH.

  2. JOINT_BOUNDARIES — narrator cues reconciled against audio anchors.
                       High-confidence = both signals agree. These are
                       the boundaries the LLM should align to.

  3. AUDIO_ANCHORS   — raw silence gaps, energy shifts, speech spans.
                       Corroboration only.

The LLM is told to SNAP its section boundaries to the JOINT_BOUNDARIES list
whenever its narrative reading agrees. After the response, the analyst runs
a deterministic post-snap pass that fixes any small drift.

Versioning: PROMPT_VERSION is part of the cache key. Bump whenever the
schema or instructions change in a way that would invalidate cached
responses.
"""

from __future__ import annotations

import hashlib

from audio_anchors import AudioAnchors, format_anchors
from joint_boundaries import JointBoundary, format_boundaries_for_prompt
from narrator_cues import NarratorCue, format_cues_for_prompt

PROMPT_VERSION = "v10"


SYSTEM_PROMPT = """\
You are a precise breathwork session analyst. You read a word-for-word VTT \
transcript of a guided breathwork session and produce a single structured \
JSON analysis.

THE NARRATOR IS THE AUTHORITY. The narrator's voice explains the structure: \
it counts rounds, names phases, states durations, and cues transitions. \
Every section boundary in your output MUST be justified by a narrator cue.

You will receive a pre-computed JOINT_BOUNDARIES list — narrator cues that \
have been reconciled against the audio. These joint boundaries are your \
PRIMARY EVIDENCE for section boundaries. Snap your section boundaries to \
joint boundaries whenever possible. Disagree only when you have a strong \
narrative reason; explain it in confidence_rationale.

You also receive AUDIO_ANCHORS (raw silence + energy edges) and a NARRATOR_CUES \
list (raw cue inventory). These are subordinate evidence — use them to fill \
in gaps that the joint boundaries don't cover.

Your analysis must be TECHNIQUE-AGNOSTIC. You do not assume any particular \
round structure. Instead, you READ the transcript to discover what the narrator \
actually does: how many rounds, what phases each round contains, whether there \
are tempo shifts, holds, retentions, or recovery breaths. The first round is \
your template — all subsequent rounds follow the same structure.

You do not invent timestamps. You quote the narrator verbatim when justifying \
classifications. You commit to the JSON schema. You output only the JSON \
object — no markdown fences, no prose before or after."""


SCHEMA_DESCRIPTION = """\
SCHEMA (emit one JSON object with EXACTLY these keys):

{
  "technique_family": one of [
    "wim_hof_style", "box_breathing", "4-7-8", "pranayama",
    "kapalabhati", "ujjayi", "coherent", "alternate_nostril",
    "holotropic", "tummo", "freeform", "other"
  ],
  "technique_name": str,            // 2-8 words, human-readable
  "canonical_notation": str,        // compact pattern e.g. "[In4-Hold4-Out4-Hold4]x4" or "[Active~30|B30s|Rec]x3"
  "intent": one of [
    "energizing", "calming", "balancing", "focus", "preparation", "other"
  ],
  "intended_rounds": int,           // narrator-stated round count

  "intended_round_pattern": [       // phases of ONE round, in order
    {
      "phase": one of [
        "inhale", "exhale", "hold", "bottom_hold",
        "active_breathing", "recovery_breath", "rest"
      ],
      "duration_seconds": float | null,
      "breath_count": int | null,
      "modifiers": [str, ...]
    }
  ],

  "sections": [                     // SEQUENTIAL, NON-OVERLAPPING, cover full audio duration
    {
      "index": int,                 // 0-based, dense
      "section_type": one of [
        "intro", "technique_description",
        "round_active", "round_active_double", "round_retention", "round_exhale",
        "post_hold_rest", "round_recovery_breath",
        "transition", "closing"
      ],
      "round_index": int | null,    // 1-based; null for intro/technique_description/transition/closing
      "start_time": float,          // SECONDS, must align with a JOINT_BOUNDARY where possible
      "end_time": float,            // SECONDS, must align with a JOINT_BOUNDARY where possible
      "intended_duration": float | null,
      "intended_breath_count": int | null,
      "modifiers": [str, ...],
      "narrative_summary": str,
      "quoted_cues": [str, ...],    // verbatim from VTT; 1-3 short quotes
      "boundary_evidence": [str, ...] | null,  // optional: joint-boundary times you snapped to
      "confidence": float
    }
  ],

  "posture_cues": [str, ...],
  "safety_notes": [str, ...],
  "contraindications": [str, ...],
  "closing_message": str,
  "terms_used": [
    {"term": str, "definition": str, "symbol": str | null}
  ],
  "confidence": float,
  "confidence_rationale": str
}
"""


RULES = """\
RULES:

1. SEQUENTIAL COVERAGE. Sections must cover the full audio duration from
   0.0 to DURATION_SECONDS with no gaps and no overlaps. Adjacent sections
   share boundaries (section[i].end_time == section[i+1].start_time).

2. JOINT_BOUNDARIES ARE MANDATORY ANCHORS. Every HIGH-confidence joint
   boundary listed below MUST correspond to a section boundary in your
   output, within +/-0.3 seconds. If a HIGH joint boundary appears between
   two sections you would otherwise merge, you must split them at that
   boundary.

   MEDIUM joint boundaries should also produce section boundaries unless
   your reading of the narrative strongly indicates otherwise — note any
   such overrides in confidence_rationale.

   LOW joint boundaries are advisory.

3. ANNOTATED VTT. The transcript shows each word with [start-end] timestamps.
   Silence gaps >= 1.5s are marked <<SILENCE: Xs>>. Words whose timestamp
   span >= 2s are annotated <<word spans Xs of silence>>.

   When a word has embedded silence, the BOUNDARY is the word's END
   timestamp, not its start.

4. SECTION TYPES — choose the best fit for what the narrator describes:

   Non-round sections:
   - intro: welcome, greeting, pre-session talk
   - technique_description: narrator explains the practice, gives instructions
   - transition: between rounds or phases (praise, announcements, countdowns)
   - closing: final words, return to natural breathing

   Round sections (have round_index):
   - round_active: instructed breathing activity (any pace). Covers the
     actual breathing period — the silent gaps between narrator words.
   - round_active_double: a TEMPO SHIFT within active breathing. Use ONLY
     when the narrator explicitly cues a speed change ("double speed",
     "faster pace", "twice the speed"). If no tempo shift is cued, do NOT
     use this type — keep all active breathing in round_active.
   - round_retention: breath is HELD (not breathing). Use for ANY hold —
     after inhale (top hold), after exhale (bottom hold/retention), or
     any instructed pause in breathing. Use modifiers to distinguish:
     "top_hold" (held in), "bottom_hold" (held out), "exhale_retention",
     "squeeze", etc.
   - round_exhale: a brief, distinct exhale release (e.g. "let it out with
     a sigh"). Use when the exhale is narrated as a separate event.
   - round_recovery_breath: a single instructed breath cycle between rounds
     (inhale + hold + exhale).
   - post_hold_rest: rest/silence after a hold, before the next phase.

5. DISCOVERY-BASED ROUND STRUCTURE. You do NOT assume any fixed round
   template. Instead:

   a) Read the transcript to discover what the narrator actually instructs
      in round 1. Identify each phase: when does breathing start, when does
      it stop, are there holds, exhales, retentions, recovery breaths?
   b) Build round 1's section sequence from what you observe.
   c) ALL subsequent rounds MUST follow the SAME structure. If round 1 has
      [active -> hold -> exhale -> retention -> recovery], every round has
      those same sub-sections in the same order. Round consistency is
      mandatory.
   d) If a narrator cue is missing in a later round (e.g. they don't say
      "hold" but the pattern from round 1 implies a hold), infer the
      boundary from timing. The gap between the last breath cue and the
      next phase cue is where the missing phase lives.

6. ROUND CONSISTENCY. Rounds in a session are structurally identical.
   Section durations may vary slightly but the sequence of section types
   and their modifiers must be the same across all rounds. Use round 1's
   timing as a template for detecting phase boundaries in later rounds.

7. COUNTDOWN RULE:
   a) A phase-opening countdown ("round number one in three, two, one";
      "final round in three, two, one") precedes a new round. Activity
      begins AFTER the countdown completes. The boundary is the END of
      the last countdown word.
   b) A tempo-shift countdown ("double speed in three, two, one") marks
      a transition from round_active to round_active_double.
   c) A within-section countdown ("five more breaths. Three, two, last
      one") does NOT start a new section — it's the final breaths inside
      the current active section.

8. NARRATOR CUE EXAMPLES (not exhaustive — adapt to what you hear):
   - Round openers: "round number N", "let's begin", "start breathing"
   - Phase transitions: "hold", "retain", "hold your breath", "release",
     "exhale", "let it out", "breathe out", "recover"
   - Tempo shifts: "double speed", "faster", "pick up the pace"
   - Duration callouts: "30 seconds", "hold for one minute"
   - Breath counts: "30 breaths", "five more breaths"
   - Recovery: "take a deep breath", "recovery breath", "breathe normally"
   - Closing: "return to natural breathing", "come back", "well done"

   Your NARRATOR_CUES block lists the actual cues detected in this session.
   Use those as your primary evidence.

9. INTENDED VALUES. Set intended_duration and intended_breath_count ONLY
   when the narrator states them explicitly. The NARRATOR_CUES block lists
   DURATION_CALLOUT and BREATH_COUNT_CALLOUT cues with their values.

10. INTRO vs TECHNIQUE_DESCRIPTION:
    - intro: welcome greeting (matches INTRO_CUE)
    - technique_description: narrator explains the practice (matches
      TECHNIQUE_DESCRIPTION_CUE)

11. round_index is 1-based and only applies to round_* / post_hold_rest
    sections. Intro/technique_description/transition/closing have null.

12. quoted_cues must be exact substrings from the transcript. 1-3 short
    quotes per section.

13. boundary_evidence (optional): list the JOINT_BOUNDARY times you
    aligned to for start_time and end_time.

14. confidence per section: 1.0 = certain (corroborated by HIGH joint
    boundary), 0.6 = supported by narrator cue only, 0.3 = guess. Be honest.
"""


def _block(title: str, body: str) -> str:
    """Render a labeled prompt block, only if body is non-trivial."""
    body = (body or "").strip()
    if not body:
        return ""
    return f"\n{title}:\n{body}\n"


def build_user_message(
    vtt_content: str,
    duration_seconds: float,
    *,
    audio_anchors: AudioAnchors | None = None,
    narrator_cues: list[NarratorCue] | None = None,
    joint_boundaries: list[JointBoundary] | None = None,
) -> str:
    """Build the user-facing prompt block (excluding system instructions)."""
    blocks: list[str] = []

    if joint_boundaries:
        blocks.append(_block(
            "JOINT_BOUNDARIES (narrator + audio agreement — SNAP YOUR SECTION BOUNDARIES TO THESE)",
            format_boundaries_for_prompt(joint_boundaries),
        ))

    if narrator_cues:
        blocks.append(_block(
            "NARRATOR_CUES (raw inventory of phase cues, countdowns, durations, breath counts)",
            format_cues_for_prompt(narrator_cues),
        ))

    if audio_anchors is not None:
        blocks.append(_block(
            "AUDIO_ANCHORS (raw acoustic edges — corroboration only)",
            format_anchors(audio_anchors),
        ))

    evidence_block = "".join(blocks)

    return f"""{SCHEMA_DESCRIPTION}

{RULES}
{evidence_block}
DURATION_SECONDS: {duration_seconds:.3f}

VTT_TRANSCRIPT (annotated with silence markers):
{vtt_content}

Now produce the JSON object. Do not include any text outside the object."""


def build_full_prompt(
    vtt_content: str,
    duration_seconds: float,
    *,
    audio_anchors: AudioAnchors | None = None,
    narrator_cues: list[NarratorCue] | None = None,
    joint_boundaries: list[JointBoundary] | None = None,
) -> str:
    """Build the full prompt (system + user) as a single string for stdin transport."""
    return f"""{SYSTEM_PROMPT}

{build_user_message(
    vtt_content,
    duration_seconds,
    audio_anchors=audio_anchors,
    narrator_cues=narrator_cues,
    joint_boundaries=joint_boundaries,
)}"""


def prompt_hash(prompt: str) -> str:
    """Stable hash of (prompt_version, full prompt) for cache keying."""
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode())
    h.update(b"\x00")
    h.update(prompt.encode())
    return h.hexdigest()
