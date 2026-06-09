"""LLM analyst: turn a VTT transcript into a structured SessionAnalysis.

This is the primary intelligence in the pipeline. The analyst:

  1. Extracts deterministic narrator cues from the VTT.
  2. Reconciles cues with audio anchors into joint boundaries.
  3. Builds a deterministic prompt that includes all evidence.
  4. Calls the configured LLM transport (subprocess or in-memory).
  5. Parses + validates the JSON response into SessionAnalysis dataclasses.
  6. Snaps LLM section boundaries to HIGH-confidence joint boundaries
     (delegated to boundary_snap module).
  7. Emits boundary-evidence validations (drift, missing, unsupported).

Validation errors raise AnalystError. Field-level repairs (clamping ranges,
filling missing fields) happen silently and are recorded in the response
provenance.

The analyst.analyze(...) signature accepts pre-computed cues + boundaries
to avoid duplicate work in the ingest pipeline. If they're omitted, the
analyst computes them itself from the VTT (cue extraction is deterministic
and audio anchors are optional).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from audio_anchors import AudioAnchors
from boundary_snap import snap as boundary_snap
from domain import (
    AudioValidation,
    PhaseSpec,
    SectionType,
    SessionAnalysis,
    SessionSection,
    TermDefinition,
)
from joint_boundaries import (
    JointBoundary,
    reconcile,
)
from llm_transport import LLMTransport
from narrator_cues import (
    NarratorCue,
    extract_cues,
)
from prompt_templates import (
    build_full_prompt,
    prompt_hash as compute_prompt_hash,
)
from vtt_annotator import annotate_vtt


log = logging.getLogger(__name__)


class AnalystError(RuntimeError):
    """Raised when the LLM response cannot be parsed into a SessionAnalysis."""


@dataclass(frozen=True)
class AnalysisResult:
    """Bundled output of an LLM analyst run.

    Includes the parsed SessionAnalysis plus boundary-evidence validations
    and the joint boundaries that informed the snap. The validations are
    appended to whatever cross_validator produces."""
    analysis: SessionAnalysis
    boundary_validations: list[AudioValidation]
    narrator_cues: list[NarratorCue]
    joint_boundaries: list[JointBoundary]
    snap_stats: dict[str, Any]


class LLMAnalyst:
    def __init__(
        self,
        transport: LLMTransport,
        *,
        model_label: str | None = None,
    ) -> None:
        self.transport = transport
        self.model_label = (
            model_label
            or getattr(transport, "model_label", "")
            or "unknown"
        )

    # ── Public API ──────────────────────────────────────────────────

    def analyze(
        self,
        vtt_content: str,
        duration_seconds: float,
        *,
        audio_anchors: AudioAnchors | None = None,
        narrator_cues: list[NarratorCue] | None = None,
        joint_boundaries: list[JointBoundary] | None = None,
    ) -> SessionAnalysis:
        """Back-compat shim: returns just the SessionAnalysis."""
        return self.analyze_full(
            vtt_content,
            duration_seconds,
            audio_anchors=audio_anchors,
            narrator_cues=narrator_cues,
            joint_boundaries=joint_boundaries,
        ).analysis

    def analyze_full(
        self,
        vtt_content: str,
        duration_seconds: float,
        *,
        audio_anchors: AudioAnchors | None = None,
        narrator_cues: list[NarratorCue] | None = None,
        joint_boundaries: list[JointBoundary] | None = None,
    ) -> AnalysisResult:
        """Run the full analyst pipeline and return AnalysisResult.

        If narrator_cues or joint_boundaries are not supplied, they are
        computed deterministically from vtt_content + audio_anchors.
        """
        # 1. Deterministic cue + boundary extraction
        if narrator_cues is None:
            narrator_cues, _, _ = extract_cues(
                vtt_content, audio_duration_seconds=duration_seconds,
            )
        if joint_boundaries is None:
            joint_boundaries, _ = reconcile(narrator_cues, audio_anchors)

        # 2. Annotated transcript for the LLM
        annotated_vtt = annotate_vtt(vtt_content)
        prompt = build_full_prompt(
            annotated_vtt,
            duration_seconds,
            audio_anchors=audio_anchors,
            narrator_cues=narrator_cues,
            joint_boundaries=joint_boundaries,
        )
        phash = compute_prompt_hash(prompt)

        # 3. LLM call
        raw = self.transport.call(prompt)
        if not isinstance(raw, dict):
            raise AnalystError(
                f"LLM response is not an object: {type(raw).__name__}"
            )

        # 4. Parse + normalize
        analysis = self._parse(raw, phash, duration_seconds)

        # 5. Snap to joint boundaries + emit boundary validations
        analysis, boundary_validations, snap_stats = self._snap_to_boundaries(
            analysis, joint_boundaries, narrator_cues, duration_seconds,
        )

        return AnalysisResult(
            analysis=analysis,
            boundary_validations=boundary_validations,
            narrator_cues=narrator_cues,
            joint_boundaries=joint_boundaries,
            snap_stats=snap_stats,
        )

    # ── Parsing ─────────────────────────────────────────────────────

    def _parse(
        self, raw: dict[str, Any], prompt_hash: str, duration_seconds: float
    ) -> SessionAnalysis:
        sections = self._parse_sections(raw.get("sections", []))
        sections = self._normalize_sections(sections, duration_seconds)

        round_pattern = self._parse_round_pattern(raw.get("intended_round_pattern", []))
        terms = self._parse_terms(raw.get("terms_used", []))

        return SessionAnalysis(
            technique_family=_str(raw.get("technique_family"), "other"),
            technique_name=_str(raw.get("technique_name"), ""),
            canonical_notation=_str(raw.get("canonical_notation"), ""),
            intent=_str(raw.get("intent"), "other"),
            intended_rounds=_int(raw.get("intended_rounds"), 1),
            intended_round_pattern=round_pattern,
            sections=sections,
            posture_cues=_str_list(raw.get("posture_cues")),
            safety_notes=_str_list(raw.get("safety_notes")),
            contraindications=_str_list(raw.get("contraindications")),
            closing_message=_str(raw.get("closing_message"), ""),
            terms_used=terms,
            confidence=_float_clamp(raw.get("confidence"), 0.0, 1.0, default=0.5),
            confidence_rationale=_str(raw.get("confidence_rationale"), ""),
            model=self.model_label,
            prompt_hash=prompt_hash,
            raw_response=json.dumps(raw, separators=(",", ":")),
        )

    def _parse_sections(self, raw_sections: Any) -> list[SessionSection]:
        if not isinstance(raw_sections, list) or not raw_sections:
            raise AnalystError("LLM response has no `sections` array")

        parsed: list[SessionSection] = []
        for i, rs in enumerate(raw_sections):
            if not isinstance(rs, dict):
                raise AnalystError(f"section[{i}] is not an object")

            section_type = _str(rs.get("section_type"), SectionType.INTRO)
            if section_type not in SectionType.ALL:
                section_type = SectionType.INTRO

            start_time = _float(rs.get("start_time"), 0.0)
            end_time = _float(rs.get("end_time"), start_time)
            if end_time < start_time:
                end_time = start_time

            parsed.append(SessionSection(
                index=i,
                section_type=section_type,
                round_index=_opt_int(rs.get("round_index")),
                start_time=round(start_time, 3),
                end_time=round(end_time, 3),
                intended_duration=_opt_float(rs.get("intended_duration")),
                intended_breath_count=_opt_int(rs.get("intended_breath_count")),
                modifiers=_str_list(rs.get("modifiers")),
                narrative_summary=_str(rs.get("narrative_summary"), ""),
                quoted_cues=_str_list(rs.get("quoted_cues")),
                confidence=_float_clamp(rs.get("confidence"), 0.0, 1.0, default=0.5),
            ))
        return parsed

    def _normalize_sections(
        self, sections: list[SessionSection], duration_seconds: float
    ) -> list[SessionSection]:
        """Sort by start_time, snap boundaries to remove gaps/overlaps, clamp to duration."""
        if not sections:
            return sections

        sorted_secs = sorted(sections, key=lambda s: s.start_time)
        result: list[SessionSection] = []

        for i, s in enumerate(sorted_secs):
            start = s.start_time
            end = s.end_time

            if result:
                prev = result[-1]
                if start < prev.end_time:
                    start = prev.end_time
                elif start > prev.end_time:
                    result[-1] = _with_end(prev, start)

            if i == len(sorted_secs) - 1 and duration_seconds > 0:
                end = max(end, duration_seconds)

            if end < start:
                end = start

            result.append(SessionSection(
                index=i,
                section_type=s.section_type,
                round_index=s.round_index,
                start_time=round(start, 3),
                end_time=round(end, 3),
                intended_duration=s.intended_duration,
                intended_breath_count=s.intended_breath_count,
                modifiers=s.modifiers,
                narrative_summary=s.narrative_summary,
                quoted_cues=s.quoted_cues,
                confidence=s.confidence,
            ))

        return result

    def _parse_round_pattern(self, raw: Any) -> list[PhaseSpec]:
        if not isinstance(raw, list):
            return []
        out: list[PhaseSpec] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            out.append(PhaseSpec(
                phase=_str(entry.get("phase"), "inhale"),
                duration_seconds=_opt_float(entry.get("duration_seconds")),
                breath_count=_opt_int(entry.get("breath_count")),
                modifiers=_str_list(entry.get("modifiers")),
            ))
        return out

    def _parse_terms(self, raw: Any) -> list[TermDefinition]:
        if not isinstance(raw, list):
            return []
        out: list[TermDefinition] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            term = _str(entry.get("term"), "").strip()
            if not term:
                continue
            out.append(TermDefinition(
                term=term,
                definition=_str(entry.get("definition"), ""),
                symbol=_opt_str(entry.get("symbol")),
            ))
        return out

    # ── Snap-to-joint-boundary pass (delegated to boundary_snap) ────

    def _snap_to_boundaries(
        self,
        analysis: SessionAnalysis,
        joint_boundaries: list[JointBoundary],
        narrator_cues: list[NarratorCue],
        duration_seconds: float,
    ) -> tuple[SessionAnalysis, list, dict[str, Any]]:
        """Snap LLM section boundaries to joint boundaries.

        Delegates to the boundary_snap module. Returns the same tuple
        shape as before: (snapped_analysis, validations, stats).
        """
        result = boundary_snap(
            analysis.sections,
            joint_boundaries,
            narrator_cues,
            duration_seconds,
        )

        snapped_analysis = SessionAnalysis(
            technique_family=analysis.technique_family,
            technique_name=analysis.technique_name,
            canonical_notation=analysis.canonical_notation,
            intent=analysis.intent,
            intended_rounds=analysis.intended_rounds,
            intended_round_pattern=analysis.intended_round_pattern,
            sections=result.snapped_sections,
            posture_cues=analysis.posture_cues,
            safety_notes=analysis.safety_notes,
            contraindications=analysis.contraindications,
            closing_message=analysis.closing_message,
            terms_used=analysis.terms_used,
            confidence=analysis.confidence,
            confidence_rationale=analysis.confidence_rationale,
            model=analysis.model,
            prompt_hash=analysis.prompt_hash,
            raw_response=analysis.raw_response,
        )

        return snapped_analysis, result.validations, result.stats


# ── Coercion helpers ────────────────────────────────────────────────


def _str(value: Any, default: str) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return default
    return str(value)


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    s = _str(value, "")
    return s or None


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if v is not None and str(v).strip()]


def _int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _float(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    f = _float(value, float("nan"))
    return f if f == f else None


def _float_clamp(value: Any, lo: float, hi: float, *, default: float) -> float:
    f = _float(value, default)
    return max(lo, min(hi, f))


def _with_end(section: SessionSection, new_end: float) -> SessionSection:
    return SessionSection(
        index=section.index,
        section_type=section.section_type,
        round_index=section.round_index,
        start_time=section.start_time,
        end_time=round(new_end, 3),
        intended_duration=section.intended_duration,
        intended_breath_count=section.intended_breath_count,
        modifiers=section.modifiers,
        narrative_summary=section.narrative_summary,
        quoted_cues=section.quoted_cues,
        confidence=section.confidence,
    )
