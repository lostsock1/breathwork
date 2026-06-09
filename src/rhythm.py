"""Rhythm analysis driven by SessionAnalysis + AudioCycle.

Produces per-phase, per-round, and per-section metrics. Inputs are:
  - SessionAnalysis (LLM-asserted structure)
  - AudioCycle[] (audio-detected cycles, used for observed counts/durations)

Sections are the source of truth for round boundaries. Audio cycles are
intersected with each round's active window to compute observed BPM and
breath counts.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from domain import (
    AudioCycle,
    PhaseRhythm,
    RhythmAnalysis,
    RoundRhythm,
    SectionType,
    SessionAnalysis,
    SessionRhythmMetrics,
    SessionSection,
)


class RhythmAnalyzer:
    def analyze(
        self,
        session_id: int,
        analysis: SessionAnalysis,
        cycles: list[AudioCycle],
    ) -> RhythmAnalysis:
        if not analysis.sections:
            return _empty_analysis(session_id)

        phase_rhythms = self._phase_rhythms(analysis, cycles)
        round_rhythms = self._round_rhythms(analysis, cycles)
        metrics = self._session_metrics(analysis, round_rhythms)
        section_breakdown = self._section_breakdown(analysis, cycles)

        confidence = self._confidence(analysis, round_rhythms)

        return RhythmAnalysis(
            session_id=session_id,
            phase_rhythms=phase_rhythms,
            round_rhythms=round_rhythms,
            session_metrics=metrics,
            section_breakdown=section_breakdown,
            confidence_score=round(confidence, 3),
            evidence={
                "section_count": len(analysis.sections),
                "cycle_count": len(cycles),
                "rounds_observed": len(round_rhythms),
            },
        )

    # ── Phase-level ─────────────────────────────────────────────────

    def _phase_rhythms(
        self, analysis: SessionAnalysis, cycles: list[AudioCycle]
    ) -> list[PhaseRhythm]:
        """Aggregate intended vs observed per phase across the session."""
        intended_by_phase: dict[str, list[float]] = defaultdict(list)
        for spec in analysis.intended_round_pattern:
            if spec.duration_seconds is not None:
                intended_by_phase[spec.phase].append(spec.duration_seconds)

        observed_by_phase: dict[str, list[float]] = defaultdict(list)
        for c in cycles:
            for p in c.phases:
                observed_by_phase[p.phase].append(p.end_time - p.start_time)

        # Sections contribute observed durations for narrated phases.
        for s in analysis.sections:
            phase = _section_to_phase(s.section_type)
            if phase:
                observed_by_phase[phase].append(s.duration_seconds)

        out: list[PhaseRhythm] = []
        all_phases = set(intended_by_phase) | set(observed_by_phase)
        for phase in sorted(all_phases):
            intended = (
                sum(intended_by_phase[phase]) / len(intended_by_phase[phase])
                if intended_by_phase.get(phase)
                else 0.0
            )
            observed = (
                sum(observed_by_phase[phase]) / len(observed_by_phase[phase])
                if observed_by_phase.get(phase)
                else 0.0
            )
            out.append(PhaseRhythm(
                phase=phase,
                intended_duration=round(intended, 3),
                actual_duration=round(observed, 3),
            ))
        return out

    # ── Round-level ─────────────────────────────────────────────────

    def _round_rhythms(
        self, analysis: SessionAnalysis, cycles: list[AudioCycle]
    ) -> list[RoundRhythm]:
        rounds: dict[int, dict[str, Any]] = {}
        for s in analysis.sections:
            if s.round_index is None:
                continue
            rounds.setdefault(s.round_index, {
                "active": 0.0, "retention": 0.0, "recovery": 0.0,
                "intended_breaths": None, "active_start": None, "active_end": None,
            })

            if s.section_type in (SectionType.ROUND_ACTIVE, SectionType.ROUND_ACTIVE_DOUBLE):
                rounds[s.round_index]["active"] += s.duration_seconds
                if s.intended_breath_count is not None:
                    rounds[s.round_index]["intended_breaths"] = (
                        (rounds[s.round_index]["intended_breaths"] or 0)
                        + s.intended_breath_count
                    )
                if rounds[s.round_index]["active_start"] is None:
                    rounds[s.round_index]["active_start"] = s.start_time
                rounds[s.round_index]["active_end"] = s.end_time

            elif s.section_type == SectionType.ROUND_RETENTION:
                rounds[s.round_index]["retention"] += s.duration_seconds
            elif s.section_type in (
                SectionType.ROUND_RECOVERY_BREATH,
                SectionType.POST_HOLD_REST,
            ):
                rounds[s.round_index]["recovery"] += s.duration_seconds

        out: list[RoundRhythm] = []
        for ri in sorted(rounds.keys()):
            r = rounds[ri]
            observed = _count_inhales_in(
                cycles, r.get("active_start"), r.get("active_end")
            )
            active_dur = float(r["active"])
            bpm = (observed / active_dur * 60.0) if active_dur > 0 else 0.0
            out.append(RoundRhythm(
                round_index=ri,
                active_duration=round(active_dur, 3),
                retention_duration=round(r["retention"], 3),
                recovery_duration=round(r["recovery"], 3),
                breath_count_observed=observed,
                breath_count_intended=r["intended_breaths"],
                active_bpm=round(bpm, 2),
            ))
        return out

    # ── Session-level ──────────────────────────────────────────────

    def _session_metrics(
        self, analysis: SessionAnalysis, round_rhythms: list[RoundRhythm]
    ) -> SessionRhythmMetrics:
        round_durations = [
            r.active_duration + r.retention_duration + r.recovery_duration
            for r in round_rhythms
        ]
        round_count = len(round_rhythms)

        if round_durations:
            mean = sum(round_durations) / len(round_durations)
            consistency = (
                (sum((d - mean) ** 2 for d in round_durations) / len(round_durations)) ** 0.5
                / mean * 100
                if mean > 0 else 0.0
            )
            acceleration = _detect_acceleration(round_durations)
        else:
            consistency = 0.0
            acceleration = "steady"

        total_observed_inhales = sum(r.breath_count_observed for r in round_rhythms)
        total_active = sum(r.active_duration for r in round_rhythms)
        overall_bpm = (
            (total_observed_inhales / total_active * 60.0) if total_active > 0 else 0.0
        )

        phase_ratio = _phase_ratio(analysis)
        intended_total = sum(
            (spec.duration_seconds or 0.0) for spec in analysis.intended_round_pattern
        ) * max(analysis.intended_rounds, 1)
        actual_total = sum(round_durations)

        return SessionRhythmMetrics(
            overall_bpm=round(overall_bpm, 2),
            round_count=round_count,
            round_durations=[round(d, 3) for d in round_durations],
            round_consistency=round(consistency, 2),
            acceleration=acceleration,
            phase_ratio=phase_ratio,
            intended_total_duration=round(intended_total, 3),
            actual_total_duration=round(actual_total, 3),
        )

    # ── Per-section breakdown ──────────────────────────────────────

    def _section_breakdown(
        self, analysis: SessionAnalysis, cycles: list[AudioCycle]
    ) -> dict[str, Any]:
        by_type: dict[str, list[SessionSection]] = defaultdict(list)
        for s in analysis.sections:
            by_type[s.section_type].append(s)

        breakdown: dict[str, Any] = {}
        for stype, secs in by_type.items():
            total = sum(s.duration_seconds for s in secs)
            inhales = sum(
                _count_inhales_in(cycles, s.start_time, s.end_time) for s in secs
            )
            avg = total / len(secs) if secs else 0.0
            breakdown[stype] = {
                "count": len(secs),
                "total_duration_s": round(total, 3),
                "avg_duration_s": round(avg, 3),
                "detected_inhales": inhales,
            }
        return breakdown

    def _confidence(
        self, analysis: SessionAnalysis, round_rhythms: list[RoundRhythm]
    ) -> float:
        if not round_rhythms:
            return 0.2
        base = 0.5
        base += 0.1 * min(len(round_rhythms), 3)
        base += 0.1 * (analysis.confidence)
        return min(0.95, base)


# ── helpers ─────────────────────────────────────────────────────────


_SECTION_PHASE = {
    SectionType.ROUND_RETENTION: "bottom_hold",
    SectionType.ROUND_EXHALE: "exhale",
    SectionType.ROUND_RECOVERY_BREATH: "recovery_breath",
    SectionType.POST_HOLD_REST: "rest",
    SectionType.ROUND_ACTIVE: "active_breathing",
    SectionType.ROUND_ACTIVE_DOUBLE: "active_breathing_double",
}


def _section_to_phase(section_type: str) -> str | None:
    return _SECTION_PHASE.get(section_type)


def _count_inhales_in(
    cycles: list[AudioCycle], start: float | None, end: float | None
) -> int:
    if start is None or end is None:
        return 0
    count = 0
    for c in cycles:
        for p in c.phases:
            if p.phase == "inhale" and start <= p.start_time < end:
                count += 1
    return count


def _detect_acceleration(durations: list[float]) -> str:
    if len(durations) < 2:
        return "steady"
    diffs = [durations[i + 1] - durations[i] for i in range(len(durations) - 1)]
    if all(d < -0.3 for d in diffs):
        return "accelerating"
    if all(d > 0.3 for d in diffs):
        return "decelerating"
    if all(abs(d) <= 0.5 for d in diffs):
        return "steady"
    return "variable"


def _phase_ratio(analysis: SessionAnalysis) -> str:
    parts: list[str] = []
    for spec in analysis.intended_round_pattern:
        if spec.duration_seconds is not None:
            parts.append(str(int(spec.duration_seconds)))
        elif spec.breath_count is not None:
            parts.append(f"~{spec.breath_count}")
    return ":".join(parts)


def _empty_analysis(session_id: int) -> RhythmAnalysis:
    return RhythmAnalysis(
        session_id=session_id,
        phase_rhythms=[],
        round_rhythms=[],
        session_metrics=SessionRhythmMetrics(
            overall_bpm=0.0,
            round_count=0,
            round_durations=[],
            round_consistency=0.0,
            acceleration="steady",
            phase_ratio="",
            intended_total_duration=0.0,
            actual_total_duration=0.0,
        ),
        section_breakdown={},
        confidence_score=0.1,
        evidence={"reason": "no_sections"},
    )
