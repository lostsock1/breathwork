"""Rhythm analyzer aggregates SessionAnalysis + AudioCycle into per-round metrics."""

from __future__ import annotations

from conftest import example_analysis_json

from domain import AudioCycle, AudioPhase, SessionAnalysis
from llm_analyst import LLMAnalyst
from llm_transport import InMemoryTransport
from rhythm import RhythmAnalyzer


def _example_analysis() -> SessionAnalysis:
    return LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="test").analyze(
        "vtt", 397.5
    )


def _fake_cycles(round_starts_ends: list[tuple[int, float, float, int]]) -> list[AudioCycle]:
    """round_starts_ends: list of (round_index, start, end, inhale_count)."""
    cycles: list[AudioCycle] = []
    for round_index, start, end, inhale_count in round_starts_ends:
        phases = []
        step = (end - start) / max(inhale_count, 1) / 2
        t = start
        for _ in range(inhale_count):
            phases.append(AudioPhase(
                phase="inhale", start_time=t, end_time=t + step,
                mean_energy=0.05, mean_zcr=0.1, spectral_centroid=500.0,
                energy_direction="rising",
            ))
            t += step
            phases.append(AudioPhase(
                phase="exhale", start_time=t, end_time=t + step,
                mean_energy=0.04, mean_zcr=0.1, spectral_centroid=400.0,
                energy_direction="falling",
            ))
            t += step
        cycles.append(AudioCycle(
            round_index=round_index, phases=phases,
            total_duration=end - start, tempo_bpm=60.0 * inhale_count / (end - start),
            confidence=0.9, evidence={},
        ))
    return cycles


def test_rhythm_round_rhythms_match_three_rounds():
    analysis = _example_analysis()
    cycles = _fake_cycles([
        (0, 58.96, 110.6, 30),
        (1, 180.0, 230.0, 28),
        (2, 300.0, 335.0, 32),
    ])

    result = RhythmAnalyzer().analyze(session_id=1, analysis=analysis, cycles=cycles)

    assert result.session_metrics.round_count == 3
    assert len(result.round_rhythms) == 3
    assert result.round_rhythms[0].breath_count_observed == 30
    assert result.round_rhythms[0].active_bpm > 0


def test_rhythm_empty_sections_returns_empty():
    from domain import SessionAnalysis
    empty = SessionAnalysis(
        technique_family="other", technique_name="", canonical_notation="",
        intent="other", intended_rounds=0, intended_round_pattern=[],
        sections=[], posture_cues=[], safety_notes=[], contraindications=[],
        closing_message="", terms_used=[], confidence=0.0,
        confidence_rationale="", model="m", prompt_hash="h", raw_response="{}",
    )
    result = RhythmAnalyzer().analyze(session_id=1, analysis=empty, cycles=[])
    assert result.session_metrics.round_count == 0
    assert result.evidence.get("reason") == "no_sections"


def test_rhythm_section_breakdown_covers_section_types():
    analysis = _example_analysis()
    cycles = _fake_cycles([(0, 58.96, 110.6, 30)])
    result = RhythmAnalyzer().analyze(session_id=1, analysis=analysis, cycles=cycles)

    assert "round_active" in result.section_breakdown
    assert "round_retention" in result.section_breakdown
    assert result.section_breakdown["round_active"]["count"] == 3
