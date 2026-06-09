"""LLMAnalyst parses LLM responses into SessionAnalysis with normalized sections."""

from __future__ import annotations

from conftest import example_analysis_json

from llm_analyst import AnalystError, LLMAnalyst
from llm_transport import InMemoryTransport
from domain import SectionType


def test_analyst_parses_full_example():
    transport = InMemoryTransport(example_analysis_json(), model_label="test-model")
    analyst = LLMAnalyst(transport, model_label="test-model")

    result = analyst.analyze("WEBVTT\n\n00:00:00.000 --> 00:06:37.000\nfake", 397.5)

    assert result.technique_family == "wim_hof_style"
    assert result.intended_rounds == 3
    assert len(result.sections) == 19
    assert result.model == "test-model"
    assert result.prompt_hash  # populated

    section_types = {s.section_type for s in result.sections}
    assert SectionType.ROUND_RETENTION in section_types
    assert SectionType.ROUND_ACTIVE in section_types
    assert SectionType.CLOSING in section_types

    # Round 1 retention has the explicit 30s narrator-stated duration.
    r1_ret = next(s for s in result.sections
                  if s.section_type == SectionType.ROUND_RETENTION and s.round_index == 1)
    assert r1_ret.intended_duration == 30.0


def test_sections_are_normalized_to_be_gap_free():
    raw = example_analysis_json()
    # Introduce a gap on purpose.
    raw["sections"][3]["start_time"] = 115.0  # was 110.6
    raw["sections"][2]["end_time"] = 108.0    # was 110.6

    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze("vtt", 397.5)

    # No gaps after normalization.
    for prev, nxt in zip(result.sections, result.sections[1:]):
        assert prev.end_time == nxt.start_time, (
            f"gap between sections {prev.index} and {nxt.index}: "
            f"{prev.end_time} != {nxt.start_time}"
        )


def test_final_section_extends_to_duration():
    raw = example_analysis_json()
    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze("vtt", 400.0)

    assert result.sections[-1].end_time >= 400.0


def test_missing_sections_raises():
    transport = InMemoryTransport({"technique_family": "other"})
    analyst = LLMAnalyst(transport, model_label="test")
    try:
        analyst.analyze("vtt", 100.0)
        assert False, "should have raised"
    except AnalystError:
        pass


def test_invalid_section_type_falls_back_to_intro():
    raw = example_analysis_json()
    raw["sections"][0]["section_type"] = "weird_thing"
    transport = InMemoryTransport(raw)
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze("vtt", 397.5)

    assert result.sections[0].section_type == SectionType.INTRO


def test_terms_are_parsed():
    transport = InMemoryTransport(example_analysis_json())
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze("vtt", 397.5)

    term_names = [t.term for t in result.terms_used]
    assert "active breath" in term_names
    assert "breath retention" in term_names


def test_round_pattern_is_parsed():
    transport = InMemoryTransport(example_analysis_json())
    analyst = LLMAnalyst(transport, model_label="test")
    result = analyst.analyze("vtt", 397.5)

    assert len(result.intended_round_pattern) == 5
    bottom_hold = next(p for p in result.intended_round_pattern if p.phase == "bottom_hold")
    assert bottom_hold.duration_seconds == 30.0
