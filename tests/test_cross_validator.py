"""Cross-validator audits LLM sections against synthetic audio energy."""

from __future__ import annotations

from conftest import example_analysis_json

from cross_validator import CrossValidator
from domain import (
    AudioAnalysis,
    AudioWindowFeature,
    SectionType,
    SessionAnalysis,
    SessionSection,
    ValidationFlag,
    ValidationKind,
)
from llm_analyst import LLMAnalyst
from llm_transport import InMemoryTransport


def _make_audio(duration: float, *, retention_starts: list[tuple[float, float]] = None) -> AudioAnalysis:
    """Synthesize 100ms windows.

    Default: loud + ZCR-bursty (narration-like) energy → classifies as SPEECH.
    Inside retention_starts windows: low RMS + smooth ZCR → BACKGROUND/QUIET.
    """
    window_s = 0.1
    n = int(duration / window_s)
    features: list[AudioWindowFeature] = []
    retention_starts = retention_starts or []

    for i in range(n):
        t = i * window_s
        in_retention = any(start <= t < end for (start, end) in retention_starts)
        if in_retention:
            rms = 0.01
            zcr = 0.04
        else:
            rms = 0.12
            # ZCR burst pattern simulates fricatives in speech.
            zcr = 0.22 if i % 4 == 0 else 0.07
        features.append(AudioWindowFeature(
            window_start=round(t, 4),
            window_end=round(t + window_s, 4),
            rms_energy=rms,
            peak_energy=rms * 1.5,
            zero_crossing_rate=zcr,
            spectral_centroid=1500.0,
            is_silence=(rms < 0.01),
        ))

    return AudioAnalysis(
        duration_seconds=duration,
        sample_rate=16000,
        features=features,
        confidence_score=0.9,
        evidence={},
    )


def _analysis_from_json() -> SessionAnalysis:
    analyst = LLMAnalyst(InMemoryTransport(example_analysis_json()), model_label="test")
    return analyst.analyze("vtt", 397.5)


def test_retention_duration_matches_when_audio_is_quiet():
    analysis = _analysis_from_json()
    # Each retention section in the example has intended_duration=30s.
    # Place a ~30s quiet span inside each section window so the observed
    # longest_quiet_span equals the intended duration.
    audio = _make_audio(
        duration=400.0,
        retention_starts=[(115.0, 145.0), (230.0, 260.0), (335.0, 365.0)],
    )

    validator = CrossValidator()
    validations = validator.validate(analysis, audio)

    retention_checks = [
        v for v in validations if v.check_kind == ValidationKind.RETENTION_DURATION
    ]
    assert len(retention_checks) == 3
    for v in retention_checks:
        assert v.flags == [ValidationFlag.MATCH], (
            f"section {v.section_index}: expected match, got {v.flags}, "
            f"observed={v.observed}"
        )


def test_retention_mismatch_when_audio_is_loud():
    analysis = _analysis_from_json()
    # No quiet windows — full audio is speech-like energy.
    audio = _make_audio(duration=400.0, retention_starts=[])

    validator = CrossValidator()
    validations = validator.validate(analysis, audio)

    retention_checks = [
        v for v in validations if v.check_kind == ValidationKind.RETENTION_DURATION
    ]
    for v in retention_checks:
        assert ValidationFlag.MATCH not in v.flags


def test_recovery_breath_check_runs():
    analysis = _analysis_from_json()
    audio = _make_audio(duration=400.0)
    validator = CrossValidator()
    validations = validator.validate(analysis, audio)

    recovery_checks = [
        v for v in validations
        if v.check_kind == ValidationKind.RECOVERY_BREATH_CYCLE
    ]
    # 3 recovery breaths in the example.
    assert len(recovery_checks) == 3


def test_post_hold_rest_uses_silence_window_check():
    analysis = _analysis_from_json()
    audio = _make_audio(duration=400.0, retention_starts=[(158.0, 165.0), (268.0, 285.0)])
    validator = CrossValidator()
    validations = validator.validate(analysis, audio)

    silence_checks = [
        v for v in validations if v.check_kind == ValidationKind.SILENCE_WINDOW
    ]
    assert silence_checks  # at least one


def test_no_audio_features_produces_no_audio_evidence_flag():
    analysis = _analysis_from_json()
    audio = AudioAnalysis(
        duration_seconds=400.0,
        sample_rate=16000,
        features=[],
        confidence_score=0.0,
        evidence={},
    )
    validator = CrossValidator()
    validations = validator.validate(analysis, audio)
    assert validations == []
