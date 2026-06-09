from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from domain import FilePair, MissingPair, sha256_file


@dataclass(frozen=True)
class PairScanResult:
    pairs: list[FilePair]
    missing: list[MissingPair]


# Suffix appended by transcription tools (e.g. Spokenly):
#   _transcript_2026-06-08_1212
_TRANSCRIPT_SUFFIX_RE = re.compile(r"_transcript_\d{4}-\d{2}-\d{2}_\d+")


def _normalize_vtt_stem(stem: str) -> str:
    """Strip transcription tool suffixes from a VTT stem so it can
    match the corresponding MP3 stem."""
    return _TRANSCRIPT_SUFFIX_RE.sub("", stem)


class PairScanner:
    """Scan a clips directory for .mp3/.vtt basename pairs.

    Matches MP3 stems to VTT stems exactly, or by stripping common
    transcription-tool suffixes (e.g. ``_transcript_2026-06-08_1212``).
    """

    def __init__(self, clips_dir: Path) -> None:
        self._dir = clips_dir

    def scan(self) -> PairScanResult:
        audio_files: dict[str, Path] = {}
        vtt_files: dict[str, Path] = {}

        for path in sorted(self._dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() == ".mp3":
                audio_files[path.stem] = path
            elif path.suffix.lower() == ".vtt":
                vtt_files[path.stem] = path

        # Build a mapping from normalized VTT stem -> original stem
        vtt_by_normalized: dict[str, str] = {}
        for stem in vtt_files:
            norm = _normalize_vtt_stem(stem)
            if norm != stem:
                vtt_by_normalized[norm] = stem

        matched_vtt_stems: set[str] = set()

        pairs: list[FilePair] = []

        # Exact matches first
        for name in sorted(audio_files):
            audio = audio_files[name]
            vtt = vtt_files.get(name)
            if vtt:
                pairs.append(
                    FilePair(
                        basename=name,
                        audio_path=audio,
                        vtt_path=vtt,
                        audio_hash=sha256_file(audio),
                        vtt_hash=sha256_file(vtt),
                    )
                )
                matched_vtt_stems.add(name)

        # Fuzzy matches: MP3 stem == normalized VTT stem
        for name in sorted(audio_files):
            if name in {p.basename for p in pairs}:
                continue
            audio = audio_files[name]
            vtt_stem = vtt_by_normalized.get(name)
            if vtt_stem and vtt_stem not in matched_vtt_stems:
                vtt = vtt_files[vtt_stem]
                pairs.append(
                    FilePair(
                        basename=name,
                        audio_path=audio,
                        vtt_path=vtt,
                        audio_hash=sha256_file(audio),
                        vtt_hash=sha256_file(vtt),
                    )
                )
                matched_vtt_stems.add(vtt_stem)

        # Collect unmatched
        matched_audio = {p.basename for p in pairs}
        all_basenames = sorted(set(audio_files) | set(vtt_files))
        missing: list[MissingPair] = []
        for name in all_basenames:
            if name in matched_audio or name in matched_vtt_stems:
                continue
            missing.append(
                MissingPair(
                    basename=name,
                    audio_path=audio_files.get(name),
                    vtt_path=vtt_files.get(name),
                )
            )

        return PairScanResult(pairs=pairs, missing=missing)
