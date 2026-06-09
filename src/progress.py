from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ProgressTracker:
    """Track per-clip processing status in a JSON file."""

    def __init__(self, progress_path: str | Path) -> None:
        self._path = Path(progress_path)
        self._data: dict[str, dict[str, Any]] = {}
        if self._path.exists():
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw

    def should_skip(self, basename: str, pair_hash: str, *, force: bool = False) -> bool:
        if force:
            return False
        entry = self._data.get(basename)
        if entry is None:
            return False
        return entry.get("status") == "parsed" and entry.get("pair_hash") == pair_hash

    def set_status(self, basename: str, pair_hash: str, status: str, **extra: Any) -> None:
        entry: dict[str, Any] = {"pair_hash": pair_hash, "status": status}
        entry.update(extra)
        self._data[basename] = entry

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self._data.values():
            status = entry.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
        return counts
