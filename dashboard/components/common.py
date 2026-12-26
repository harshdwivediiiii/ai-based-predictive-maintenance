"""Small, dependency-light helpers shared by dashboard pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    """Read a JSON artifact, returning ``None`` when it is not available."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def existing_figures(figures_dir: Path, names: list[str]) -> list[Path]:
    """Return only requested figures that exist on disk."""
    return [figures_dir / name for name in names if (figures_dir / name).exists()]


def project_root() -> Path:
    """Resolve the repository root from this module's location."""
    return Path(__file__).resolve().parents[2]
