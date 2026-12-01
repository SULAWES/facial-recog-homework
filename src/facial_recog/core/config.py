from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and fail early on malformed top-level content."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    return value


def project_path(value: str | Path, project_root: str | Path | None = None) -> Path:
    """Resolve a project-relative path without depending on the caller's cwd."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    return (root / path).resolve()
