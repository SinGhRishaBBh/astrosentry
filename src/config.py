"""Portable configuration loader for AstroSentry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Project root is the parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(relative_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file relative to the project root."""
    path = Path(relative_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load data, model, and experiment configurations."""
    return {
        "data": load_yaml("configs/data.yaml"),
        "model": load_yaml("configs/model.yaml"),
        "experiment": load_yaml("configs/experiment.yaml"),
    }
