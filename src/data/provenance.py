"""Provenance logging for AstroSentry data acquisition."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import load_yaml, resolve_path


def log_provenance(
    event_name: str,
    endpoint: str,
    params: dict[str, Any],
    object_count: int,
    observation_count: int,
    source: str = "Fink ZTF REST API",
    extra: dict[str, Any] | None = None,
    metadata_dir: str | Path | None = None,
) -> Path:
    """Append a provenance record to data/metadata/provenance.jsonl."""
    if metadata_dir is None:
        cfg = load_yaml("configs/data.yaml")
        metadata_dir = cfg.get("paths", {}).get("metadata_dir", "data/metadata")

    out_dir = resolve_path(metadata_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "provenance.jsonl"

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": event_name,
        "source": source,
        "endpoint": endpoint,
        "query_params": params,
        "object_count": int(object_count),
        "observation_count": int(observation_count),
        "extra": extra or {},
    }

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")

    return log_path


def write_metadata_summary(
    filename: str,
    payload: dict[str, Any],
    metadata_dir: str | Path | None = None,
) -> Path:
    """Write a structured JSON metadata file into data/metadata/."""
    if metadata_dir is None:
        cfg = load_yaml("configs/data.yaml")
        metadata_dir = cfg.get("paths", {}).get("metadata_dir", "data/metadata")

    out_dir = resolve_path(metadata_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    return out_path
