"""Quality gate filtering out Insufficient and Invalid objects before ranking."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_yaml


def apply_quality_gate(
    df: pd.DataFrame,
    config_path: str | Path = "configs/experiment.yaml",
) -> pd.DataFrame:
    """Retain only objects whose quality_tier is in allowed_quality_tiers (Suitable, Limited)."""
    if df.empty or "quality_tier" not in df.columns:
        return df.copy()

    cfg = load_yaml(config_path)
    allowed = cfg.get("ranking", {}).get("allowed_quality_tiers", ["Suitable", "Limited"])
    return df[df["quality_tier"].isin(allowed)].reset_index(drop=True)
