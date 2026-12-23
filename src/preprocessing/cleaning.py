"""Data cleaning, deduplication, and missingness preservation."""

from __future__ import annotations

import pandas as pd

from src.config import load_yaml


def clean_observations(
    df: pd.DataFrame,
    config_path: str = "configs/data.yaml",
) -> pd.DataFrame:
    """Clean mapped observations: deduplicate on (objectId, mjd, fid) and preserve missingness flags.

    Never fills missing photometry or errors with zeros.
    """
    if df.empty:
        out = df.copy()
        for col in ["is_mag_missing", "is_magerr_missing", "is_valid_photometry"]:
            out[col] = pd.Series(dtype=bool)
        return out

    cfg = load_yaml(config_path)
    qc_cfg = cfg.get("quality_control", {})
    min_mag = float(qc_cfg.get("min_valid_mag", 5.0))
    max_mag = float(qc_cfg.get("max_valid_mag", 25.0))
    max_magerr = float(qc_cfg.get("max_magerr_threshold", 1.0))

    cleaned = df.copy()

    # Drop rows missing primary key identifiers (objectId, mjd, fid)
    cleaned = cleaned.dropna(subset=["objectId", "mjd", "fid"]).copy()

    # Preserve explicit missingness flags before any filtering
    cleaned["is_mag_missing"] = cleaned["mag"].isna()
    cleaned["is_magerr_missing"] = cleaned["magerr"].isna()

    # Sort deterministically and deduplicate on (objectId, mjd, fid)
    # Prefer rows with valid (non-missing) mag and magerr when duplicates exist
    cleaned["_completeness"] = (~cleaned["is_mag_missing"]).astype(int) + (~cleaned["is_magerr_missing"]).astype(int)
    cleaned = cleaned.sort_values(
        by=["objectId", "mjd", "fid", "_completeness"],
        ascending=[True, True, True, False],
        kind="mergesort",
    )
    cleaned = cleaned.drop_duplicates(subset=["objectId", "mjd", "fid"], keep="first")
    cleaned = cleaned.drop(columns=["_completeness"])

    # Flag valid photometry without mutating or zero-filling missing values
    valid_mag = (~cleaned["is_mag_missing"]) & (cleaned["mag"] >= min_mag) & (cleaned["mag"] <= max_mag)
    valid_err = (~cleaned["is_magerr_missing"]) & (cleaned["magerr"] > 0.0) & (cleaned["magerr"] <= max_magerr)
    cleaned["is_valid_photometry"] = valid_mag & valid_err

    cleaned = cleaned.reset_index(drop=True)
    return cleaned
