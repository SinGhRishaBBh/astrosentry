"""End-to-end feature extraction pipeline for Suitable and Limited light curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_yaml, resolve_path
from src.features.statistical_features import compute_band_statistical_features, compute_stetson_j
from src.features.temporal_features import compute_band_temporal_features
from src.preprocessing.lightcurve_builder import build_lightcurves


def extract_features_table(
    cleaned_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    config_path: str | Path = "configs/data.yaml",
    allowed_tiers: tuple[str, ...] = ("Suitable", "Limited"),
    save_output: bool = True,
) -> pd.DataFrame:
    """Compute per-band (g, r) and cross-band features for Suitable and Limited objects."""
    cfg = load_yaml(config_path)
    bands = list(cfg.get("ztf", {}).get("bands", {1: "g", 2: "r"}).values())

    eligible_qc = quality_df[quality_df["quality_tier"].isin(allowed_tiers)].copy()
    eligible_ids = set(eligible_qc["objectId"].astype(str))

    sub_obs = cleaned_df[cleaned_df["objectId"].astype(str).isin(eligible_ids)].copy()
    lightcurves = build_lightcurves(sub_obs, config_path=str(config_path), valid_only=True)

    qc_lookup = eligible_qc.set_index("objectId").to_dict(orient="index")
    rows: list[dict[str, Any]] = []

    for oid, lc in lightcurves.items():
        qc_info = qc_lookup.get(oid, {})
        feat_row: dict[str, Any] = {
            "objectId": oid,
            "class": lc.get("class"),
            "fink_class": lc.get("fink_class"),
            "ra": lc.get("ra"),
            "dec": lc.get("dec"),
            "quality_tier": qc_info.get("quality_tier"),
            "quality_score": qc_info.get("quality_score", np.nan),
            "total_valid_obs": qc_info.get("total_valid_obs", 0),
            "overall_baseline_days": qc_info.get("baseline_days", 0.0),
            "overall_median_cadence_days": qc_info.get("median_cadence_days", np.nan),
        }

        band_tables = lc.get("bands", {})
        for bname in bands:
            bdf = band_tables.get(bname, pd.DataFrame())
            feat_row.update(compute_band_statistical_features(bdf, bname))
            feat_row.update(compute_band_temporal_features(bdf, bname))

        # Cross-band color and Stetson J when both g and r exist
        g_df = band_tables.get("g", pd.DataFrame())
        r_df = band_tables.get("r", pd.DataFrame())
        g_med = feat_row.get("g_median_mag", np.nan)
        r_med = feat_row.get("r_median_mag", np.nan)
        feat_row["g_minus_r_median"] = float(g_med - r_med) if pd.notna(g_med) and pd.notna(r_med) else np.nan
        feat_row["stetson_j"] = compute_stetson_j(g_df, r_df)

        rows.append(feat_row)

    features_df = pd.DataFrame(rows)

    if save_output and not features_df.empty:
        processed_dir = resolve_path(cfg.get("paths", {}).get("processed_dir", "data/processed"))
        processed_dir.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(processed_dir / "features.parquet", index=False)

    return features_df
