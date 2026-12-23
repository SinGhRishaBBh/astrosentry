"""4-tier light-curve quality control (Suitable, Limited, Insufficient, Invalid)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import load_yaml


QUALITY_TIERS = ("Suitable", "Limited", "Insufficient", "Invalid")


def _band_stats(band_df: pd.DataFrame) -> dict[str, float]:
    """Compute observation count, baseline, and median cadence for a single band."""
    n_obs = len(band_df)
    if n_obs == 0:
        return {"n_obs": 0, "baseline_days": 0.0, "median_cadence_days": np.nan}
    mjds = np.sort(band_df["mjd"].dropna().to_numpy(dtype=float))
    if len(mjds) < 2:
        return {"n_obs": len(mjds), "baseline_days": 0.0, "median_cadence_days": np.nan}
    diffs = np.diff(mjds)
    pos_diffs = diffs[diffs > 0]
    med_cadence = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.0
    return {
        "n_obs": len(mjds),
        "baseline_days": float(mjds[-1] - mjds[0]),
        "median_cadence_days": med_cadence,
    }


def assess_object_quality(
    obj_df: pd.DataFrame,
    config_path: str = "configs/data.yaml",
) -> dict[str, Any]:
    """Assign a 4-tier quality label and normalized quality score to one object's observations."""
    cfg = load_yaml(config_path)
    qc_cfg = cfg.get("quality_control", {})
    suit = qc_cfg.get("suitable", {})
    lim = qc_cfg.get("limited", {})
    insuf = qc_cfg.get("insufficient", {})
    bands = list(cfg.get("ztf", {}).get("bands", {1: "g", 2: "r"}).values())

    if obj_df.empty:
        return {
            "quality_tier": "Invalid",
            "quality_score": 0.0,
            "total_valid_obs": 0,
            "n_obs_g": 0,
            "n_obs_r": 0,
            "baseline_days": 0.0,
            "median_cadence_days": np.nan,
            "bands_covered": 0,
            "flagged_fraction": 1.0,
        }

    valid_df = obj_df[obj_df["is_valid_photometry"]] if "is_valid_photometry" in obj_df.columns else obj_df
    total_valid = len(valid_df)

    if total_valid == 0:
        return {
            "quality_tier": "Invalid",
            "quality_score": 0.0,
            "total_valid_obs": 0,
            "n_obs_g": 0,
            "n_obs_r": 0,
            "baseline_days": 0.0,
            "median_cadence_days": np.nan,
            "bands_covered": 0,
            "flagged_fraction": 1.0,
        }

    mjds = np.sort(valid_df["mjd"].dropna().to_numpy(dtype=float))
    baseline = float(mjds[-1] - mjds[0]) if len(mjds) >= 2 else 0.0
    diffs = np.diff(mjds) if len(mjds) >= 2 else np.array([])
    pos_diffs = diffs[diffs > 0]
    median_cadence = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else np.nan

    band_counts = {}
    for b in bands:
        bdf = valid_df[valid_df["band"] == b]
        band_counts[b] = _band_stats(bdf)["n_obs"]

    n_g = band_counts.get("g", 0)
    n_r = band_counts.get("r", 0)
    bands_covered = sum(1 for c in band_counts.values() if c >= int(lim.get("min_obs_per_band", 2)))

    if "quality_flags" in valid_df.columns:
        flagged_frac = float((valid_df["quality_flags"] != "ok").mean())
    else:
        flagged_frac = 0.0

    # Tier assignment
    suit_min_obs = int(suit.get("min_total_obs", 20))
    suit_min_per_band = int(suit.get("min_obs_per_band", 5))
    suit_min_base = float(suit.get("min_baseline_days", 15.0))
    suit_max_cad = float(suit.get("max_median_cadence_days", 15.0))
    suit_min_bands = int(suit.get("min_bands_covered", 2))

    lim_min_obs = int(lim.get("min_total_obs", 8))
    lim_min_base = float(lim.get("min_baseline_days", 3.0))
    lim_min_bands = int(lim.get("min_bands_covered", 1))

    insuf_min_obs = int(insuf.get("min_total_obs", 2))

    bands_meeting_suit = sum(1 for c in band_counts.values() if c >= suit_min_per_band)
    cadence_ok = bool(not np.isnan(median_cadence) and median_cadence <= suit_max_cad)

    if (
        total_valid >= suit_min_obs
        and bands_meeting_suit >= suit_min_bands
        and baseline >= suit_min_base
        and cadence_ok
        and flagged_frac < 0.5
    ):
        tier = "Suitable"
    elif (
        total_valid >= lim_min_obs
        and bands_covered >= lim_min_bands
        and baseline >= lim_min_base
        and flagged_frac < 0.8
    ):
        tier = "Limited"
    elif total_valid >= insuf_min_obs:
        tier = "Insufficient"
    else:
        tier = "Invalid"

    # Normalized quality score in [0, 1]
    obs_score = min(1.0, total_valid / max(1, suit_min_obs))
    base_score = min(1.0, baseline / max(1.0, suit_min_base))
    band_score = min(1.0, bands_covered / max(1, len(bands)))
    clean_score = max(0.0, 1.0 - flagged_frac)
    quality_score = float(np.clip(0.35 * obs_score + 0.25 * base_score + 0.20 * band_score + 0.20 * clean_score, 0.0, 1.0))

    return {
        "quality_tier": tier,
        "quality_score": quality_score,
        "total_valid_obs": total_valid,
        "n_obs_g": n_g,
        "n_obs_r": n_r,
        "baseline_days": baseline,
        "median_cadence_days": median_cadence,
        "bands_covered": bands_covered,
        "flagged_fraction": flagged_frac,
    }


def evaluate_quality_table(
    df: pd.DataFrame,
    config_path: str = "configs/data.yaml",
) -> pd.DataFrame:
    """Compute quality control summary table for every objectId in cleaned observations."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "objectId",
                "class",
                "fink_class",
                "quality_tier",
                "quality_score",
                "total_valid_obs",
                "n_obs_g",
                "n_obs_r",
                "baseline_days",
                "median_cadence_days",
                "bands_covered",
                "flagged_fraction",
            ]
        )

    records: list[dict[str, Any]] = []
    for oid, obj_df in df.groupby("objectId", sort=False):
        qc = assess_object_quality(obj_df, config_path=config_path)
        cls_series = obj_df["class"].dropna()
        fink_series = obj_df["fink_class"].dropna() if "fink_class" in obj_df.columns else pd.Series(dtype=str)
        records.append(
            {
                "objectId": str(oid),
                "class": cls_series.iloc[0] if not cls_series.empty else None,
                "fink_class": fink_series.iloc[0] if not fink_series.empty else None,
                **qc,
            }
        )

    return pd.DataFrame(records)
