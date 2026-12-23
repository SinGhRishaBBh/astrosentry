"""Temporal and coverage feature extraction for single-band light curves."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_band_temporal_features(
    band_df: pd.DataFrame,
    band_name: str,
) -> dict[str, float]:
    """Compute observation count, baseline duration, median cadence, and max time gap."""
    prefix = f"{band_name}_"
    if band_df.empty:
        return {
            f"{prefix}n_obs": 0.0,
            f"{prefix}baseline_days": 0.0,
            f"{prefix}median_cadence_days": np.nan,
            f"{prefix}max_time_gap_days": np.nan,
        }

    mjds = np.sort(band_df["mjd"].dropna().to_numpy(dtype=float))
    n_obs = float(len(mjds))
    if len(mjds) < 2:
        return {
            f"{prefix}n_obs": n_obs,
            f"{prefix}baseline_days": 0.0,
            f"{prefix}median_cadence_days": np.nan,
            f"{prefix}max_time_gap_days": np.nan,
        }

    diffs = np.diff(mjds)
    pos_diffs = diffs[diffs > 0]
    med_cad = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.0
    max_gap = float(np.max(diffs))

    return {
        f"{prefix}n_obs": n_obs,
        f"{prefix}baseline_days": float(mjds[-1] - mjds[0]),
        f"{prefix}median_cadence_days": med_cad,
        f"{prefix}max_time_gap_days": max_gap,
    }
