"""Statistical and variability feature extraction for single-band light curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def compute_band_statistical_features(
    band_df: pd.DataFrame,
    band_name: str,
) -> dict[str, float]:
    """Compute brightness, distribution, and variability features for one filter band."""
    prefix = f"{band_name}_"
    nan_feats = {
        f"{prefix}mean_mag": np.nan,
        f"{prefix}median_mag": np.nan,
        f"{prefix}std_mag": np.nan,
        f"{prefix}skew": np.nan,
        f"{prefix}kurtosis": np.nan,
        f"{prefix}amplitude": np.nan,
        f"{prefix}robust_amplitude": np.nan,
        f"{prefix}mad": np.nan,
        f"{prefix}iqr": np.nan,
        f"{prefix}excess_variance": np.nan,
        f"{prefix}von_neumann_ratio": np.nan,
        f"{prefix}stetson_k": np.nan,
        f"{prefix}median_magerr": np.nan,
    }

    if band_df.empty:
        return nan_feats

    valid = band_df.dropna(subset=["mag", "magerr"]).sort_values("mjd", kind="mergesort")
    mags = valid["mag"].to_numpy(dtype=float)
    errs = valid["magerr"].to_numpy(dtype=float)
    n = len(mags)

    if n == 0:
        return nan_feats

    mean_m = float(np.mean(mags))
    med_m = float(np.median(mags))
    med_err = float(np.median(errs))

    feats = dict(nan_feats)
    feats[f"{prefix}mean_mag"] = mean_m
    feats[f"{prefix}median_mag"] = med_m
    feats[f"{prefix}median_magerr"] = med_err

    if n >= 2:
        std_m = float(np.std(mags, ddof=1))
        feats[f"{prefix}std_mag"] = std_m
        feats[f"{prefix}amplitude"] = float(np.max(mags) - np.min(mags))
        p95, p5 = np.percentile(mags, [95, 5])
        feats[f"{prefix}robust_amplitude"] = float(p95 - p5)
        feats[f"{prefix}mad"] = float(np.median(np.abs(mags - med_m)))
        q75, q25 = np.percentile(mags, [75, 25])
        feats[f"{prefix}iqr"] = float(q75 - q25)

        # Normalized excess variance: (var - mean(err^2)) / mean^2
        var_m = float(np.var(mags, ddof=1))
        mean_err2 = float(np.mean(errs**2))
        if mean_m != 0.0:
            feats[f"{prefix}excess_variance"] = float((var_m - mean_err2) / (mean_m**2))

        # Von Neumann ratio eta = sum((m_{i+1} - m_i)^2) / ((N - 1) * var)
        if var_m > 0.0:
            diffs = np.diff(mags)
            feats[f"{prefix}von_neumann_ratio"] = float(np.sum(diffs**2) / ((n - 1) * var_m))

    if n >= 3:
        feats[f"{prefix}skew"] = float(skew(mags, bias=False))

    if n >= 4:
        feats[f"{prefix}kurtosis"] = float(kurtosis(mags, bias=False))
        # Stetson K (single-band kurtosis-like index)
        w = 1.0 / np.maximum(errs, 1e-4) ** 2
        w_mean = np.sum(w * mags) / np.sum(w)
        delta = np.sqrt(n / (n - 1.0)) * (mags - w_mean) / np.maximum(errs, 1e-4)
        denom = np.sqrt(np.sum(delta**2))
        if denom > 0.0:
            feats[f"{prefix}stetson_k"] = float((1.0 / np.sqrt(n)) * np.sum(np.abs(delta)) / denom)

    return feats


def compute_stetson_j(
    g_df: pd.DataFrame,
    r_df: pd.DataFrame,
    max_dt_days: float = 1.0,
) -> float:
    """Compute cross-band Stetson J index between g and r observations within max_dt_days."""
    if g_df.empty or r_df.empty:
        return np.nan

    g_valid = g_df.dropna(subset=["mjd", "mag", "magerr"]).sort_values("mjd")
    r_valid = r_df.dropna(subset=["mjd", "mag", "magerr"]).sort_values("mjd")
    if len(g_valid) < 3 or len(r_valid) < 3:
        return np.nan

    g_mjd = g_valid["mjd"].to_numpy(dtype=float)
    g_mag = g_valid["mag"].to_numpy(dtype=float)
    g_err = np.maximum(g_valid["magerr"].to_numpy(dtype=float), 1e-4)

    r_mjd = r_valid["mjd"].to_numpy(dtype=float)
    r_mag = r_valid["mag"].to_numpy(dtype=float)
    r_err = np.maximum(r_valid["magerr"].to_numpy(dtype=float), 1e-4)

    g_mean = np.average(g_mag, weights=1.0 / g_err**2)
    r_mean = np.average(r_mag, weights=1.0 / r_err**2)

    products: list[float] = []
    weights: list[float] = []

    for i, t_g in enumerate(g_mjd):
        idx = int(np.argmin(np.abs(r_mjd - t_g)))
        dt = abs(r_mjd[idx] - t_g)
        if dt <= max_dt_days:
            dg = (g_mag[i] - g_mean) / g_err[i]
            dr = (r_mag[idx] - r_mean) / r_err[idx]
            p_k = dg * dr
            products.append(np.sign(p_k) * np.sqrt(abs(p_k)))
            weights.append(1.0)

    if len(products) < 2:
        return np.nan

    return float(np.sum(products) / np.sum(weights))
