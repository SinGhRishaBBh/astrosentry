"""Light-curve grouping per object and filter band (g, r)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import load_yaml


def build_lightcurves(
    df: pd.DataFrame,
    config_path: str = "configs/data.yaml",
    valid_only: bool = True,
) -> dict[str, dict[str, Any]]:
    """Group cleaned observations per objectId and filter band (g, r)."""
    cfg = load_yaml(config_path)
    bands_cfg = cfg.get("ztf", {}).get("bands", {1: "g", 2: "r"})
    band_names = list(bands_cfg.values())

    work = df.copy()
    if valid_only and "is_valid_photometry" in work.columns:
        work = work[work["is_valid_photometry"]].copy()

    lightcurves: dict[str, dict[str, Any]] = {}
    if work.empty:
        return lightcurves

    for oid, obj_df in work.groupby("objectId", sort=False):
        obj_sorted = obj_df.sort_values("mjd", kind="mergesort")
        band_tables: dict[str, pd.DataFrame] = {}
        for bname in band_names:
            bdf = obj_sorted[obj_sorted["band"] == bname].reset_index(drop=True)
            band_tables[bname] = bdf

        lightcurves[str(oid)] = {
            "objectId": str(oid),
            "class": obj_sorted["class"].dropna().iloc[0] if not obj_sorted["class"].dropna().empty else None,
            "fink_class": obj_sorted["fink_class"].dropna().iloc[0] if "fink_class" in obj_sorted and not obj_sorted["fink_class"].dropna().empty else None,
            "ra": float(obj_sorted["ra"].dropna().median()) if not obj_sorted["ra"].dropna().empty else None,
            "dec": float(obj_sorted["dec"].dropna().median()) if not obj_sorted["dec"].dropna().empty else None,
            "bands": band_tables,
            "all_obs": obj_sorted.reset_index(drop=True),
        }

    return lightcurves
