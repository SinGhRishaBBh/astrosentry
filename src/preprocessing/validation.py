"""Schema validation and mapping from raw Fink records to AstroSentry internal schema."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import load_yaml

INTERNAL_COLUMNS = [
    "objectId",
    "mjd",
    "mag",
    "magerr",
    "fid",
    "band",
    "ra",
    "dec",
    "class",
    "fink_class",
    "quality_flags",
    "source",
]


def _extract_quality_flag(row: dict[str, Any]) -> str:
    """Build a human-readable quality flag string from Fink alert metadata."""
    flags: list[str] = []
    rb = row.get("i:rb")
    drb = row.get("i:drb")
    nbad = row.get("i:nbad")
    isdiffpos = row.get("i:isdiffpos")

    if rb is not None and pd.notna(rb) and float(rb) < 0.5:
        flags.append("low_rb")
    if drb is not None and pd.notna(drb) and float(drb) < 0.5:
        flags.append("low_drb")
    if nbad is not None and pd.notna(nbad) and int(nbad) > 0:
        flags.append("nbad_gt_0")
    if isdiffpos in ("f", "0", 0, False):
        flags.append("neg_diff")

    return "|".join(flags) if flags else "ok"


def validate_and_map_fink_records(
    raw_records: list[dict[str, Any]],
    object_group_map: dict[str, str] | None = None,
    source_name: str = "Fink ZTF API",
    config_path: str = "configs/data.yaml",
) -> pd.DataFrame:
    """Map raw Fink API JSON records to the internal AstroSentry schema.

    Missing values are strictly preserved as NaN/NA and never silently filled with zeros.
    """
    cfg = load_yaml(config_path)
    band_map_raw = cfg.get("ztf", {}).get("bands", {1: "g", 2: "r"})
    band_map = {int(k): str(v) for k, v in band_map_raw.items()}

    if not raw_records:
        return pd.DataFrame(columns=INTERNAL_COLUMNS)

    mapped_rows: list[dict[str, Any]] = []
    for row in raw_records:
        oid = row.get("i:objectId") or row.get("objectId")
        jd = row.get("i:jd")
        mjd = row.get("mjd")
        if mjd is None and jd is not None and pd.notna(jd):
            mjd = float(jd) - 2400000.5

        fid_raw = row.get("i:fid") if "i:fid" in row else row.get("fid")
        fid_val = int(fid_raw) if fid_raw is not None and pd.notna(fid_raw) else pd.NA
        band_val = band_map.get(int(fid_val), None) if pd.notna(fid_val) else None

        mag_raw = row.get("i:magpsf") if "i:magpsf" in row else row.get("mag")
        magerr_raw = row.get("i:sigmapsf") if "i:sigmapsf" in row else row.get("magerr")
        ra_raw = row.get("i:ra") if "i:ra" in row else row.get("ra")
        dec_raw = row.get("i:dec") if "i:dec" in row else row.get("dec")

        fink_cls = row.get("v:classification") or row.get("fink_class")
        if object_group_map and oid in object_group_map:
            target_cls = object_group_map[oid]
        else:
            target_cls = row.get("class") or fink_cls

        q_flags = row.get("quality_flags") if "quality_flags" in row else _extract_quality_flag(row)

        mapped_rows.append(
            {
                "objectId": str(oid) if oid is not None else None,
                "mjd": float(mjd) if mjd is not None and pd.notna(mjd) else np.nan,
                "mag": float(mag_raw) if mag_raw is not None and pd.notna(mag_raw) else np.nan,
                "magerr": float(magerr_raw) if magerr_raw is not None and pd.notna(magerr_raw) else np.nan,
                "fid": fid_val,
                "band": band_val,
                "ra": float(ra_raw) if ra_raw is not None and pd.notna(ra_raw) else np.nan,
                "dec": float(dec_raw) if dec_raw is not None and pd.notna(dec_raw) else np.nan,
                "class": str(target_cls) if target_cls is not None else None,
                "fink_class": str(fink_cls) if fink_cls is not None else None,
                "quality_flags": q_flags,
                "source": source_name,
            }
        )

    df = pd.DataFrame(mapped_rows, columns=INTERNAL_COLUMNS)
    df["fid"] = df["fid"].astype("Int64")
    return df
