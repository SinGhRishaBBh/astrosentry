"""Unit tests for AstroSentry Part 1 pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.data_splits import (
    assert_zero_object_overlap,
    make_loco_split,
    make_object_stratified_split,
)
from src.preprocessing.cleaning import clean_observations
from src.preprocessing.quality_control import assess_object_quality
from src.preprocessing.validation import validate_and_map_fink_records
from src.ranking.quality_gate import apply_quality_gate
from src.ranking.uncertainty import compute_normalized_entropy


def test_schema_mapping_and_no_zero_imputation() -> None:
    """Verify Fink fields map to internal schema and missing values stay NaN."""
    raw = [
        {
            "i:objectId": "ZTF21aaaaaaa",
            "i:jd": 2460000.5,
            "i:magpsf": 18.5,
            "i:sigmapsf": 0.05,
            "i:fid": 1,
            "i:ra": 150.0,
            "i:dec": 20.0,
            "i:rb": 0.9,
            "v:classification": "SN candidate",
        },
        {
            "i:objectId": "ZTF21aaaaaaa",
            "i:jd": 2460001.5,
            "i:magpsf": None,
            "i:sigmapsf": None,
            "i:fid": 2,
            "i:ra": 150.0,
            "i:dec": 20.0,
            "i:rb": 0.3,
            "v:classification": "SN candidate",
        },
    ]

    df = validate_and_map_fink_records(raw, object_group_map={"ZTF21aaaaaaa": "Supernovae"})
    expected_cols = {"objectId", "mjd", "mag", "magerr", "fid", "band", "ra", "dec", "class", "quality_flags", "source"}
    assert expected_cols.issubset(set(df.columns))
    assert df.loc[0, "mjd"] == pytest.approx(59999.5 + 0.5)  # 2460000.5 - 2400000.5 = 60000.0
    assert df.loc[0, "band"] == "g"
    assert df.loc[1, "band"] == "r"
    # Missing mag/magerr must NOT be zero-filled
    assert pd.isna(df.loc[1, "mag"])
    assert pd.isna(df.loc[1, "magerr"])
    assert "low_rb" in df.loc[1, "quality_flags"]


def test_deduplication_and_missingness_flags() -> None:
    """Verify deduplication on (objectId, mjd, fid) and preservation of missingness flags."""
    df = pd.DataFrame([
        {"objectId": "ZTF1", "mjd": 60000.0, "mag": np.nan, "magerr": np.nan, "fid": 1, "band": "g", "ra": 10.0, "dec": 10.0, "class": "AGN", "quality_flags": "ok", "source": "test"},
        {"objectId": "ZTF1", "mjd": 60000.0, "mag": 19.2, "magerr": 0.08, "fid": 1, "band": "g", "ra": 10.0, "dec": 10.0, "class": "AGN", "quality_flags": "ok", "source": "test"},
        {"objectId": "ZTF1", "mjd": 60001.0, "mag": np.nan, "magerr": 0.1, "fid": 2, "band": "r", "ra": 10.0, "dec": 10.0, "class": "AGN", "quality_flags": "ok", "source": "test"},
    ])
    df["fid"] = df["fid"].astype("Int64")

    cleaned = clean_observations(df)
    assert len(cleaned) == 2
    row_g = cleaned[(cleaned["mjd"] == 60000.0) & (cleaned["fid"] == 1)].iloc[0]
    assert row_g["mag"] == pytest.approx(19.2)
    assert bool(row_g["is_valid_photometry"]) is True

    row_r = cleaned[(cleaned["mjd"] == 60001.0) & (cleaned["fid"] == 2)].iloc[0]
    assert pd.isna(row_r["mag"])
    assert bool(row_r["is_mag_missing"]) is True
    assert bool(row_r["is_valid_photometry"]) is False


def test_quality_tiering() -> None:
    """Verify 4-tier quality control assigns Suitable, Limited, Insufficient, and Invalid."""
    # Suitable: >=20 obs, >=5 in g and >=5 in r, baseline >= 15d, cadence <= 15d
    g_obs = pd.DataFrame({
        "objectId": ["S1"] * 12,
        "mjd": np.linspace(60000.0, 60030.0, 12),
        "mag": np.full(12, 18.0),
        "magerr": np.full(12, 0.05),
        "fid": [1] * 12,
        "band": ["g"] * 12,
        "quality_flags": ["ok"] * 12,
        "is_valid_photometry": [True] * 12,
    })
    r_obs = g_obs.copy()
    r_obs["fid"] = 2
    r_obs["band"] = "r"
    r_obs["mjd"] = r_obs["mjd"] + 0.5
    suitable_df = pd.concat([g_obs, r_obs], ignore_index=True)
    assert assess_object_quality(suitable_df)["quality_tier"] == "Suitable"

    # Limited: 10 obs in 1 band, baseline 10d
    limited_df = suitable_df[suitable_df["band"] == "g"].iloc[:10].copy()
    assert assess_object_quality(limited_df)["quality_tier"] == "Limited"

    # Insufficient: 3 obs
    insuff_df = suitable_df.iloc[:3].copy()
    assert assess_object_quality(insuff_df)["quality_tier"] == "Insufficient"

    # Invalid: 0 valid obs
    invalid_df = suitable_df.iloc[:2].copy()
    invalid_df["is_valid_photometry"] = False
    assert assess_object_quality(invalid_df)["quality_tier"] == "Invalid"


def test_zero_object_leakage_across_splits() -> None:
    """Verify strict objectId isolation in stratified and LOCO splits."""
    classes = ["Supernovae", "Variable Stars", "AGN", "CVs"]
    rows = []
    for i in range(40):
        rows.append({
            "objectId": f"ZTF_{i:03d}",
            "class": classes[i % 4],
            "f1": float(i),
            "f2": float(i * 2),
        })
    df = pd.DataFrame(rows)

    train_s, test_s = make_object_stratified_split(df, test_size=0.25, random_state=42)
    assert_zero_object_overlap(train_s, test_s)
    assert len(set(train_s["objectId"]) & set(test_s["objectId"])) == 0

    train_l, test_l = make_loco_split(df, held_out_class="CVs", in_dist_test_fraction=0.25, random_state=42)
    assert_zero_object_overlap(train_l, test_l)
    assert "CVs" not in set(train_l["class"])
    assert "CVs" in set(test_l["class"])


def test_quality_gate_and_normalized_entropy() -> None:
    """Verify quality gate removes Insufficient/Invalid and entropy is bounded in [0, 1]."""
    df = pd.DataFrame({
        "objectId": ["A", "B", "C", "D"],
        "quality_tier": ["Suitable", "Limited", "Insufficient", "Invalid"],
    })
    gated = apply_quality_gate(df)
    assert set(gated["objectId"]) == {"A", "B"}

    probs = np.array([
        [0.25, 0.25, 0.25, 0.25],  # max uncertainty -> 1.0
        [1.0, 0.0, 0.0, 0.0],      # zero uncertainty -> 0.0
    ])
    ent = compute_normalized_entropy(probs)
    assert ent[0] == pytest.approx(1.0, abs=1e-5)
    assert ent[1] == pytest.approx(0.0, abs=1e-5)
