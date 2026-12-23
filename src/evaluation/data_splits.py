"""Strict objectId-level data splitting with zero train/test leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

META_COLUMNS = {
    "objectId",
    "class",
    "fink_class",
    "ra",
    "dec",
    "quality_tier",
}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric feature column names excluding metadata and identifiers."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in META_COLUMNS]


def assert_zero_object_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Verify strictly zero objectId overlap between train and test DataFrames."""
    train_ids = set(train_df["objectId"].astype(str))
    test_ids = set(test_df["objectId"].astype(str))
    overlap = train_ids & test_ids
    if overlap:
        raise AssertionError(f"Data leakage detected: {len(overlap)} overlapping objectIds.")


def make_object_stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly by unique objectId, stratified by class."""
    obj_table = df[["objectId", "class"]].drop_duplicates(subset=["objectId"]).reset_index(drop=True)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(obj_table, obj_table["class"]))

    train_ids = set(obj_table.iloc[train_idx]["objectId"].astype(str))
    test_ids = set(obj_table.iloc[test_idx]["objectId"].astype(str))

    train_df = df[df["objectId"].astype(str).isin(train_ids)].reset_index(drop=True)
    test_df = df[df["objectId"].astype(str).isin(test_ids)].reset_index(drop=True)
    assert_zero_object_overlap(train_df, test_df)
    return train_df, test_df


def make_loco_split(
    df: pd.DataFrame,
    held_out_class: str,
    in_dist_test_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a Leave-One-Class-Out (LOCO) split with zero objectId overlap.

    - Held-out class objects go exclusively into test (label=1 for anomaly).
    - Remaining classes are split by objectId: (1 - in_dist_test_fraction) to train,
      and in_dist_test_fraction to test (label=0 for in-distribution).
    """
    is_held_out = df["class"] == held_out_class
    held_out_df = df[is_held_out].copy()
    in_dist_df = df[~is_held_out].copy()

    if in_dist_df["class"].nunique() >= 2 and len(in_dist_df) >= 10:
        in_train, in_test = make_object_stratified_split(
            in_dist_df,
            test_size=in_dist_test_fraction,
            random_state=random_state,
        )
    else:
        n_test = max(1, int(len(in_dist_df) * in_dist_test_fraction))
        in_test = in_dist_df.iloc[:n_test].copy()
        in_train = in_dist_df.iloc[n_test:].copy()

    test_df = pd.concat([in_test, held_out_df], ignore_index=True)
    assert_zero_object_overlap(in_train, test_df)
    return in_train.reset_index(drop=True), test_df.reset_index(drop=True)
