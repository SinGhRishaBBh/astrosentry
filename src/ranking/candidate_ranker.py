"""Composite uncertainty-aware candidate prioritisation and ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import load_yaml, resolve_path
from src.evaluation.data_splits import get_feature_columns
from src.models.classifier import SupervisedBaseline
from src.models.isolation_forest import IsolationForestDetector
from src.models.one_class_svm import OneClassSVMDetector
from src.ranking.quality_gate import apply_quality_gate
from src.ranking.uncertainty import compute_normalized_entropy


def _minmax_normalize(values: np.ndarray) -> np.ndarray:
    """Min-max normalize an array to [0, 1], returning 0.5 if constant."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)
    if np.isclose(vmax, vmin):
        return np.full_like(arr, 0.5, dtype=float)
    return np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)


def rank_candidates(
    features_df: pd.DataFrame,
    exp_config_path: str | Path = "configs/experiment.yaml",
    data_config_path: str | Path = "configs/data.yaml",
    save_output: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute composite score S = w_a*A + w_u*U + w_n*N + w_q*Q and compare vs anomaly-only."""
    exp_cfg = load_yaml(exp_config_path)
    data_cfg = load_yaml(data_config_path)
    weights = exp_cfg.get("ranking", {}).get("weights", {})
    w_a = float(weights.get("anomaly", 0.40))
    w_u = float(weights.get("uncertainty", 0.25))
    w_n = float(weights.get("novelty", 0.20))
    w_q = float(weights.get("quality", 0.15))

    gated_df = apply_quality_gate(features_df, config_path=exp_config_path)
    if gated_df.empty:
        return gated_df, {"n_candidates": 0}

    feature_cols = get_feature_columns(gated_df)
    X = gated_df[feature_cols].to_numpy(dtype=float)

    # Anomaly signal A (Isolation Forest)
    if_det = IsolationForestDetector()
    if_det.fit(X)
    raw_anom = if_det.score_samples(X)
    score_a = _minmax_normalize(raw_anom)

    # Novelty signal N (One-Class SVM)
    ocsvm_det = OneClassSVMDetector()
    ocsvm_det.fit(X)
    raw_nov = ocsvm_det.score_samples(X)
    score_n = _minmax_normalize(raw_nov)

    # Uncertainty signal U (Normalized classification entropy from RF)
    rf_clf = SupervisedBaseline(model_type="random_forest")
    rf_clf.fit(X, gated_df["class"].to_numpy())
    probs = rf_clf.predict_proba(X)
    pred_class = rf_clf.predict(X)
    score_u = compute_normalized_entropy(probs)

    # Quality signal Q (from quality control in [0, 1])
    if "quality_score" in gated_df.columns:
        score_q = np.clip(gated_df["quality_score"].fillna(0.5).to_numpy(dtype=float), 0.0, 1.0)
    else:
        score_q = np.full(len(gated_df), 0.5, dtype=float)

    composite_score = w_a * score_a + w_u * score_u + w_n * score_n + w_q * score_q

    ranked = gated_df.copy()
    ranked["anomaly_score"] = score_a
    ranked["uncertainty_score"] = score_u
    ranked["novelty_score"] = score_n
    ranked["quality_signal"] = score_q
    ranked["composite_score"] = composite_score
    ranked["predicted_class"] = pred_class

    ranked["rank_anomaly_only"] = ranked["anomaly_score"].rank(ascending=False, method="min").astype(int)
    ranked["rank_composite"] = ranked["composite_score"].rank(ascending=False, method="min").astype(int)
    ranked = ranked.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # Compare composite ranking vs anomaly-only ranking
    rho, p_val = spearmanr(ranked["composite_score"], ranked["anomaly_score"])
    top_25_comp = set(ranked.nsmallest(min(25, len(ranked)), "rank_composite")["objectId"])
    top_25_anom = set(ranked.nsmallest(min(25, len(ranked)), "rank_anomaly_only")["objectId"])
    mean_q_comp25 = float(ranked.nsmallest(min(25, len(ranked)), "rank_composite")["quality_signal"].mean())
    mean_q_anom25 = float(ranked.nsmallest(min(25, len(ranked)), "rank_anomaly_only")["quality_signal"].mean())

    comparison = {
        "n_candidates_after_gate": len(ranked),
        "weights": {"w_a": w_a, "w_u": w_u, "w_n": w_n, "w_q": w_q},
        "spearman_corr_vs_anomaly_only": float(rho) if np.isfinite(rho) else 0.0,
        "spearman_p_value": float(p_val) if np.isfinite(p_val) else 1.0,
        "top_25_overlap_count": len(top_25_comp & top_25_anom),
        "top_25_mean_quality_composite": mean_q_comp25,
        "top_25_mean_quality_anomaly_only": mean_q_anom25,
    }

    if save_output:
        processed_dir = resolve_path(data_cfg.get("paths", {}).get("processed_dir", "data/processed"))
        processed_dir.mkdir(parents=True, exist_ok=True)
        ranked.to_parquet(processed_dir / "ranked_candidates.parquet", index=False)

    return ranked, comparison
