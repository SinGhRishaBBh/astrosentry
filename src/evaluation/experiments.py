"""4-fold Leave-One-Class-Out (LOCO) and supervised baseline experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import load_yaml, resolve_path
from src.evaluation.data_splits import (
    assert_zero_object_overlap,
    get_feature_columns,
    make_loco_split,
    make_object_stratified_split,
)
from src.evaluation.metrics import compute_anomaly_metrics, multiclass_brier_score
from src.models.classifier import SupervisedBaseline
from src.models.isolation_forest import IsolationForestDetector
from src.models.one_class_svm import OneClassSVMDetector


def run_supervised_separability(
    features_df: pd.DataFrame,
    config_path: str | Path = "configs/experiment.yaml",
) -> dict[str, Any]:
    """Run supervised Random Forest & XGBoost on a strict objectId-stratified split."""
    exp_cfg = load_yaml(config_path)
    eval_cfg = exp_cfg.get("evaluation", {})
    seed = int(exp_cfg.get("random_seed", 42))
    test_size = float(eval_cfg.get("test_size_supervised", 0.2))

    feature_cols = get_feature_columns(features_df)
    train_df, test_df = make_object_stratified_split(features_df, test_size=test_size, random_state=seed)
    assert_zero_object_overlap(train_df, test_df)

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["class"].to_numpy()
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["class"].to_numpy()

    results: dict[str, Any] = {
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_features": len(feature_cols),
        "models": {},
    }

    for model_name in ("random_forest", "xgboost"):
        clf = SupervisedBaseline(model_type=model_name)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)
        y_test_idx = clf.label_encoder.transform(y_test)

        results["models"][model_name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average="macro")),
            "brier_score": multiclass_brier_score(y_test_idx, probs),
        }

    return results


def run_loco_experiments(
    features_df: pd.DataFrame,
    exp_config_path: str | Path = "configs/experiment.yaml",
    data_config_path: str | Path = "configs/data.yaml",
    save_results: bool = True,
) -> dict[str, Any]:
    """Run 4-fold Leave-One-Class-Out (LOCO) anomaly detection benchmark."""
    exp_cfg = load_yaml(exp_config_path)
    data_cfg = load_yaml(data_config_path)
    eval_cfg = exp_cfg.get("evaluation", {})
    seed = int(exp_cfg.get("random_seed", 42))
    loco_classes = eval_cfg.get("loco_classes", ["Supernovae", "Variable Stars", "AGN", "CVs"])
    top_ks = eval_cfg.get("top_k_values", [10, 25, 50, 100])

    feature_cols = get_feature_columns(features_df)
    supervised_summary = run_supervised_separability(features_df, config_path=exp_config_path)

    fold_results: list[dict[str, Any]] = []
    available_classes = set(features_df["class"].dropna().unique())

    for held_out in loco_classes:
        if held_out not in available_classes:
            continue

        train_df, test_df = make_loco_split(
            features_df,
            held_out_class=held_out,
            in_dist_test_fraction=0.2,
            random_state=seed,
        )
        assert_zero_object_overlap(train_df, test_df)

        X_train = train_df[feature_cols].to_numpy(dtype=float)
        X_test = test_df[feature_cols].to_numpy(dtype=float)
        y_test_anom = (test_df["class"] == held_out).astype(int).to_numpy()

        # 1. Isolation Forest
        if_det = IsolationForestDetector()
        if_det.fit(X_train)
        if_scores = if_det.score_samples(X_test)
        if_metrics = compute_anomaly_metrics(y_test_anom, if_scores, top_k_values=top_ks)

        # 2. One-Class SVM
        ocsvm_det = OneClassSVMDetector()
        ocsvm_det.fit(X_train)
        ocsvm_scores = ocsvm_det.score_samples(X_test)
        ocsvm_metrics = compute_anomaly_metrics(y_test_anom, ocsvm_scores, top_k_values=top_ks)

        # 3. Supervised Classifier Entropy (1 - max_prob as OOD proxy)
        rf_clf = SupervisedBaseline(model_type="random_forest")
        rf_clf.fit(X_train, train_df["class"].to_numpy())
        rf_probs = rf_clf.predict_proba(X_test)
        eps = 1e-12
        clipped = np.clip(rf_probs, eps, 1.0)
        rf_entropy = -np.sum(clipped * np.log(clipped), axis=1) / np.log(max(2, rf_probs.shape[1]))
        rf_ent_metrics = compute_anomaly_metrics(y_test_anom, rf_entropy, top_k_values=top_ks)

        fold_results.append(
            {
                "held_out_class": held_out,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "n_test_anomalies": int(np.sum(y_test_anom == 1)),
                "isolation_forest": if_metrics,
                "one_class_svm": ocsvm_metrics,
                "rf_entropy_ood": rf_ent_metrics,
            }
        )

    summary = {
        "supervised_separability": supervised_summary,
        "loco_folds": fold_results,
    }

    if save_results:
        reports_dir = resolve_path(data_cfg.get("paths", {}).get("reports_dir", "reports"))
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = reports_dir / "baseline_results.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary
