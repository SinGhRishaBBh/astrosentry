"""Evaluation metrics: Precision@K, Recall@K, AUPRC, AUROC, FPR, and Brier score."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Compute Precision@K for binary anomaly labels (1 = anomaly, 0 = normal)."""
    if len(y_true) == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y_true))
    order = np.argsort(y_score)[::-1][:k_eff]
    return float(np.mean(y_true[order] == 1))


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Compute Recall@K for binary anomaly labels."""
    total_pos = int(np.sum(y_true == 1))
    if total_pos == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y_true))
    order = np.argsort(y_score)[::-1][:k_eff]
    return float(np.sum(y_true[order] == 1) / total_pos)


def false_positive_rate_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Compute False Positive Rate among the top-K ranked candidates."""
    total_neg = int(np.sum(y_true == 0))
    if total_neg == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y_true))
    order = np.argsort(y_score)[::-1][:k_eff]
    fp = int(np.sum(y_true[order] == 0))
    return float(fp / total_neg)


def compute_anomaly_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    top_k_values: list[int] | None = None,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, Precision@K, Recall@K, and FPR@K."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    top_ks = top_k_values or [10, 25, 50, 100]

    has_both = len(np.unique(y_true_arr)) == 2
    auroc = float(roc_auc_score(y_true_arr, y_score_arr)) if has_both else float("nan")
    auprc = float(average_precision_score(y_true_arr, y_score_arr)) if has_both else float("nan")

    metrics: dict[str, Any] = {
        "auroc": auroc,
        "auprc": auprc,
        "n_total": int(len(y_true_arr)),
        "n_anomalies": int(np.sum(y_true_arr == 1)),
    }

    for k in top_ks:
        metrics[f"precision_at_{k}"] = precision_at_k(y_true_arr, y_score_arr, k)
        metrics[f"recall_at_{k}"] = recall_at_k(y_true_arr, y_score_arr, k)
        metrics[f"fpr_at_{k}"] = false_positive_rate_at_k(y_true_arr, y_score_arr, k)

    return metrics


def multiclass_brier_score(y_true_idx: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute multiclass Brier score: mean over samples of sum_c (p_c - y_c)^2."""
    n_samples, n_classes = y_proba.shape
    if n_samples == 0:
        return float("nan")
    one_hot = np.eye(n_classes)[y_true_idx]
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def binary_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary Brier score."""
    return float(brier_score_loss(y_true, y_prob))
