"""Normalised classification entropy uncertainty estimator."""

from __future__ import annotations

import numpy as np


def compute_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute normalised Shannon entropy H = -sum(p * log(p)) / log(C) in [0, 1]."""
    probs_arr = np.asarray(probs, dtype=float)
    if probs_arr.ndim != 2 or probs_arr.shape[0] == 0:
        return np.array([], dtype=float)

    n_classes = probs_arr.shape[1]
    if n_classes <= 1:
        return np.zeros(probs_arr.shape[0], dtype=float)

    eps = 1e-12
    clipped = np.clip(probs_arr, eps, 1.0)
    clipped = clipped / np.sum(clipped, axis=1, keepdims=True)
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    norm_entropy = entropy / np.log(float(n_classes))
    return np.clip(norm_entropy, 0.0, 1.0)
