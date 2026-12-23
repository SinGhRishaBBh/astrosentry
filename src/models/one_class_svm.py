"""Unsupervised One-Class SVM anomaly detector."""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.config import load_yaml


class OneClassSVMDetector:
    """One-Class SVM wrapped with training-fold-only imputation and scaling."""

    def __init__(self, config_path: str = "configs/model.yaml") -> None:
        cfg = load_yaml(config_path)
        params = dict(cfg.get("anomaly_detectors", {}).get("one_class_svm", {}))

        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("detector", OneClassSVM(**params)),
        ])

    def fit(self, X: np.ndarray) -> "OneClassSVMDetector":
        """Fit imputer, scaler, and One-Class SVM on training fold."""
        self.pipeline.fit(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores where higher values indicate stronger anomalies."""
        return -self.pipeline.decision_function(X)
