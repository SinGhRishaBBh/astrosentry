"""Unsupervised Isolation Forest anomaly detector."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_yaml


class IsolationForestDetector:
    """Isolation Forest wrapped with training-fold-only imputation and scaling."""

    def __init__(self, config_path: str = "configs/model.yaml") -> None:
        cfg = load_yaml(config_path)
        params = dict(cfg.get("anomaly_detectors", {}).get("isolation_forest", {}))
        params.setdefault("random_state", int(cfg.get("random_seed", 42)))

        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("detector", IsolationForest(**params)),
        ])

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """Fit imputer, scaler, and Isolation Forest on training fold."""
        self.pipeline.fit(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores where higher values indicate stronger anomalies."""
        return -self.pipeline.decision_function(X)
