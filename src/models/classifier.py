"""Supervised reference classifiers (Random Forest and XGBoost) for feature separability."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import load_yaml


class SupervisedBaseline:
    """Wrapper around scikit-learn Pipeline with median imputation + classifier."""

    def __init__(self, model_type: str = "random_forest", config_path: str = "configs/model.yaml") -> None:
        cfg = load_yaml(config_path)
        clf_cfg = cfg.get("classifiers", {})
        seed = int(cfg.get("random_seed", 42))
        self.model_type = model_type
        self.label_encoder = LabelEncoder()

        if model_type == "random_forest":
            params = dict(clf_cfg.get("random_forest", {}))
            params.setdefault("random_state", seed)
            estimator: Any = RandomForestClassifier(**params)
        elif model_type == "xgboost":
            params = dict(clf_cfg.get("xgboost", {}))
            params.setdefault("random_state", seed)
            estimator = XGBClassifier(**params)
        else:
            raise ValueError(f"Unsupported classifier type: {model_type}")

        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SupervisedBaseline":
        """Fit imputer, scaler, and classifier strictly on training data."""
        y_enc = self.label_encoder.fit_transform(y)
        self.pipeline.fit(X, y_enc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        y_enc = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.pipeline.predict_proba(X)

    @property
    def classes_(self) -> np.ndarray:
        return self.label_encoder.classes_
