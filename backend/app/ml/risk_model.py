"""Risk classification model utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class RiskModelTrainer:
    """Train and use a risk classification model with synthetic data."""

    def __init__(self) -> None:
        self.model = None

    def build_synthetic_dataset(self, n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)

        sex_choices = ["female", "male"]
        region_choices = ["northeast", "northwest", "southeast", "southwest"]

        df = pd.DataFrame(
            {
                "age": rng.integers(18, 70, size=n_samples),
                "sex": rng.choice(sex_choices, size=n_samples),
                "bmi": np.round(rng.uniform(15.0, 55.0, size=n_samples), 2),
                "children": rng.integers(0, 6, size=n_samples),
                "smoker": rng.choice([True, False], size=n_samples, p=[0.25, 0.75]),
                "region": rng.choice(region_choices, size=n_samples),
            }
        )

        risk_score = (
            df["age"] / 100.0 * 0.45
            + df["bmi"] / 60.0 * 0.25
            + df["children"] / 6.0 * 0.10
            + np.where(df["smoker"], 0.25, 0.05)
            + np.where(df["sex"] == "male", 0.05, 0.0)
        )
        df["risk_label"] = (risk_score > 0.42).astype(int)
        return df

    def _preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["smoker"] = X["smoker"].astype(bool)
        if "sex" in X.columns:
            X["sex"] = X["sex"].astype(str).str.lower()
        if "region" in X.columns:
            X["region"] = X["region"].astype(str).str.lower()
        return X

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X = self._preprocess(X)
        categorical_features = [col for col in X.columns if X[col].dtype == "object" or col in {"sex", "region"}]
        numeric_features = [col for col in X.columns if col not in categorical_features]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", numeric_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ]
        )

        self.model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(n_estimators=150, random_state=42)),
            ]
        )
        self.model.fit(X, y)
        return self.model

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        X = self._preprocess(X)
        preds = self.model.predict(X)
        return pd.Series(preds, index=X.index, dtype=int)
