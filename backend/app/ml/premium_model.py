"""Premium prediction model utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class PremiumModelTrainer:
    """Train and use a premium estimation model with synthetic data."""

    def __init__(self) -> None:
        self.model = None
        self.feature_columns = [
            "age",
            "sex",
            "bmi",
            "children",
            "smoker",
            "region",
        ]

    def build_synthetic_dataset(self, n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)

        sex_choices = ["female", "male"]
        region_choices = ["northeast", "northwest", "southeast", "southwest"]

        df = pd.DataFrame(
            {
                "age": rng.integers(18, 65, size=n_samples),
                "sex": rng.choice(sex_choices, size=n_samples),
                "bmi": np.round(rng.uniform(15.0, 53.0, size=n_samples), 2),
                "children": rng.integers(0, 6, size=n_samples),
                "smoker": rng.choice([True, False], size=n_samples, p=[0.2, 0.8]),
                "region": rng.choice(region_choices, size=n_samples),
            }
        )

        base = 120.0
        df["charges"] = (
            base
            + df["age"] * 9.5
            + df["bmi"] * 11.5
            + df["children"] * 42.0
            + np.where(df["smoker"], 3000.0, 0.0)
            + np.where(df["sex"] == "male", 180.0, 0.0)
            + df["region"].map({
                "northeast": 220.0,
                "northwest": 180.0,
                "southeast": 260.0,
                "southwest": 140.0,
            })
            + rng.normal(0, 260, size=n_samples)
        )

        df["charges"] = np.maximum(df["charges"].values, 500.0)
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
                ("regressor", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)),
            ]
        )
        self.model.fit(X, y)
        return self.model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        X = self._preprocess(X)
        return self.model.predict(X)
