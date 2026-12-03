"""Premium prediction model trainer combining Random Forest and XGBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.preprocessing import build_feature_preprocessor, prepare_health_dataframe


class PremiumModelTrainer:
    """Train and use an ensemble (Random Forest + XGBoost) premium estimation pipeline."""

    def __init__(self) -> None:
        self.model: dict[str, Any] | None = None
        self.metrics: dict[str, Any] = {}

    def build_synthetic_dataset(self, n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
        return generate_health_insurance_dataset(n_samples=n_samples, seed=seed)

    def _preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = X.copy()
        if "assessed_risk_score" not in X_copy.columns:
            # Derive stage risk feature if caller did not inject RiskService output directly
            X_norm = prepare_health_dataframe(X_copy, include_stage_features=False)
            X_copy["assessed_risk_score"] = compute_clinical_risk_index(X_norm)
        if "cohort_id" not in X_copy.columns:
            risk = pd.to_numeric(X_copy["assessed_risk_score"], errors="coerce").fillna(0.25)
            X_copy["cohort_id"] = np.clip((risk * 5).astype(int), 0, 4)
        return prepare_health_dataframe(X_copy, include_stage_features=True)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        X_clean = self._preprocess(X)
        y_arr = pd.Series(y).astype(float)

        X_train, X_val, y_train, y_val = train_test_split(X_clean, y_arr, test_size=0.2, random_state=42)

        preprocessor = build_feature_preprocessor(include_stage_features=True)
        X_train_t = preprocessor.fit_transform(X_train)
        X_val_t = preprocessor.transform(X_val)

        rf_model = RandomForestRegressor(n_estimators=150, max_depth=16, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_t, y_train)

        xgb_model = XGBRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
        )
        xgb_model.fit(X_train_t, y_train)

        rf_val = rf_model.predict(X_val_t)
        xgb_val = xgb_model.predict(X_val_t)
        ens_val = 0.40 * rf_val + 0.60 * xgb_val

        def _reg_metrics(preds: np.ndarray) -> dict[str, float]:
            return {
                "rmse": round(float(root_mean_squared_error(y_val, preds)), 2),
                "mae": round(float(mean_absolute_error(y_val, preds)), 2),
                "r2": round(float(r2_score(y_val, preds)), 4),
            }

        residual_std = float(np.std(y_val - ens_val))
        self.metrics = {
            "random_forest": _reg_metrics(rf_val),
            "xgboost": _reg_metrics(xgb_val),
            "ensemble": _reg_metrics(ens_val),
            "residual_std": round(residual_std, 2),
        }

        # Refit on full data
        X_full_t = preprocessor.fit_transform(X_clean)
        rf_model.fit(X_full_t, y_arr)
        xgb_model.fit(X_full_t, y_arr)

        feature_names = list(preprocessor.get_feature_names_out())
        self.model = {
            "version": "2.0",
            "preprocessor": preprocessor,
            "rf_model": rf_model,
            "xgb_model": xgb_model,
            "feature_names": feature_names,
            "metrics": self.metrics,
        }
        return self.model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        X_clean = self._preprocess(X)
        if isinstance(self.model, dict):
            X_t = self.model["preprocessor"].transform(X_clean)
            rf_p = self.model["rf_model"].predict(X_t)
            xgb_p = self.model["xgb_model"].predict(X_t)
            return np.maximum(500.0, 0.40 * rf_p + 0.60 * xgb_p)
        return self.model.predict(X_clean)

    def predict_detailed(self, X: pd.DataFrame) -> list[dict[str, Any]]:
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        X_clean = self._preprocess(X)
        X_t = self.model["preprocessor"].transform(X_clean)
        rf_p = self.model["rf_model"].predict(X_t)
        xgb_p = self.model["xgb_model"].predict(X_t)
        ens_p = np.maximum(500.0, 0.40 * rf_p + 0.60 * xgb_p)
        res_std = float(self.model.get("metrics", {}).get("residual_std", 350.0))

        outputs: list[dict[str, Any]] = []
        for idx in range(len(X_clean)):
            rf_val = round(float(max(500.0, rf_p[idx])), 2)
            xgb_val = round(float(max(500.0, xgb_p[idx])), 2)
            base_val = round(float(ens_p[idx]), 2)
            spread = abs(rf_val - xgb_val)
            half_width = max(250.0, 1.28 * res_std + 0.5 * spread)
            outputs.append(
                {
                    "rf_estimate": rf_val,
                    "xgb_estimate": xgb_val,
                    "base_ensemble_estimate": base_val,
                    "confidence_interval": {
                        "low": round(max(500.0, base_val - half_width), 2),
                        "high": round(base_val + half_width, 2),
                    },
                    "metrics": self.model.get("metrics", {}),
                }
            )
        return outputs
