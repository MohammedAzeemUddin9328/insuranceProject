"""Risk classification model trainer combining Random Forest and XGBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.preprocessing import build_feature_preprocessor, prepare_health_dataframe


def classify_risk_tier(score: float) -> str:
    if score < 0.25:
        return "Low"
    if score < 0.50:
        return "Moderate"
    if score < 0.75:
        return "High"
    return "Very High"


def extract_clinical_flags(row: pd.Series | dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if bool(row.get("smoker", False)):
        flags.append("Active tobacco smoking")
    if float(row.get("bmi", 25.0)) >= 30.0:
        flags.append("Obesity (BMI >= 30)")
    elif float(row.get("bmi", 25.0)) >= 25.0:
        flags.append("Overweight (BMI 25-29.9)")
    if float(row.get("systolic_bp", 120.0)) >= 140.0 or float(row.get("diastolic_bp", 80.0)) >= 90.0:
        flags.append("Stage 2 Hypertension Range (BP >= 140/90)")
    elif float(row.get("systolic_bp", 120.0)) >= 130.0 or float(row.get("diastolic_bp", 80.0)) >= 80.0:
        flags.append("Elevated / Stage 1 BP")
    if float(row.get("hba1c", 5.4)) >= 6.5 or float(row.get("fasting_glucose", 95.0)) >= 126.0:
        flags.append("Diabetic Glycemic Range (HbA1c >= 6.5% or Glucose >= 126)")
    elif float(row.get("hba1c", 5.4)) >= 5.7 or float(row.get("fasting_glucose", 95.0)) >= 100.0:
        flags.append("Prediabetic Glycemic Range")
    if float(row.get("cholesterol", 185.0)) >= 240.0:
        flags.append("High Total Cholesterol (>= 240 mg/dL)")
    if float(row.get("triglycerides", 130.0)) >= 200.0:
        flags.append("High Triglycerides (>= 200 mg/dL)")
    if str(row.get("physical_activity_level", "moderate")).lower() == "sedentary":
        flags.append("Sedentary Lifestyle")
    if str(row.get("alcohol_use", "none")).lower() == "heavy":
        flags.append("Heavy Alcohol Consumption")
    if int(row.get("chronic_conditions", 0)) > 0:
        flags.append(f"{int(row.get('chronic_conditions', 0))} Chronic Condition(s)")
    return flags


class RiskModelTrainer:
    """Train and run an ensemble (Random Forest + XGBoost) risk classifier."""

    def __init__(self) -> None:
        self.model: dict[str, Any] | None = None
        self.metrics: dict[str, Any] = {}

    def build_synthetic_dataset(self, n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
        return generate_health_insurance_dataset(n_samples=n_samples, seed=seed)

    def _preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        return prepare_health_dataframe(X, include_stage_features=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        X_clean = self._preprocess(X)
        y_arr = pd.Series(y).astype(int)

        X_train, X_val, y_train, y_val = train_test_split(
            X_clean, y_arr, test_size=0.2, random_state=42, stratify=y_arr if y_arr.nunique() > 1 else None
        )

        preprocessor = build_feature_preprocessor(include_stage_features=False)
        X_train_t = preprocessor.fit_transform(X_train)
        X_val_t = preprocessor.transform(X_val)

        rf_model = RandomForestClassifier(n_estimators=160, max_depth=12, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_t, y_train)

        xgb_model = XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        xgb_model.fit(X_train_t, y_train)

        rf_prob = rf_model.predict_proba(X_val_t)[:, 1]
        xgb_prob = xgb_model.predict_proba(X_val_t)[:, 1]
        ens_prob = 0.45 * rf_prob + 0.55 * xgb_prob

        def _cls_metrics(probs: np.ndarray) -> dict[str, float]:
            preds = (probs >= 0.5).astype(int)
            auc = float(roc_auc_score(y_val, probs)) if y_val.nunique() > 1 else 0.5
            return {
                "accuracy": round(float(accuracy_score(y_val, preds)), 4),
                "f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
                "roc_auc": round(auc, 4),
            }

        self.metrics = {
            "random_forest": _cls_metrics(rf_prob),
            "xgboost": _cls_metrics(xgb_prob),
            "ensemble": _cls_metrics(ens_prob),
        }

        # Refit on full dataset for production artifact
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

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Risk model has not been trained yet.")
        X_clean = self._preprocess(X)
        if isinstance(self.model, dict):
            X_t = self.model["preprocessor"].transform(X_clean)
            rf_p = self.model["rf_model"].predict_proba(X_t)
            xgb_p = self.model["xgb_model"].predict_proba(X_t)
            return 0.45 * rf_p + 0.55 * xgb_p
        return self.model.predict_proba(X_clean)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        probs = self.predict_proba(X)[:, 1]
        preds = (probs >= 0.5).astype(int)
        return pd.Series(preds, index=X.index, dtype=int)

    def predict_detailed(self, X: pd.DataFrame) -> list[dict[str, Any]]:
        if self.model is None:
            raise ValueError("Risk model has not been trained yet.")
        X_clean = self._preprocess(X)
        X_t = self.model["preprocessor"].transform(X_clean)
        rf_probs = self.model["rf_model"].predict_proba(X_t)[:, 1]
        xgb_probs = self.model["xgb_model"].predict_proba(X_t)[:, 1]
        ens_probs = 0.45 * rf_probs + 0.55 * xgb_probs
        clinical_idx = compute_clinical_risk_index(X_clean)

        results: list[dict[str, Any]] = []
        for idx, (_, row) in enumerate(X_clean.iterrows()):
            score = float(np.clip(0.55 * ens_probs[idx] + 0.45 * clinical_idx[idx], 0.02, 0.98))
            results.append(
                {
                    "risk_score": round(score, 4),
                    "rf_risk_score": round(float(rf_probs[idx]), 4),
                    "xgb_risk_score": round(float(xgb_probs[idx]), 4),
                    "risk_tier": classify_risk_tier(score),
                    "clinical_flags": extract_clinical_flags(row),
                    "metrics": self.model.get("metrics", {}),
                }
            )
        return results
