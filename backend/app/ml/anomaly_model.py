"""Clinical anomaly and outlier detection model using Isolation Forest."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.data.dataset import generate_health_insurance_dataset
from app.ml.preprocessing import prepare_health_dataframe

ANOMALY_FEATURES: list[str] = [
    "age",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose",
    "hba1c",
    "cholesterol",
    "triglycerides",
    "chronic_conditions",
    "pulse_pressure",
    "metabolic_load",
]


class HealthAnomalyDetector:
    """Detect atypical clinical biomarker profiles or extreme underwriting outliers."""

    def __init__(self, contamination: float = 0.05) -> None:
        self.contamination = contamination
        self.artifact: dict[str, Any] | None = None

    def build_synthetic_dataset(self, n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
        return generate_health_insurance_dataset(n_samples=n_samples, seed=seed)

    def fit(self, df: pd.DataFrame) -> dict[str, Any]:
        X_clean = prepare_health_dataframe(df, include_stage_features=False)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean[ANOMALY_FEATURES].astype(float))

        iso = IsolationForest(
            n_estimators=150,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        iso.fit(X_scaled)

        self.artifact = {
            "version": "2.0",
            "scaler": scaler,
            "model": iso,
        }
        return self.artifact

    def inspect(self, df: pd.DataFrame) -> dict[str, Any]:
        if self.artifact is None:
            raise ValueError("Anomaly detector has not been fitted yet.")
        X_clean = prepare_health_dataframe(df, include_stage_features=False)
        X_scaled = self.artifact["scaler"].transform(X_clean[ANOMALY_FEATURES].astype(float))

        pred = int(self.artifact["model"].predict(X_scaled)[0])  # -1 anomaly, 1 normal
        raw_score = float(self.artifact["model"].decision_function(X_scaled)[0])
        is_anomaly = pred == -1

        row = X_clean.iloc[0]
        reasons: list[str] = []
        if float(row["systolic_bp"]) >= 170 or float(row["diastolic_bp"]) >= 105:
            reasons.append("Severe blood pressure elevation")
        if float(row["hba1c"]) >= 8.5 or float(row["fasting_glucose"]) >= 200:
            reasons.append("Markedly elevated glycemic biomarkers")
        if float(row["bmi"]) >= 42.0 or float(row["bmi"]) <= 16.5:
            reasons.append("Extreme BMI value")
        if float(row["triglycerides"]) >= 320.0 or float(row["cholesterol"]) >= 290.0:
            reasons.append("Severe dyslipidemia outlier")
        if int(row["chronic_conditions"]) >= 3:
            reasons.append("Multiple concurrent chronic conditions")

        if is_anomaly and not reasons:
            reasons.append("Unusual multi-biomarker combination compared to reference cohort")

        severity = "clinical_outlier" if (is_anomaly and len(reasons) >= 2) else ("mild_outlier" if is_anomaly else "normal")

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(raw_score, 4),
            "severity": severity,
            "reasons": reasons,
        }
