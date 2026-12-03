"""Shared preprocessing and clinical feature engineering utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.data.dataset import (
    CATEGORICAL_FEATURES,
    CLINICAL_DEFAULTS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    normalize_profile,
)

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "smoker_flag",
    "pulse_pressure",
    "mean_arterial_pressure",
    "metabolic_load",
    "cardio_risk_index",
]

PIPELINE_STAGE_NUMERIC_FEATURES: list[str] = [
    "assessed_risk_score",
    "cohort_id",
]


def profile_to_dataframe(profile: dict[str, Any]) -> pd.DataFrame:
    """Convert a single user profile dict (6-field or full clinical) into a normalized DataFrame."""
    return pd.DataFrame([normalize_profile(profile)])


def prepare_health_dataframe(
    X: pd.DataFrame,
    include_stage_features: bool = False,
) -> pd.DataFrame:
    """Normalize raw features, fill missing clinical defaults, and compute clinical indices."""
    df = X.copy()
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = CLINICAL_DEFAULTS.get(col, 0)

    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(35).astype(int)
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce").fillna(25.0).astype(float)
    df["children"] = pd.to_numeric(df["children"], errors="coerce").fillna(0).astype(int)
    df["smoker"] = df["smoker"].astype(bool)
    df["systolic_bp"] = pd.to_numeric(df["systolic_bp"], errors="coerce").fillna(120.0).astype(float)
    df["diastolic_bp"] = pd.to_numeric(df["diastolic_bp"], errors="coerce").fillna(80.0).astype(float)
    df["fasting_glucose"] = pd.to_numeric(df["fasting_glucose"], errors="coerce").fillna(95.0).astype(float)
    df["hba1c"] = pd.to_numeric(df["hba1c"], errors="coerce").fillna(5.4).astype(float)
    df["cholesterol"] = pd.to_numeric(df["cholesterol"], errors="coerce").fillna(185.0).astype(float)
    df["triglycerides"] = pd.to_numeric(df["triglycerides"], errors="coerce").fillna(130.0).astype(float)
    df["chronic_conditions"] = pd.to_numeric(df["chronic_conditions"], errors="coerce").fillna(0).astype(int)

    for cat_col in CATEGORICAL_FEATURES:
        df[cat_col] = df[cat_col].astype(str).str.lower().str.strip()

    # Clinical derived features
    df["smoker_flag"] = df["smoker"].astype(int)
    df["pulse_pressure"] = np.maximum(10.0, df["systolic_bp"] - df["diastolic_bp"])
    df["mean_arterial_pressure"] = np.round(df["diastolic_bp"] + df["pulse_pressure"] / 3.0, 2)
    df["metabolic_load"] = np.round(
        (df["bmi"] / 25.0) * (df["hba1c"] / 5.5) * (df["triglycerides"] / 150.0), 4
    )
    df["cardio_risk_index"] = np.round(
        (df["systolic_bp"] / 120.0) + (df["cholesterol"] / 200.0) + df["smoker_flag"] * 0.65, 4
    )

    ordered_cols = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    if include_stage_features:
        if "assessed_risk_score" not in df.columns:
            df["assessed_risk_score"] = 0.25
        if "cohort_id" not in df.columns:
            df["cohort_id"] = 1
        df["assessed_risk_score"] = pd.to_numeric(df["assessed_risk_score"], errors="coerce").fillna(0.25).astype(float)
        df["cohort_id"] = pd.to_numeric(df["cohort_id"], errors="coerce").fillna(1).astype(int)
        ordered_cols = ordered_cols + PIPELINE_STAGE_NUMERIC_FEATURES

    return df[ordered_cols]


def build_feature_preprocessor(include_stage_features: bool = False) -> ColumnTransformer:
    """Create a dense ColumnTransformer suitable for RF, XGBoost, and SHAP."""
    num_cols = list(NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES)
    if include_stage_features:
        num_cols = num_cols + list(PIPELINE_STAGE_NUMERIC_FEATURES)

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
        ],
        verbose_feature_names_out=False,
    )
