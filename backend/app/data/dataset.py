"""Utilities for generating and loading unified clinical + demographic health insurance datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose",
    "hba1c",
    "cholesterol",
    "triglycerides",
    "physical_activity_level",
    "alcohol_use",
    "chronic_conditions",
]

NUMERIC_FEATURES: list[str] = [
    "age",
    "bmi",
    "children",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose",
    "hba1c",
    "cholesterol",
    "triglycerides",
    "chronic_conditions",
]

CATEGORICAL_FEATURES: list[str] = [
    "sex",
    "region",
    "physical_activity_level",
    "alcohol_use",
]

CLINICAL_DEFAULTS: dict[str, Any] = {
    "systolic_bp": 120.0,
    "diastolic_bp": 80.0,
    "fasting_glucose": 95.0,
    "hba1c": 5.4,
    "cholesterol": 185.0,
    "triglycerides": 130.0,
    "physical_activity_level": "moderate",
    "alcohol_use": "none",
    "chronic_conditions": 0,
}


def normalize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Fill optional clinical/lifestyle defaults and normalize categorical casing."""
    merged = {**CLINICAL_DEFAULTS, **profile}
    return {
        "age": int(merged["age"]),
        "sex": str(merged["sex"]).lower().strip(),
        "bmi": float(merged["bmi"]),
        "children": int(merged["children"]),
        "smoker": bool(merged["smoker"]),
        "region": str(merged["region"]).lower().strip(),
        "systolic_bp": float(merged["systolic_bp"]),
        "diastolic_bp": float(merged["diastolic_bp"]),
        "fasting_glucose": float(merged["fasting_glucose"]),
        "hba1c": float(merged["hba1c"]),
        "cholesterol": float(merged["cholesterol"]),
        "triglycerides": float(merged["triglycerides"]),
        "physical_activity_level": str(merged["physical_activity_level"]).lower().strip(),
        "alcohol_use": str(merged["alcohol_use"]).lower().strip(),
        "chronic_conditions": int(merged["chronic_conditions"]),
    }


def compute_clinical_risk_index(df: pd.DataFrame) -> np.ndarray:
    """Compute a normalized continuous clinical + lifestyle risk score in [0.02, 0.98]."""
    activity_penalty = df["physical_activity_level"].map({
        "active": -0.05,
        "moderate": 0.0,
        "sedentary": 0.08,
    }).fillna(0.0)
    alcohol_penalty = df["alcohol_use"].map({
        "none": 0.0,
        "moderate": 0.02,
        "heavy": 0.08,
    }).fillna(0.0)

    smoker_series = df["smoker"].astype(bool) if "smoker" in df.columns else df["smoker_flag"].astype(bool)
    raw_score = (
        0.04
        + np.maximum(0.0, df["age"] - 18) / 60.0 * 0.18
        + np.maximum(0.0, df["bmi"] - 22.0) / 30.0 * 0.12
        + np.where(smoker_series, 0.18, 0.0)
        + np.maximum(0.0, df["systolic_bp"] - 120.0) / 80.0 * 0.14
        + np.maximum(0.0, df["diastolic_bp"] - 80.0) / 40.0 * 0.05
        + np.maximum(0.0, df["fasting_glucose"] - 95.0) / 160.0 * 0.10
        + np.maximum(0.0, df["hba1c"] - 5.4) / 5.5 * 0.12
        + np.maximum(0.0, df["cholesterol"] - 190.0) / 150.0 * 0.07
        + np.maximum(0.0, df["triglycerides"] - 150.0) / 300.0 * 0.05
        + df["chronic_conditions"] * 0.06
        + activity_penalty
        + alcohol_penalty
        + np.where(df["sex"] == "male", 0.015, 0.0)
    )
    return np.clip(raw_score, 0.02, 0.98)


def generate_health_insurance_dataset(
    n_samples: int = 5000,
    output_path: str | Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a clinically-enriched synthetic health-insurance dataset."""
    rng = np.random.default_rng(seed)
    sex_choices = ["female", "male"]
    region_choices = ["northeast", "northwest", "southeast", "southwest"]
    activity_choices = ["sedentary", "moderate", "active"]
    alcohol_choices = ["none", "moderate", "heavy"]

    age = rng.integers(18, 76, size=n_samples)
    sex = rng.choice(sex_choices, size=n_samples)
    bmi = np.clip(np.round(rng.normal(27.8, 6.2, size=n_samples), 2), 16.0, 52.0)
    children = rng.integers(0, 6, size=n_samples)
    smoker = rng.choice([True, False], size=n_samples, p=[0.20, 0.80])
    region = rng.choice(region_choices, size=n_samples)
    physical_activity_level = rng.choice(activity_choices, size=n_samples, p=[0.32, 0.43, 0.25])
    alcohol_use = rng.choice(alcohol_choices, size=n_samples, p=[0.48, 0.40, 0.12])

    activity_shift = np.where(physical_activity_level == "sedentary", 7.0, np.where(physical_activity_level == "active", -6.0, 0.0))

    systolic_bp = np.clip(
        np.round(
            106.0
            + (age - 18) * 0.42
            + np.maximum(0.0, bmi - 23.0) * 0.75
            + np.where(smoker, 7.5, 0.0)
            + activity_shift * 0.6
            + rng.normal(0, 10.5, size=n_samples),
            1,
        ),
        90.0,
        200.0,
    )
    diastolic_bp = np.clip(
        np.round(62.0 + (systolic_bp - 110.0) * 0.42 + rng.normal(0, 6.0, size=n_samples), 1),
        55.0,
        125.0,
    )
    fasting_glucose = np.clip(
        np.round(
            82.0
            + (age - 18) * 0.25
            + np.maximum(0.0, bmi - 22.0) * 1.45
            + activity_shift * 0.9
            + rng.normal(0, 16.0, size=n_samples),
            1,
        ),
        65.0,
        280.0,
    )
    hba1c = np.clip(
        np.round(4.55 + (fasting_glucose - 80.0) * 0.021 + rng.normal(0, 0.35, size=n_samples), 2),
        4.3,
        11.5,
    )
    cholesterol = np.clip(
        np.round(
            155.0
            + (age - 18) * 0.65
            + np.maximum(0.0, bmi - 22.0) * 1.6
            + np.where(smoker, 12.0, 0.0)
            + activity_shift
            + rng.normal(0, 22.0, size=n_samples),
            1,
        ),
        120.0,
        340.0,
    )
    triglycerides = np.clip(
        np.round(
            88.0
            + np.maximum(0.0, bmi - 22.0) * 3.8
            + np.maximum(0.0, fasting_glucose - 95.0) * 0.55
            + np.where(alcohol_use == "heavy", 38.0, np.where(alcohol_use == "moderate", 12.0, 0.0))
            + rng.normal(0, 32.0, size=n_samples),
            1,
        ),
        50.0,
        450.0,
    )

    chronic_prob_score = (
        (systolic_bp >= 140).astype(int)
        + (hba1c >= 6.5).astype(int)
        + (cholesterol >= 240).astype(int)
        + (bmi >= 33).astype(int)
        + ((age >= 55) & (rng.random(n_samples) < 0.45)).astype(int)
    )
    chronic_conditions = np.clip(chronic_prob_score, 0, 4)

    df = pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "fasting_glucose": fasting_glucose,
            "hba1c": hba1c,
            "cholesterol": cholesterol,
            "triglycerides": triglycerides,
            "physical_activity_level": physical_activity_level,
            "alcohol_use": alcohol_use,
            "chronic_conditions": chronic_conditions,
        }
    )

    risk_score = compute_clinical_risk_index(df)
    df["risk_label"] = (risk_score > 0.36).astype(int)

    activity_cost = df["physical_activity_level"].map({"active": -380.0, "moderate": 0.0, "sedentary": 650.0})
    alcohol_cost = df["alcohol_use"].map({"none": 0.0, "moderate": 180.0, "heavy": 780.0})
    region_cost = df["region"].map({
        "northeast": 420.0,
        "northwest": 260.0,
        "southeast": 540.0,
        "southwest": 210.0,
    })

    charges = (
        1650.0
        + df["age"] * 68.0
        + np.maximum(0.0, df["bmi"] - 22.0) * 115.0
        + df["children"] * 320.0
        + np.where(df["smoker"], 4800.0 + df["age"] * 35.0, 0.0)
        + np.where(df["sex"] == "male", 180.0, 0.0)
        + region_cost
        + np.maximum(0.0, df["systolic_bp"] - 120.0) * 32.0
        + np.maximum(0.0, df["diastolic_bp"] - 80.0) * 18.0
        + np.maximum(0.0, df["fasting_glucose"] - 95.0) * 16.0
        + np.maximum(0.0, df["hba1c"] - 5.5) * 680.0
        + np.maximum(0.0, df["cholesterol"] - 190.0) * 9.5
        + np.maximum(0.0, df["triglycerides"] - 150.0) * 4.2
        + df["chronic_conditions"] * 1250.0
        + np.where((df["bmi"] >= 30.0) & df["smoker"], 1450.0, 0.0)
        + np.where((df["hba1c"] >= 6.5) & (df["systolic_bp"] >= 140.0), 1100.0, 0.0)
        + activity_cost
        + alcohol_cost
        + rng.normal(0, 320.0, size=n_samples)
    )
    df["charges"] = np.round(np.maximum(charges, 900.0), 2)

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    return df
