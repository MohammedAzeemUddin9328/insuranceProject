"""Utilities for generating and loading project datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_health_insurance_dataset(n_samples: int = 5000, output_path: str | Path | None = None) -> pd.DataFrame:
    """Generate a realistic synthetic health-insurance dataset."""
    rng = np.random.default_rng(42)
    sex_choices = ["female", "male"]
    region_choices = ["northeast", "northwest", "southeast", "southwest"]

    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=n_samples),
            "sex": rng.choice(sex_choices, size=n_samples),
            "bmi": np.round(rng.uniform(15.0, 53.0, size=n_samples), 2),
            "children": rng.integers(0, 6, size=n_samples),
            "smoker": rng.choice([True, False], size=n_samples, p=[0.20, 0.80]),
            "region": rng.choice(region_choices, size=n_samples),
        }
    )

    premium_base = 120.0
    df["charges"] = (
        premium_base
        + df["age"] * 9.5
        + df["bmi"] * 11.5
        + df["children"] * 42.0
        + np.where(df["smoker"], 3200.0, 0.0)
        + np.where(df["sex"] == "male", 180.0, 0.0)
        + df["region"].map({
            "northeast": 220.0,
            "northwest": 180.0,
            "southeast": 260.0,
            "southwest": 140.0,
        })
        + rng.normal(0, 260, size=n_samples)
    )
    df["charges"] = np.maximum(df["charges"], 500.0)

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    return df
