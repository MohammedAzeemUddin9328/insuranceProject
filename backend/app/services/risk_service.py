"""Service wrapper for the risk model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from app.data.dataset import generate_health_insurance_dataset
from app.ml.risk_model import RiskModelTrainer


class RiskService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        artifacts_dir = backend_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else artifacts_dir / "risk_model.joblib"
        self.model = None
        self.trainer = RiskModelTrainer()

    def _build_dataframe(self, profile: dict) -> pd.DataFrame:
        return pd.DataFrame(
            [{
                "age": int(profile["age"]),
                "sex": str(profile["sex"]).lower(),
                "bmi": float(profile["bmi"]),
                "children": int(profile["children"]),
                "smoker": bool(profile["smoker"]),
                "region": str(profile["region"]).lower(),
            }]
        )

    def ensure_model(self) -> None:
        if self.model_path.exists():
            try:
                self.model = joblib.load(self.model_path)
                return
            except Exception:
                try:
                    self.model_path.unlink()
                except Exception:
                    pass
        import numpy as np

        dataset = generate_health_insurance_dataset(n_samples=3000)
        dataset["risk_label"] = (
            (dataset["age"] / 100.0 * 0.45)
            + (dataset["bmi"] / 60.0 * 0.25)
            + (dataset["children"] / 6.0 * 0.10)
            + np.where(dataset["smoker"], 0.25, 0.05)
            + np.where(dataset["sex"] == "male", 0.05, 0.0)
            > 0.42
        ).astype(int)
        self.trainer.fit(dataset.drop(columns=["risk_label", "charges"]), dataset["risk_label"])
        self.model = self.trainer.model
        try:
            joblib.dump(self.model, self.model_path)
        except Exception:
            pass

    def _heuristic_risk(self, profile: dict) -> float:
        age = int(profile["age"])
        bmi = float(profile["bmi"])
        smoker = bool(profile["smoker"])
        score = age / 100 * 0.4 + bmi / 60 * 0.3 + (0.25 if smoker else 0.05)
        return max(0.05, min(0.95, round(score, 4)))

    def predict(self, profile: dict) -> float:
        try:
            self.ensure_model()
            payload = self._build_dataframe(profile)
            probabilities = self.model.predict_proba(payload)
            return float(probabilities[0, 1])
        except Exception:
            return float(self._heuristic_risk(profile))
