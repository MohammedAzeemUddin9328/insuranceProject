"""Service wrapper for the premium model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from app.data.dataset import generate_health_insurance_dataset
from app.ml.premium_model import PremiumModelTrainer


class PremiumService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        artifacts_dir = backend_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else artifacts_dir / "premium_model.joblib"
        self.model = None
        self.trainer = PremiumModelTrainer()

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
                # stale pickle from different sklearn version — remove and retrain
                try:
                    self.model_path.unlink()
                except Exception:
                    pass
        dataset = generate_health_insurance_dataset(n_samples=3000)
        self.trainer.fit(dataset.drop(columns=["charges"]), dataset["charges"])
        self.model = self.trainer.model
        try:
            joblib.dump(self.model, self.model_path)
        except Exception:
            pass

    def _heuristic_premium(self, profile: dict) -> float:
        # Fallback if model unavailable — keeps demo runnable
        age = int(profile["age"])
        bmi = float(profile["bmi"])
        children = int(profile["children"])
        smoker = bool(profile["smoker"])
        base = 3000 + age * 120 + max(0, bmi - 22) * 180 + children * 600
        if smoker:
            base *= 1.8
        return round(base, 2)

    def predict(self, profile: dict) -> float:
        try:
            self.ensure_model()
            payload = self._build_dataframe(profile)
            return float(self.model.predict(payload)[0])
        except Exception:
            return float(self._heuristic_premium(profile))
