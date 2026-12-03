"""Service wrapper for the RF + XGBoost clinical risk model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.preprocessing import profile_to_dataframe
from app.ml.risk_model import RiskModelTrainer, classify_risk_tier, extract_clinical_flags


class RiskService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        artifacts_dir = backend_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else artifacts_dir / "risk_model.joblib"
        self.model: dict[str, Any] | None = None
        self.trainer = RiskModelTrainer()

    def _build_dataframe(self, profile: dict[str, Any]) -> pd.DataFrame:
        return profile_to_dataframe(profile)

    def ensure_model(self) -> None:
        if self.model is not None and isinstance(self.model, dict) and self.model.get("version") == "2.0":
            return
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and loaded.get("version") == "2.0":
                    self.model = loaded
                    self.trainer.model = loaded
                    return
                # Outdated v1 artifact — remove and retrain with clinical + XGBoost schema
                self.model_path.unlink(missing_ok=True)
            except Exception:
                try:
                    self.model_path.unlink(missing_ok=True)
                except Exception:
                    pass

        dataset = generate_health_insurance_dataset(n_samples=3000, seed=42)
        self.trainer.fit(dataset.drop(columns=["risk_label", "charges"]), dataset["risk_label"])
        self.model = self.trainer.model
        try:
            joblib.dump(self.model, self.model_path)
        except Exception:
            pass

    def _heuristic_risk(self, profile: dict[str, Any]) -> float:
        df = self._build_dataframe(profile)
        return round(float(compute_clinical_risk_index(df)[0]), 4)

    def predict(self, profile: dict[str, Any]) -> float:
        return float(self.assess(profile)["risk_score"])

    def assess(self, profile: dict[str, Any]) -> dict[str, Any]:
        payload = self._build_dataframe(profile)
        try:
            self.ensure_model()
            self.trainer.model = self.model
            return self.trainer.predict_detailed(payload)[0]
        except Exception:
            score = self._heuristic_risk(profile)
            return {
                "risk_score": score,
                "rf_risk_score": score,
                "xgb_risk_score": score,
                "risk_tier": classify_risk_tier(score),
                "clinical_flags": extract_clinical_flags(payload.iloc[0]),
                "metrics": {},
            }
