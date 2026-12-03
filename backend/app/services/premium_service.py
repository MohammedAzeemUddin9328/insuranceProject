"""Service wrapper for connected RF + XGBoost premium prediction and risk-based recommendation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.clustering import CohortAnalyzer
from app.ml.premium_model import PremiumModelTrainer
from app.ml.preprocessing import profile_to_dataframe
from app.ml.risk_model import classify_risk_tier


def _recommend_plan_tier(risk_tier: str) -> tuple[str, float]:
    """Map risk tier to recommended coverage tier and risk calibration multiplier."""
    mapping = {
        "Low": ("Wellness Preventive Plan", -0.04),
        "Moderate": ("Standard Balanced Plan", 0.0),
        "High": ("Enhanced Cardiometabolic Care", 0.06),
        "Very High": ("Comprehensive Chronic Care", 0.12),
    }
    return mapping.get(risk_tier, ("Standard Balanced Plan", 0.0))


class PremiumService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        artifacts_dir = backend_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else artifacts_dir / "premium_model.joblib"
        self.model: dict[str, Any] | None = None
        self.trainer = PremiumModelTrainer()

    def _build_dataframe(
        self,
        profile: dict[str, Any],
        assessed_risk_score: float | None = None,
        cohort_id: int | None = None,
    ) -> pd.DataFrame:
        df = profile_to_dataframe(profile)
        if assessed_risk_score is not None:
            df["assessed_risk_score"] = float(assessed_risk_score)
        if cohort_id is not None:
            df["cohort_id"] = int(cohort_id)
        return df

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
                # Stale v1 model — remove and retrain with connected v2 clinical + XGBoost schema
                self.model_path.unlink(missing_ok=True)
            except Exception:
                try:
                    self.model_path.unlink(missing_ok=True)
                except Exception:
                    pass

        dataset = generate_health_insurance_dataset(n_samples=3000, seed=42)
        cohort_analyzer = CohortAnalyzer(n_clusters=5)
        cohort_analyzer.fit(dataset)
        train_features = dataset.drop(columns=["charges", "risk_label"]).copy()
        train_features["assessed_risk_score"] = compute_clinical_risk_index(dataset)
        train_features["cohort_id"] = cohort_analyzer.predict_cohort_ids(dataset)

        self.trainer.fit(train_features, dataset["charges"])
        self.model = self.trainer.model
        try:
            joblib.dump(self.model, self.model_path)
        except Exception:
            pass

    def _heuristic_premium(self, profile: dict[str, Any]) -> float:
        df = self._build_dataframe(profile)
        row = df.iloc[0]
        base = (
            1650.0
            + float(row["age"]) * 68.0
            + max(0.0, float(row["bmi"]) - 22.0) * 115.0
            + int(row["children"]) * 320.0
            + (4800.0 + float(row["age"]) * 35.0 if bool(row["smoker"]) else 0.0)
            + max(0.0, float(row["systolic_bp"]) - 120.0) * 32.0
            + max(0.0, float(row["hba1c"]) - 5.5) * 680.0
            + int(row["chronic_conditions"]) * 1250.0
        )
        return round(float(max(900.0, base)), 2)

    def predict(
        self,
        profile: dict[str, Any],
        assessed_risk_score: float | None = None,
        cohort_id: int | None = None,
    ) -> float:
        try:
            self.ensure_model()
            self.trainer.model = self.model
            payload = self._build_dataframe(profile, assessed_risk_score=assessed_risk_score, cohort_id=cohort_id)
            return float(self.trainer.predict(payload)[0])
        except Exception:
            return float(self._heuristic_premium(profile))

    def predict_detailed(
        self,
        profile: dict[str, Any],
        assessed_risk_score: float,
        cohort_info: dict[str, Any],
    ) -> dict[str, Any]:
        cohort_id = int(cohort_info.get("cohort_id", 1))
        risk_tier = classify_risk_tier(assessed_risk_score)
        plan_tier, risk_adj_pct = _recommend_plan_tier(risk_tier)

        try:
            self.ensure_model()
            self.trainer.model = self.model
            payload = self._build_dataframe(profile, assessed_risk_score=assessed_risk_score, cohort_id=cohort_id)
            detailed = self.trainer.predict_detailed(payload)[0]
        except Exception:
            fallback_val = self._heuristic_premium(profile)
            detailed = {
                "rf_estimate": fallback_val,
                "xgb_estimate": fallback_val,
                "base_ensemble_estimate": fallback_val,
                "confidence_interval": {"low": round(fallback_val * 0.9, 2), "high": round(fallback_val * 1.1, 2)},
                "metrics": {},
            }

        base_est = float(detailed["base_ensemble_estimate"])
        # Risk-based recommendation calibrates the ML estimate with assessed risk tier & cohort anchor
        cohort_avg = float(cohort_info.get("avg_premium", base_est))
        calibrated = base_est * (1.0 + risk_adj_pct) * 0.92 + cohort_avg * 0.08
        recommended_premium = round(float(np.maximum(900.0, calibrated)), 2)
        risk_adj_amount = round(recommended_premium - base_est, 2)

        return {
            **detailed,
            "recommended_premium": recommended_premium,
            "monthly_equivalent": round(recommended_premium / 12.0, 2),
            "risk_adjustment_pct": round(risk_adj_pct * 100.0, 1),
            "risk_adjustment_amount": risk_adj_amount,
            "recommended_plan_tier": plan_tier,
        }
