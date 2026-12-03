"""Service wrapper for clinical anomaly / outlier detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from app.data.dataset import generate_health_insurance_dataset
from app.ml.anomaly_model import HealthAnomalyDetector
from app.ml.preprocessing import profile_to_dataframe


class AnomalyService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        artifacts_dir = backend_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else artifacts_dir / "anomaly_model.joblib"
        self.detector = HealthAnomalyDetector()
        self.artifact: dict[str, Any] | None = None

    def ensure_model(self) -> None:
        if self.artifact is not None and self.artifact.get("version") == "2.0":
            self.detector.artifact = self.artifact
            return
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and loaded.get("version") == "2.0":
                    self.artifact = loaded
                    self.detector.artifact = loaded
                    return
                self.model_path.unlink(missing_ok=True)
            except Exception:
                try:
                    self.model_path.unlink(missing_ok=True)
                except Exception:
                    pass

        dataset = generate_health_insurance_dataset(n_samples=3000, seed=42)
        self.artifact = self.detector.fit(dataset)
        try:
            joblib.dump(self.artifact, self.model_path)
        except Exception:
            pass

    def inspect(self, profile: dict[str, Any]) -> dict[str, Any]:
        try:
            self.ensure_model()
            df = profile_to_dataframe(profile)
            return self.detector.inspect(df)
        except Exception:
            return {
                "is_anomaly": False,
                "anomaly_score": 0.0,
                "severity": "normal",
                "reasons": [],
            }
