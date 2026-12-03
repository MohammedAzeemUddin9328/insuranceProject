"""Train and persist the Isolation Forest clinical anomaly model to app/artifacts."""

from pathlib import Path

import joblib

from app.ml.anomaly_model import HealthAnomalyDetector


def main() -> None:
    detector = HealthAnomalyDetector(contamination=0.05)
    dataset = detector.build_synthetic_dataset(n_samples=3000, seed=42)
    artifact = detector.fit(dataset)

    model_dir = Path(__file__).resolve().parents[1] / "app" / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / "anomaly_model.joblib"
    joblib.dump(artifact, out_path)
    print(f"Saved anomaly model to {out_path}")


if __name__ == "__main__":
    main()
