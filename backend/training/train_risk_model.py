"""Train and persist the RF + XGBoost risk model to app/artifacts."""

from pathlib import Path

import joblib

from app.ml.risk_model import RiskModelTrainer


def main() -> None:
    trainer = RiskModelTrainer()
    dataset = trainer.build_synthetic_dataset(n_samples=3000, seed=42)
    trainer.fit(dataset.drop(columns=["risk_label", "charges"]), dataset["risk_label"])

    model_dir = Path(__file__).resolve().parents[1] / "app" / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / "risk_model.joblib"
    joblib.dump(trainer.model, out_path)
    print(f"Saved risk model to {out_path} | metrics={trainer.metrics}")


if __name__ == "__main__":
    main()
