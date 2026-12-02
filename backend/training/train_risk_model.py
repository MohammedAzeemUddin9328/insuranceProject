"""Train and persist the risk model."""

from pathlib import Path

import joblib

from app.ml.risk_model import RiskModelTrainer


def main() -> None:
    trainer = RiskModelTrainer()
    dataset = trainer.build_synthetic_dataset(n_samples=3000, seed=42)
    trainer.fit(dataset.drop(columns=["risk_label"]), dataset["risk_label"])

    model_dir = Path(__file__).resolve().parents[1] / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trainer.model, model_dir / "risk_model.joblib")
    print(f"Saved risk model to {model_dir / 'risk_model.joblib'}")


if __name__ == "__main__":
    main()
