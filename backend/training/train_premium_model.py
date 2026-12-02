"""Train and persist the premium model."""

from pathlib import Path

import joblib

from app.ml.premium_model import PremiumModelTrainer


def main() -> None:
    trainer = PremiumModelTrainer()
    dataset = trainer.build_synthetic_dataset(n_samples=3000, seed=42)
    trainer.fit(dataset.drop(columns=["charges"]), dataset["charges"])

    model_dir = Path(__file__).resolve().parents[1] / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trainer.model, model_dir / "premium_model.joblib")
    print(f"Saved premium model to {model_dir / 'premium_model.joblib'}")


if __name__ == "__main__":
    main()
