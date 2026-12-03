"""Train and persist the RF + XGBoost premium model to app/artifacts."""

from pathlib import Path

import joblib

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.clustering import CohortAnalyzer
from app.ml.premium_model import PremiumModelTrainer


def main() -> None:
    dataset = generate_health_insurance_dataset(n_samples=3000, seed=42)
    cohort_analyzer = CohortAnalyzer(n_clusters=5)
    cohort_analyzer.fit(dataset)

    features = dataset.drop(columns=["charges", "risk_label"]).copy()
    features["assessed_risk_score"] = compute_clinical_risk_index(dataset)
    features["cohort_id"] = cohort_analyzer.predict_cohort_ids(dataset)

    trainer = PremiumModelTrainer()
    trainer.fit(features, dataset["charges"])

    model_dir = Path(__file__).resolve().parents[1] / "app" / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / "premium_model.joblib"
    joblib.dump(trainer.model, out_path)
    print(f"Saved premium model to {out_path} | metrics={trainer.metrics}")


if __name__ == "__main__":
    main()
