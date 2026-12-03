"""Train and persist the K-Means cohort clustering model to app/artifacts."""

from pathlib import Path

import joblib

from app.ml.clustering import CohortAnalyzer


def main() -> None:
    analyzer = CohortAnalyzer(n_clusters=5)
    dataset = analyzer.build_synthetic_dataset(n_samples=3000, seed=42)
    artifact = analyzer.fit(dataset)

    model_dir = Path(__file__).resolve().parents[1] / "app" / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / "clustering_model.joblib"
    joblib.dump(artifact, out_path)
    print(f"Saved clustering model to {out_path} | cohorts={len(artifact['cohort_stats'])}")


if __name__ == "__main__":
    main()
