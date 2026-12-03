"""Cohort clustering and peer similarity analysis using K-Means."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.preprocessing import prepare_health_dataframe

COHORT_FEATURES: list[str] = [
    "age",
    "bmi",
    "smoker_flag",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose",
    "hba1c",
    "cholesterol",
    "triglycerides",
    "chronic_conditions",
    "cardio_risk_index",
    "metabolic_load",
]

COHORT_NAMES: list[str] = [
    "Optimal Wellness Cohort",
    "Low-Risk Active Cohort",
    "Moderate Lifestyle-Risk Cohort",
    "Cardiometabolic Watch Cohort",
    "High-Complexity Clinical Cohort",
]


class CohortAnalyzer:
    """Cluster insured profiles into clinical/lifestyle risk cohorts."""

    def __init__(self, n_clusters: int = 5) -> None:
        self.n_clusters = n_clusters
        self.artifact: dict[str, Any] | None = None

    def build_synthetic_dataset(self, n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
        return generate_health_insurance_dataset(n_samples=n_samples, seed=seed)

    def fit(self, df: pd.DataFrame) -> dict[str, Any]:
        X_clean = prepare_health_dataframe(df, include_stage_features=False)
        X_cluster = X_clean[COHORT_FEATURES].astype(float)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)

        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        raw_labels = kmeans.fit_predict(X_scaled)

        risk_scores = compute_clinical_risk_index(df)
        charges = df["charges"].astype(float).values if "charges" in df.columns else risk_scores * 12000.0

        # Order cluster IDs by mean clinical risk score (0 = lowest risk, 4 = highest risk)
        cluster_means = [
            (cid, float(np.mean(risk_scores[raw_labels == cid])))
            for cid in range(self.n_clusters)
        ]
        cluster_means.sort(key=lambda item: item[1])
        raw_to_ordered = {raw_cid: ordered_cid for ordered_cid, (raw_cid, _) in enumerate(cluster_means)}

        ordered_labels = np.array([raw_to_ordered[c] for c in raw_labels])

        cohort_stats: dict[int, dict[str, Any]] = {}
        for cid in range(self.n_clusters):
            mask = ordered_labels == cid
            sub_df = df.loc[mask]
            sub_charges = charges[mask]
            sub_risk = risk_scores[mask]
            cohort_stats[cid] = {
                "cohort_id": cid,
                "cohort_name": COHORT_NAMES[cid] if cid < len(COHORT_NAMES) else f"Cohort {cid}",
                "member_count": int(np.sum(mask)),
                "avg_premium": round(float(np.mean(sub_charges)), 2) if len(sub_charges) else 0.0,
                "median_premium": round(float(np.median(sub_charges)), 2) if len(sub_charges) else 0.0,
                "avg_risk_score": round(float(np.mean(sub_risk)), 4) if len(sub_risk) else 0.0,
                "avg_age": round(float(sub_df["age"].mean()), 1) if len(sub_df) else 0.0,
                "avg_bmi": round(float(sub_df["bmi"].mean()), 1) if len(sub_df) else 0.0,
                "avg_systolic_bp": round(float(sub_df["systolic_bp"].mean()), 1) if len(sub_df) else 0.0,
                "avg_hba1c": round(float(sub_df["hba1c"].mean()), 2) if len(sub_df) else 0.0,
                "smoker_rate": round(float(sub_df["smoker"].astype(bool).mean()), 3) if len(sub_df) else 0.0,
            }

        # Store a reference sample of scaled points + charges for peer percentile/nearest neighbor lookup
        sample_size = min(400, len(df))
        self.artifact = {
            "version": "2.0",
            "scaler": scaler,
            "kmeans": kmeans,
            "raw_to_ordered": raw_to_ordered,
            "cohort_stats": cohort_stats,
            "reference_scaled": X_scaled[:sample_size],
            "reference_labels": ordered_labels[:sample_size],
            "reference_charges": charges[:sample_size],
            "reference_risks": risk_scores[:sample_size],
        }
        return self.artifact

    def predict_cohort_ids(self, df: pd.DataFrame) -> np.ndarray:
        if self.artifact is None:
            raise ValueError("Cohort analyzer has not been fitted yet.")
        X_clean = prepare_health_dataframe(df, include_stage_features=False)
        X_scaled = self.artifact["scaler"].transform(X_clean[COHORT_FEATURES].astype(float))
        raw_labels = self.artifact["kmeans"].predict(X_scaled)
        mapping = self.artifact["raw_to_ordered"]
        return np.array([mapping[int(c)] for c in raw_labels], dtype=int)

    def analyze_profile(self, df: pd.DataFrame, assessed_risk: float | None = None) -> dict[str, Any]:
        if self.artifact is None:
            raise ValueError("Cohort analyzer has not been fitted yet.")
        X_clean = prepare_health_dataframe(df, include_stage_features=False)
        X_scaled = self.artifact["scaler"].transform(X_clean[COHORT_FEATURES].astype(float))
        raw_cid = int(self.artifact["kmeans"].predict(X_scaled)[0])
        cid = int(self.artifact["raw_to_ordered"][raw_cid])
        stats = dict(self.artifact["cohort_stats"][cid])

        ref_scaled = self.artifact["reference_scaled"]
        ref_labels = self.artifact["reference_labels"]
        ref_charges = self.artifact["reference_charges"]
        ref_risks = self.artifact["reference_risks"]

        cohort_mask = ref_labels == cid
        cohort_risks = ref_risks[cohort_mask]
        cohort_charges = ref_charges[cohort_mask]

        # Nearest-neighbor peers
        dists = np.linalg.norm(ref_scaled - X_scaled[0], axis=1)
        nearest_idx = np.argsort(dists)[:10]
        peer_avg_premium = round(float(np.mean(ref_charges[nearest_idx])), 2)

        percentile = 50.0
        if assessed_risk is not None and len(cohort_risks) > 0:
            percentile = round(float(np.mean(cohort_risks <= assessed_risk) * 100.0), 1)

        return {
            **stats,
            "peer_nearest_avg_premium": peer_avg_premium,
            "cohort_p25_premium": round(float(np.percentile(cohort_charges, 25)), 2) if len(cohort_charges) else stats["avg_premium"],
            "cohort_p75_premium": round(float(np.percentile(cohort_charges, 75)), 2) if len(cohort_charges) else stats["avg_premium"],
            "risk_percentile_in_cohort": percentile,
        }

    def list_cohorts(self) -> list[dict[str, Any]]:
        if self.artifact is None:
            raise ValueError("Cohort analyzer has not been fitted yet.")
        return [self.artifact["cohort_stats"][cid] for cid in sorted(self.artifact["cohort_stats"].keys())]
