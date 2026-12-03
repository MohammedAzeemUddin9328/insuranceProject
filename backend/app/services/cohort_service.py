"""Cohort clustering and Risk-Pool Simulator service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.data.dataset import compute_clinical_risk_index, generate_health_insurance_dataset
from app.ml.clustering import CohortAnalyzer
from app.ml.preprocessing import profile_to_dataframe


class CohortService:
    def __init__(self, model_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[1]
        artifacts_dir = backend_root / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model_path) if model_path else artifacts_dir / "clustering_model.joblib"
        self.analyzer = CohortAnalyzer(n_clusters=5)
        self.artifact: dict[str, Any] | None = None

    def ensure_model(self) -> None:
        if self.artifact is not None and self.artifact.get("version") == "2.0":
            self.analyzer.artifact = self.artifact
            return
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and loaded.get("version") == "2.0":
                    self.artifact = loaded
                    self.analyzer.artifact = loaded
                    return
                self.model_path.unlink(missing_ok=True)
            except Exception:
                try:
                    self.model_path.unlink(missing_ok=True)
                except Exception:
                    pass

        dataset = generate_health_insurance_dataset(n_samples=3000, seed=42)
        self.artifact = self.analyzer.fit(dataset)
        try:
            joblib.dump(self.artifact, self.model_path)
        except Exception:
            pass

    def analyze(self, profile: dict[str, Any], assessed_risk: float | None = None) -> dict[str, Any]:
        self.ensure_model()
        df = profile_to_dataframe(profile)
        return self.analyzer.analyze_profile(df, assessed_risk=assessed_risk)

    def list_cohorts(self) -> list[dict[str, Any]]:
        self.ensure_model()
        return self.analyzer.list_cohorts()

    def simulate_risk_pool(self, config: dict[str, Any]) -> dict[str, Any]:
        """Simulate baseline vs. wellness-intervention insurance risk pool economics."""
        self.ensure_model()
        pool_size = int(config.get("pool_size", 1000))
        smoker_rate = float(config.get("smoker_rate", 0.20))
        sedentary_rate = float(config.get("sedentary_rate", 0.32))
        wellness_adoption_rate = float(config.get("wellness_adoption_rate", 0.35))
        expense_loading_pct = float(config.get("expense_loading_pct", 0.15))

        rng = np.random.default_rng(101)
        base_df = generate_health_insurance_dataset(n_samples=pool_size, seed=101)

        # Adjust pool smoker & activity mix to match scenario parameters
        base_df["smoker"] = rng.choice([True, False], size=pool_size, p=[smoker_rate, 1.0 - smoker_rate])
        rem = max(0.0, 1.0 - sedentary_rate)
        mod_p = rem * 0.62
        act_p = rem * 0.38
        base_df["physical_activity_level"] = rng.choice(
            ["sedentary", "moderate", "active"],
            size=pool_size,
            p=[sedentary_rate, mod_p, act_p],
        )

        # Recompute charges & risk under adjusted pool demographics
        def _eval_pool(df_in):
            risks = compute_clinical_risk_index(df_in)
            cohort_ids = self.analyzer.predict_cohort_ids(df_in)
            activity_cost = df_in["physical_activity_level"].map({"active": -380.0, "moderate": 0.0, "sedentary": 650.0})
            alcohol_cost = df_in["alcohol_use"].map({"none": 0.0, "moderate": 180.0, "heavy": 780.0})
            region_cost = df_in["region"].map({"northeast": 420.0, "northwest": 260.0, "southeast": 540.0, "southwest": 210.0})
            claims = np.maximum(
                900.0,
                1650.0
                + df_in["age"] * 68.0
                + np.maximum(0.0, df_in["bmi"] - 22.0) * 115.0
                + df_in["children"] * 320.0
                + np.where(df_in["smoker"], 4800.0 + df_in["age"] * 35.0, 0.0)
                + np.where(df_in["sex"] == "male", 180.0, 0.0)
                + region_cost
                + np.maximum(0.0, df_in["systolic_bp"] - 120.0) * 32.0
                + np.maximum(0.0, df_in["diastolic_bp"] - 80.0) * 18.0
                + np.maximum(0.0, df_in["fasting_glucose"] - 95.0) * 16.0
                + np.maximum(0.0, df_in["hba1c"] - 5.5) * 680.0
                + np.maximum(0.0, df_in["cholesterol"] - 190.0) * 9.5
                + np.maximum(0.0, df_in["triglycerides"] - 150.0) * 4.2
                + df_in["chronic_conditions"] * 1250.0
                + activity_cost
                + alcohol_cost,
            )
            premiums = claims * (1.0 + expense_loading_pct)
            dist = []
            for cid, stats in sorted(self.analyzer.artifact["cohort_stats"].items()):
                cnt = int(np.sum(cohort_ids == cid))
                dist.append({
                    "cohort_id": cid,
                    "cohort_name": stats["cohort_name"],
                    "count": cnt,
                    "share_pct": round(cnt / pool_size * 100.0, 1),
                })
            total_claims = float(np.sum(claims))
            total_premiums = float(np.sum(premiums))
            high_risk_cnt = int(np.sum(risks >= 0.50))
            return {
                "avg_premium": round(float(np.mean(premiums)), 2),
                "avg_claim_cost": round(float(np.mean(claims)), 2),
                "total_premiums": round(total_premiums, 2),
                "total_expected_claims": round(total_claims, 2),
                "avg_risk_score": round(float(np.mean(risks)), 4),
                "high_risk_members": high_risk_cnt,
                "high_risk_share_pct": round(high_risk_cnt / pool_size * 100.0, 1),
                "loss_ratio": round(total_claims / max(1.0, total_premiums), 4),
                "cohort_distribution": dist,
            }

        baseline_summary = _eval_pool(base_df)

        # Apply wellness intervention to `wellness_adoption_rate` fraction of members
        int_df = base_df.copy()
        adopters = rng.random(pool_size) < wellness_adoption_rate
        int_df.loc[adopters & int_df["smoker"], "smoker"] = False
        int_df.loc[adopters & (int_df["physical_activity_level"] == "sedentary"), "physical_activity_level"] = "moderate"
        int_df.loc[adopters & (int_df["bmi"] > 26.0), "bmi"] = np.maximum(24.0, int_df.loc[adopters & (int_df["bmi"] > 26.0), "bmi"] - 3.0)
        int_df.loc[adopters & (int_df["systolic_bp"] > 125.0), "systolic_bp"] = np.maximum(118.0, int_df.loc[adopters & (int_df["systolic_bp"] > 125.0), "systolic_bp"] - 10.0)
        int_df.loc[adopters & (int_df["hba1c"] > 5.7), "hba1c"] = np.maximum(5.4, int_df.loc[adopters & (int_df["hba1c"] > 5.7), "hba1c"] - 0.5)
        int_df.loc[adopters & (int_df["cholesterol"] > 200.0), "cholesterol"] = np.maximum(185.0, int_df.loc[adopters & (int_df["cholesterol"] > 200.0), "cholesterol"] - 20.0)

        intervention_summary = _eval_pool(int_df)

        total_savings = round(baseline_summary["total_expected_claims"] - intervention_summary["total_expected_claims"], 2)
        per_member_savings = round(baseline_summary["avg_premium"] - intervention_summary["avg_premium"], 2)

        return {
            "pool_size": pool_size,
            "wellness_adoption_rate": wellness_adoption_rate,
            "baseline_pool": baseline_summary,
            "post_intervention_pool": intervention_summary,
            "total_claims_savings": total_savings,
            "per_member_premium_savings": per_member_savings,
            "high_risk_members_reduced": baseline_summary["high_risk_members"] - intervention_summary["high_risk_members"],
        }
