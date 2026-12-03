"""SHAP explainability, sensitivity analysis, and scientific evidence engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from app.ml.preprocessing import prepare_health_dataframe

CONTROLLABLE_FACTORS: set[str] = {
    "bmi",
    "smoker",
    "systolic_bp",
    "diastolic_bp",
    "fasting_glucose",
    "hba1c",
    "cholesterol",
    "triglycerides",
    "physical_activity_level",
    "alcohol_use",
}

FEATURE_LABELS: dict[str, str] = {
    "age": "Age",
    "sex": "Biological Sex",
    "bmi": "Body Mass Index (BMI)",
    "children": "Dependents / Children",
    "smoker": "Smoking Status",
    "region": "Geographic Region",
    "systolic_bp": "Systolic Blood Pressure",
    "diastolic_bp": "Diastolic Blood Pressure",
    "fasting_glucose": "Fasting Blood Glucose",
    "hba1c": "HbA1c (%)",
    "cholesterol": "Total Cholesterol",
    "triglycerides": "Triglycerides",
    "physical_activity_level": "Physical Activity",
    "alcohol_use": "Alcohol Consumption",
    "chronic_conditions": "Chronic Conditions",
    "assessed_risk_score": "Assessed Clinical Risk Score",
    "cohort_id": "Peer Health Cohort",
}


def _map_transformed_to_base(col_name: str) -> str:
    if col_name == "smoker_flag":
        return "smoker"
    if col_name in {"pulse_pressure", "mean_arterial_pressure"}:
        return "systolic_bp"
    if col_name == "metabolic_load":
        return "hba1c"
    if col_name == "cardio_risk_index":
        return "cholesterol"
    for prefix in ("sex_", "region_", "physical_activity_level_", "alcohol_use_"):
        if col_name.startswith(prefix):
            return prefix[:-1]
    return col_name


class ExplainabilityEngine:
    """Compute SHAP feature attributions, sensitivity sweeps, and scientific evidence notes."""

    def __init__(self) -> None:
        self._explainer_cache_key: int | None = None
        self._xgb_explainer: Any = None

    def _get_xgb_explainer(self, xgb_model: Any) -> Any:
        key = id(xgb_model)
        if self._explainer_cache_key != key or self._xgb_explainer is None:
            import shap

            self._xgb_explainer = shap.TreeExplainer(xgb_model)
            self._explainer_cache_key = key
        return self._xgb_explainer

    def compute_shap_contributions(
        self,
        model_artifact: dict[str, Any],
        profile_df: pd.DataFrame,
        raw_profile: dict[str, Any],
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Return base value and top per-feature TreeSHAP dollar contributions."""
        X_clean = prepare_health_dataframe(profile_df, include_stage_features=True)
        preprocessor = model_artifact["preprocessor"]
        xgb_model = model_artifact["xgb_model"]
        feature_names = model_artifact.get("feature_names") or list(preprocessor.get_feature_names_out())

        X_t = preprocessor.transform(X_clean)
        method_label = "SHAP TreeExplainer (XGBoost)"
        try:
            explainer = self._get_xgb_explainer(xgb_model)
            shap_vals = explainer.shap_values(X_t)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            row_shap = np.asarray(shap_vals[0], dtype=float)
            expected_val = explainer.expected_value
            if isinstance(expected_val, (list, np.ndarray)):
                expected_val = float(np.asarray(expected_val).ravel()[0])
            else:
                expected_val = float(expected_val)
        except Exception:
            # Native XGBoost exact TreeSHAP fallback (immune to shap.plots / NumPy 2.x incompatibilities)
            method_label = "TreeSHAP (XGBoost pred_contribs)"
            dmatrix = xgb.DMatrix(X_t)
            contribs = xgb_model.get_booster().predict(dmatrix, pred_contribs=True)[0]
            row_shap = np.asarray(contribs[:-1], dtype=float)
            expected_val = float(contribs[-1])

        grouped: dict[str, float] = {}
        for fname, val in zip(feature_names, row_shap):
            base = _map_transformed_to_base(str(fname))
            grouped[base] = grouped.get(base, 0.0) + float(val)

        items: list[dict[str, Any]] = []
        for feat, impact in grouped.items():
            raw_val = raw_profile.get(feat, X_clean.iloc[0].get(feat, "-"))
            if isinstance(raw_val, (np.integer,)):
                raw_val = int(raw_val)
            elif isinstance(raw_val, (np.floating,)):
                raw_val = round(float(raw_val), 4)
            elif isinstance(raw_val, (np.bool_,)):
                raw_val = bool(raw_val)
            items.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "value": raw_val,
                    "impact_dollars": round(float(impact), 2),
                    "direction": "increases" if impact >= 0 else "decreases",
                    "controllable": feat in CONTROLLABLE_FACTORS,
                }
            )

        items.sort(key=lambda item: abs(item["impact_dollars"]), reverse=True)
        return {
            "method": method_label,
            "base_value": round(expected_val, 2),
            "contributions": items[:top_k],
            "all_contributions": items,
        }

    def build_scientific_evidence(self, profile: dict[str, Any]) -> list[dict[str, Any]]:
        """Map clinical parameters to established medical & actuarial evidence guidelines."""
        evidence: list[dict[str, Any]] = []

        if bool(profile.get("smoker", False)):
            evidence.append({
                "factor": "Smoking Status",
                "observed": "Active Smoker",
                "status": "elevated_risk",
                "guideline": "CDC / Actuarial Mortality Tables",
                "summary": "Active smoking increases cardiovascular and pulmonary morbidity by 2x-4x, driving the single largest modifiable insurance loading.",
            })
        else:
            evidence.append({
                "factor": "Smoking Status",
                "observed": "Non-Smoker",
                "status": "favorable",
                "guideline": "CDC Tobacco Cessation Evidence",
                "summary": "Non-smoking status avoids tobacco risk loading and substantially lowers long-term cardiopulmonary claims expectation.",
            })

        bmi = float(profile.get("bmi", 25.0))
        if bmi >= 30.0:
            evidence.append({
                "factor": "Body Mass Index (BMI)",
                "observed": f"{bmi:.1f} kg/m^2 (Obese)",
                "status": "elevated_risk",
                "guideline": "WHO Obesity Classification",
                "summary": "BMI >= 30 is associated with elevated metabolic syndrome, osteoarthritis, and cardiovascular hospitalization risk.",
            })
        elif bmi >= 25.0:
            evidence.append({
                "factor": "Body Mass Index (BMI)",
                "observed": f"{bmi:.1f} kg/m^2 (Overweight)",
                "status": "moderate_risk",
                "guideline": "WHO Obesity Classification",
                "summary": "BMI 25.0-29.9 modestly elevates cardiometabolic risk; targeting < 25.0 reduces downstream claims exposure.",
            })
        else:
            evidence.append({
                "factor": "Body Mass Index (BMI)",
                "observed": f"{bmi:.1f} kg/m^2 (Normal)",
                "status": "favorable",
                "guideline": "WHO Healthy Weight Range",
                "summary": "BMI in 18.5-24.9 correlates with lower baseline chronic disease incidence.",
            })

        sbp = float(profile.get("systolic_bp", 120.0))
        dbp = float(profile.get("diastolic_bp", 80.0))
        if sbp >= 140.0 or dbp >= 90.0:
            evidence.append({
                "factor": "Blood Pressure",
                "observed": f"{sbp:.0f}/{dbp:.0f} mmHg (Stage 2 HTN)",
                "status": "elevated_risk",
                "guideline": "AHA / ACC Hypertension Guidelines",
                "summary": "BP >= 140/90 mmHg substantially elevates stroke, heart failure, and renal event risk; each 10 mmHg SBP drop lowers CVD events ~20%.",
            })
        elif sbp >= 130.0 or dbp >= 80.0:
            evidence.append({
                "factor": "Blood Pressure",
                "observed": f"{sbp:.0f}/{dbp:.0f} mmHg (Elevated / Stage 1)",
                "status": "moderate_risk",
                "guideline": "AHA / ACC Hypertension Guidelines",
                "summary": "BP 130-139 / 80-89 mmHg warrants lifestyle sodium reduction and regular aerobic conditioning.",
            })

        hba1c = float(profile.get("hba1c", 5.4))
        glucose = float(profile.get("fasting_glucose", 95.0))
        if hba1c >= 6.5 or glucose >= 126.0:
            evidence.append({
                "factor": "Glycemic Control (HbA1c / Glucose)",
                "observed": f"HbA1c {hba1c:.1f}% | Glucose {glucose:.0f} mg/dL",
                "status": "elevated_risk",
                "guideline": "ADA Standards of Medical Care",
                "summary": "HbA1c >= 6.5% or fasting glucose >= 126 mg/dL indicates diabetic range; 1% HbA1c reduction lowers microvascular complications ~35%.",
            })
        elif hba1c >= 5.7 or glucose >= 100.0:
            evidence.append({
                "factor": "Glycemic Control (HbA1c / Glucose)",
                "observed": f"HbA1c {hba1c:.1f}% | Glucose {glucose:.0f} mg/dL",
                "status": "moderate_risk",
                "guideline": "ADA Prediabetes Criteria",
                "summary": "Prediabetic markers respond strongly to 5-7% weight loss and >= 150 min/week physical activity.",
            })

        chol = float(profile.get("cholesterol", 185.0))
        trig = float(profile.get("triglycerides", 130.0))
        if chol >= 240.0 or trig >= 200.0:
            evidence.append({
                "factor": "Lipid Profile",
                "observed": f"Chol {chol:.0f} | TG {trig:.0f} mg/dL",
                "status": "elevated_risk",
                "guideline": "NCEP ATP III Lipid Guidelines",
                "summary": "High cholesterol (>= 240 mg/dL) or triglycerides (>= 200 mg/dL) accelerates atherosclerotic cardiovascular risk.",
            })

        activity = str(profile.get("physical_activity_level", "moderate")).lower()
        evidence.append({
            "factor": "Physical Activity",
            "observed": activity.capitalize(),
            "status": "favorable" if activity == "active" else ("elevated_risk" if activity == "sedentary" else "moderate_risk"),
            "guideline": "WHO Physical Activity Guidelines",
            "summary": "150-300 min/week of moderate-to-vigorous activity reduces all-cause mortality and metabolic claims risk by 20-30%.",
        })

        return evidence
