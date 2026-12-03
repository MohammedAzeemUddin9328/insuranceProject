"""Service layer for SHAP explainability, sensitivity, What-If simulator, and reverse optimization."""

from __future__ import annotations

import copy
import re
from typing import Any, Callable

from app.data.dataset import normalize_profile
from app.ml.explainability import ExplainabilityEngine
from app.ml.preprocessing import profile_to_dataframe


def parse_what_if_prompt(prompt_text: str, baseline: dict[str, Any]) -> dict[str, Any]:
    """Parse natural-language What-If instructions into structured profile overrides."""
    text = (prompt_text or "").lower().strip()
    overrides: dict[str, Any] = {}
    if not text:
        return overrides

    if any(phrase in text for phrase in ("quit smoking", "stop smoking", "non-smoker", "nonsmoker", "no smoking")):
        overrides["smoker"] = False
    elif any(phrase in text for phrase in ("start smoking", "become a smoker", "smoker=true")):
        overrides["smoker"] = True

    if any(w in text for w in ("active", "exercise regularly", "workout", "gym")):
        overrides["physical_activity_level"] = "active"
    elif "moderate activity" in text or "moderately active" in text:
        overrides["physical_activity_level"] = "moderate"
    elif "sedentary" in text or "inactive" in text:
        overrides["physical_activity_level"] = "sedentary"

    if any(p in text for p in ("stop drinking", "quit alcohol", "no alcohol")):
        overrides["alcohol_use"] = "none"
    elif "heavy alcohol" in text:
        overrides["alcohol_use"] = "heavy"

    bmi_match = re.search(r"bmi\s*(?:to|of|=|:)?\s*(\d+(?:\.\d+)?)", text)
    if bmi_match:
        overrides["bmi"] = max(15.0, min(55.0, float(bmi_match.group(1))))

    bp_match = re.search(r"(?:bp|blood pressure)\s*(?:to|of|=|:)?\s*(\d{2,3})\s*/\s*(\d{2,3})", text)
    if bp_match:
        overrides["systolic_bp"] = max(90.0, min(200.0, float(bp_match.group(1))))
        overrides["diastolic_bp"] = max(55.0, min(125.0, float(bp_match.group(2))))
    else:
        sbp_match = re.search(r"systolic(?:\s*bp)?\s*(?:to|of|=|:)?\s*(\d{2,3})", text)
        if sbp_match:
            overrides["systolic_bp"] = max(90.0, min(200.0, float(sbp_match.group(1))))

    hba1c_match = re.search(r"hba1c\s*(?:to|of|=|:)?\s*(\d+(?:\.\d+)?)", text)
    if hba1c_match:
        overrides["hba1c"] = max(4.3, min(12.0, float(hba1c_match.group(1))))

    glucose_match = re.search(r"(?:fasting\s*)?glucose\s*(?:to|of|=|:)?\s*(\d+(?:\.\d+)?)", text)
    if glucose_match:
        overrides["fasting_glucose"] = max(65.0, min(300.0, float(glucose_match.group(1))))

    chol_match = re.search(r"cholesterol\s*(?:to|of|=|:)?\s*(\d+(?:\.\d+)?)", text)
    if chol_match:
        overrides["cholesterol"] = max(120.0, min(350.0, float(chol_match.group(1))))

    trig_match = re.search(r"triglycerides\s*(?:to|of|=|:)?\s*(\d+(?:\.\d+)?)", text)
    if trig_match:
        overrides["triglycerides"] = max(50.0, min(450.0, float(trig_match.group(1))))

    # Relative phrasing e.g. "lose weight" if no explicit BMI given
    if "bmi" not in overrides and any(p in text for p in ("lose weight", "lower bmi", "reduce bmi", "healthy weight")):
        overrides["bmi"] = round(max(22.0, float(baseline.get("bmi", 26.0)) - 3.5), 1)
    if "systolic_bp" not in overrides and any(p in text for p in ("lower blood pressure", "reduce bp", "control bp")):
        overrides["systolic_bp"] = round(max(116.0, float(baseline.get("systolic_bp", 125.0)) - 15.0), 1)
        overrides["diastolic_bp"] = round(max(76.0, float(baseline.get("diastolic_bp", 82.0)) - 8.0), 1)
    if "hba1c" not in overrides and any(p in text for p in ("control diabetes", "lower hba1c", "reduce sugar", "lower glucose")):
        overrides["hba1c"] = round(max(5.4, float(baseline.get("hba1c", 6.0)) - 0.8), 2)
        overrides["fasting_glucose"] = round(max(90.0, float(baseline.get("fasting_glucose", 110.0)) - 22.0), 1)

    return overrides


class ExplanationService:
    def __init__(self) -> None:
        self.engine = ExplainabilityEngine()

    def explain_assessment(
        self,
        model_artifact: dict[str, Any] | None,
        profile: dict[str, Any],
        assessed_risk_score: float,
        cohort_id: int,
    ) -> dict[str, Any]:
        norm = normalize_profile(profile)
        df = profile_to_dataframe(norm)
        df["assessed_risk_score"] = float(assessed_risk_score)
        df["cohort_id"] = int(cohort_id)

        shap_data = {"method": "Heuristic Attribution", "base_value": 0.0, "contributions": [], "all_contributions": []}
        if isinstance(model_artifact, dict) and "xgb_model" in model_artifact:
            try:
                shap_data = self.engine.compute_shap_contributions(model_artifact, df, norm, top_k=8)
            except Exception:
                pass

        evidence = self.engine.build_scientific_evidence(norm)
        top_drivers = [
            f"{c['label']} ({'+' if c['impact_dollars'] >= 0 else '-'}${abs(c['impact_dollars']):,.0f})"
            for c in shap_data["contributions"][:3]
        ]
        summary_text = (
            f"Top cost drivers: {', '.join(top_drivers)}. " if top_drivers else ""
        ) + "Risk assessment and cohort placement feed directly into the ensemble (Random Forest + XGBoost) recommendation."

        return {
            "summary": summary_text,
            "shap": {
                "method": shap_data["method"],
                "base_value": shap_data["base_value"],
                "contributions": shap_data["contributions"],
            },
            "scientific_evidence": evidence,
        }

    def run_sensitivity_analysis(
        self,
        profile: dict[str, Any],
        evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Evaluate premium & risk sensitivity across key modifiable clinical parameters."""
        norm = normalize_profile(profile)
        base_eval = evaluate_fn(norm)
        base_prem = base_eval["recommended_premium"]
        base_risk = base_eval["risk_score"]

        probes: list[tuple[str, str, list[tuple[str, dict[str, Any]]]]] = [
            (
                "smoker",
                "Smoking Status",
                [("Non-Smoker", {"smoker": False}), ("Smoker", {"smoker": True})],
            ),
            (
                "bmi",
                "BMI",
                [
                    ("BMI 22 (Healthy)", {"bmi": 22.0}),
                    ("BMI 27 (Overweight)", {"bmi": 27.0}),
                    ("BMI 33 (Obese)", {"bmi": 33.0}),
                    ("BMI 38 (High Obese)", {"bmi": 38.0}),
                ],
            ),
            (
                "systolic_bp",
                "Systolic BP",
                [
                    ("115 mmHg (Normal)", {"systolic_bp": 115.0, "diastolic_bp": 75.0}),
                    ("130 mmHg (Stage 1)", {"systolic_bp": 130.0, "diastolic_bp": 84.0}),
                    ("150 mmHg (Stage 2)", {"systolic_bp": 150.0, "diastolic_bp": 95.0}),
                ],
            ),
            (
                "hba1c",
                "HbA1c (%)",
                [
                    ("5.3% (Normal)", {"hba1c": 5.3, "fasting_glucose": 90.0}),
                    ("6.0% (Prediabetic)", {"hba1c": 6.0, "fasting_glucose": 112.0}),
                    ("7.5% (Diabetic)", {"hba1c": 7.5, "fasting_glucose": 165.0}),
                ],
            ),
            (
                "physical_activity_level",
                "Physical Activity",
                [
                    ("Active", {"physical_activity_level": "active"}),
                    ("Moderate", {"physical_activity_level": "moderate"}),
                    ("Sedentary", {"physical_activity_level": "sedentary"}),
                ],
            ),
        ]

        results: list[dict[str, Any]] = []
        for param_key, param_label, points in probes:
            series: list[dict[str, Any]] = []
            for pt_label, overrides in points:
                cand = {**norm, **overrides}
                ev = evaluate_fn(cand)
                series.append({
                    "label": pt_label,
                    "premium": ev["recommended_premium"],
                    "delta_from_baseline": round(ev["recommended_premium"] - base_prem, 2),
                    "risk_score": ev["risk_score"],
                    "risk_delta": round(ev["risk_score"] - base_risk, 4),
                })
            prems = [p["premium"] for p in series]
            results.append({
                "parameter": param_key,
                "label": param_label,
                "swing_dollars": round(max(prems) - min(prems), 2),
                "points": series,
            })
        results.sort(key=lambda r: r["swing_dollars"], reverse=True)
        return results

    def simulate_what_if(
        self,
        baseline_profile: dict[str, Any],
        scenarios: list[dict[str, Any]],
        evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]],
        prompt_text: str | None = None,
    ) -> dict[str, Any]:
        """Run baseline + multi-scenario (or conversational prompt) What-If simulation."""
        base_norm = normalize_profile(baseline_profile)
        base_eval = evaluate_fn(base_norm)

        scenario_list = list(scenarios or [])
        if prompt_text and prompt_text.strip():
            parsed_overrides = parse_what_if_prompt(prompt_text, base_norm)
            scenario_list.insert(
                0,
                {
                    "name": "Conversational Goal Scenario",
                    "prompt": prompt_text.strip(),
                    "overrides": parsed_overrides,
                },
            )

        comparisons: list[dict[str, Any]] = []
        for idx, sc in enumerate(scenario_list):
            name = sc.get("name") or f"Scenario {idx + 1}"
            overrides = sc.get("overrides") or {}
            cand = normalize_profile({**base_norm, **overrides})
            cand_eval = evaluate_fn(cand)

            changed_fields = {
                k: {"from": base_norm.get(k), "to": cand.get(k)}
                for k in cand
                if cand.get(k) != base_norm.get(k)
            }
            prem_delta = round(cand_eval["recommended_premium"] - base_eval["recommended_premium"], 2)
            comparisons.append({
                "name": name,
                "applied_changes": changed_fields,
                "premium_estimate": cand_eval["recommended_premium"],
                "premium_delta": prem_delta,
                "annual_savings": round(-prem_delta, 2),
                "risk_score": cand_eval["risk_score"],
                "risk_delta": round(cand_eval["risk_score"] - base_eval["risk_score"], 4),
                "risk_tier": cand_eval["risk_tier"],
                "cohort_name": cand_eval["cohort"]["cohort_name"],
            })

        return {
            "baseline": {
                "premium_estimate": base_eval["recommended_premium"],
                "risk_score": base_eval["risk_score"],
                "risk_tier": base_eval["risk_tier"],
                "cohort_name": base_eval["cohort"]["cohort_name"],
            },
            "scenarios": comparisons,
        }

    def reverse_optimize(
        self,
        baseline_profile: dict[str, Any],
        target_premium: float,
        evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Find controllable health/lifestyle adjustments to reach or approach target_premium."""
        base_norm = normalize_profile(baseline_profile)
        base_eval = evaluate_fn(base_norm)
        base_prem = base_eval["recommended_premium"]

        # Define ordered, medically realistic controllable interventions (never modifies age, sex, children, region)
        candidate_steps: list[tuple[str, str, dict[str, Any]]] = []
        if base_norm["smoker"]:
            candidate_steps.append(("smoking_cessation", "Complete smoking cessation program", {"smoker": False}))
        if base_norm["physical_activity_level"] != "active":
            candidate_steps.append(("regular_exercise", "Increase physical activity to Active (150+ min/wk)", {"physical_activity_level": "active"}))
        if base_norm["bmi"] > 24.5:
            target_bmi = round(max(22.5, base_norm["bmi"] - 4.0), 1)
            candidate_steps.append(("weight_management", f"Reduce BMI from {base_norm['bmi']} to {target_bmi}", {"bmi": target_bmi}))
            if base_norm["bmi"] > 29.0:
                candidate_steps.append(("intensive_weight_loss", f"Target healthy BMI 24.0 (from {base_norm['bmi']})", {"bmi": 24.0}))
        if base_norm["systolic_bp"] > 122.0 or base_norm["diastolic_bp"] > 82.0:
            candidate_steps.append((
                "bp_control",
                "Control blood pressure toward 118/78 mmHg",
                {"systolic_bp": 118.0, "diastolic_bp": 78.0},
            ))
        if base_norm["hba1c"] > 5.6 or base_norm["fasting_glucose"] > 98.0:
            candidate_steps.append((
                "glycemic_control",
                "Lower HbA1c toward 5.4% & fasting glucose toward 92 mg/dL",
                {"hba1c": 5.4, "fasting_glucose": 92.0},
            ))
        if base_norm["cholesterol"] > 195.0 or base_norm["triglycerides"] > 145.0:
            candidate_steps.append((
                "lipid_optimization",
                "Optimize lipids (Cholesterol <= 180, Triglycerides <= 125)",
                {"cholesterol": 180.0, "triglycerides": 125.0},
            ))
        if base_norm["alcohol_use"] != "none":
            candidate_steps.append(("alcohol_reduction", "Eliminate or minimize alcohol intake", {"alcohol_use": "none"}))

        # Greedy path: iteratively add the step with greatest savings until target_premium is met
        current = copy.deepcopy(base_norm)
        remaining = list(candidate_steps)
        greedy_actions: list[str] = []
        current_eval = base_eval

        while remaining and current_eval["recommended_premium"] > target_premium:
            best_idx = -1
            best_eval = current_eval
            best_cand = current
            for i, (_, _, overrides) in enumerate(remaining):
                cand = normalize_profile({**current, **overrides})
                ev = evaluate_fn(cand)
                if ev["recommended_premium"] < best_eval["recommended_premium"]:
                    best_eval = ev
                    best_idx = i
                    best_cand = cand
            if best_idx == -1:
                break
            _, desc, _ = remaining.pop(best_idx)
            greedy_actions.append(desc)
            current = best_cand
            current_eval = best_eval

        # Also evaluate single-best lever and full optimal wellness plan
        plans: list[dict[str, Any]] = []

        if candidate_steps:
            # Best single action
            single_best = None
            for _, desc, overrides in candidate_steps:
                cand = normalize_profile({**base_norm, **overrides})
                ev = evaluate_fn(cand)
                if single_best is None or ev["recommended_premium"] < single_best["projected_premium"]:
                    single_best = {
                        "plan_name": "Minimal-Effort Single Action",
                        "actions": [desc],
                        "projected_premium": ev["recommended_premium"],
                        "savings": round(base_prem - ev["recommended_premium"], 2),
                        "projected_risk_score": ev["risk_score"],
                        "projected_risk_tier": ev["risk_tier"],
                        "projected_cohort": ev["cohort"]["cohort_name"],
                        "target_achieved": ev["recommended_premium"] <= target_premium,
                        "gap_to_target": round(max(0.0, ev["recommended_premium"] - target_premium), 2),
                    }
            if single_best:
                plans.append(single_best)

        if greedy_actions:
            plans.append({
                "plan_name": "Target-Seeking Stepwise Plan",
                "actions": greedy_actions,
                "projected_premium": current_eval["recommended_premium"],
                "savings": round(base_prem - current_eval["recommended_premium"], 2),
                "projected_risk_score": current_eval["risk_score"],
                "projected_risk_tier": current_eval["risk_tier"],
                "projected_cohort": current_eval["cohort"]["cohort_name"],
                "target_achieved": current_eval["recommended_premium"] <= target_premium,
                "gap_to_target": round(max(0.0, current_eval["recommended_premium"] - target_premium), 2),
            })

        # Full optimal controllable plan
        full_overrides: dict[str, Any] = {}
        full_actions: list[str] = []
        for _, desc, overrides in candidate_steps:
            full_overrides.update(overrides)
            full_actions.append(desc)
        if full_overrides:
            opt_cand = normalize_profile({**base_norm, **full_overrides})
            opt_eval = evaluate_fn(opt_cand)
            plans.append({
                "plan_name": "Comprehensive Clinical Wellness Plan",
                "actions": full_actions,
                "projected_premium": opt_eval["recommended_premium"],
                "savings": round(base_prem - opt_eval["recommended_premium"], 2),
                "projected_risk_score": opt_eval["risk_score"],
                "projected_risk_tier": opt_eval["risk_tier"],
                "projected_cohort": opt_eval["cohort"]["cohort_name"],
                "target_achieved": opt_eval["recommended_premium"] <= target_premium,
                "gap_to_target": round(max(0.0, opt_eval["recommended_premium"] - target_premium), 2),
            })

        return {
            "baseline_premium": base_prem,
            "baseline_risk_score": base_eval["risk_score"],
            "target_premium": round(float(target_premium), 2),
            "achievable": any(p["target_achieved"] for p in plans),
            "uncontrollable_factors_preserved": ["age", "sex", "children", "region", "chronic_conditions"],
            "plans": plans,
        }
