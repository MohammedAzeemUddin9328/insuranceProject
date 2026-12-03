"""Prediction, connected health-risk assessment, simulation, and optimization API endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api.auth import get_current_user
from app.config import settings
from app.models.schemas import (
    CohortPoolRequest,
    QuoteRequest,
    QuoteResponse,
    ReverseOptimizeRequest,
    WhatIfRequest,
)
from app.services.anomaly_service import AnomalyService
from app.services.cohort_service import CohortService
from app.services.explanation_service import ExplanationService
from app.services.premium_service import PremiumService
from app.services.quote_service import QuoteService
from app.services.risk_service import RiskService

router = APIRouter(prefix="/api/v1/predict", tags=["Predictions"])
compat_router = APIRouter(tags=["Predictions"])

premium_service = PremiumService()
risk_service = RiskService()
cohort_service = CohortService()
anomaly_service = AnomalyService()
explanation_service = ExplanationService()
quote_service = QuoteService()


def _evaluate_core_pipeline(profile: dict[str, Any]) -> dict[str, Any]:
    """Run connected stages 1-4: Risk Assessment -> Cohort Analysis -> Anomaly Check -> Risk-Based Premium."""
    risk_info = risk_service.assess(profile)
    cohort_info = cohort_service.analyze(profile, assessed_risk=risk_info["risk_score"])
    anomaly_info = anomaly_service.inspect(profile)
    premium_info = premium_service.predict_detailed(
        profile,
        assessed_risk_score=risk_info["risk_score"],
        cohort_info=cohort_info,
    )
    return {
        **risk_info,
        "cohort": cohort_info,
        "anomaly": anomaly_info,
        **premium_info,
    }


def _run_full_assessment(profile: dict[str, Any], include_sensitivity: bool = True) -> QuoteResponse:
    core = _evaluate_core_pipeline(profile)
    explain_info = explanation_service.explain_assessment(
        premium_service.model,
        profile,
        assessed_risk_score=core["risk_score"],
        cohort_id=core["cohort"]["cohort_id"],
    )
    sensitivity = (
        explanation_service.run_sensitivity_analysis(profile, _evaluate_core_pipeline)
        if include_sensitivity
        else []
    )

    return QuoteResponse(
        status="success",
        premium_estimate=core["recommended_premium"],
        risk_score=core["risk_score"],
        explanation=explain_info["summary"],
        rf_premium_estimate=core["rf_estimate"],
        xgb_premium_estimate=core["xgb_estimate"],
        base_ensemble_estimate=core["base_ensemble_estimate"],
        monthly_equivalent=core["monthly_equivalent"],
        confidence_interval=core["confidence_interval"],
        risk_tier=core["risk_tier"],
        rf_risk_score=core["rf_risk_score"],
        xgb_risk_score=core["xgb_risk_score"],
        clinical_flags=core["clinical_flags"],
        risk_adjustment_pct=core["risk_adjustment_pct"],
        risk_adjustment_amount=core["risk_adjustment_amount"],
        recommended_plan_tier=core["recommended_plan_tier"],
        cohort=core["cohort"],
        anomaly=core["anomaly"],
        shap_explainability=explain_info["shap"],
        scientific_evidence=explain_info["scientific_evidence"],
        sensitivity=sensitivity,
        model_metrics={
            "premium": core.get("metrics", {}),
            "risk": risk_service.model.get("metrics", {}) if isinstance(risk_service.model, dict) else {},
        },
        disclaimer=settings.disclaimer,
    )


@router.post("/quote", response_model=QuoteResponse)
def create_quote(request: QuoteRequest, current_user: str = Depends(get_current_user)):
    """Generate a connected risk-assessed, cohort-informed, explainable premium quote."""
    profile = request.model_dump()
    response = _run_full_assessment(profile, include_sensitivity=True)

    quote_service.save_quote({
        **profile,
        "user_id": current_user,
        "premium_estimate": response.premium_estimate,
        "risk_score": response.risk_score,
        "risk_tier": response.risk_tier,
        "cohort_name": response.cohort.get("cohort_name", ""),
        "recommended_plan_tier": response.recommended_plan_tier,
    })
    return response


@router.post("/assess", response_model=QuoteResponse)
def assess_profile(request: QuoteRequest, current_user: str = Depends(get_current_user)):
    """Full health-risk assessment -> cohort analysis -> RF+XGBoost premium -> SHAP + sensitivity."""
    del current_user
    return _run_full_assessment(request.model_dump(), include_sensitivity=True)


@compat_router.post("/assess", response_model=QuoteResponse)
def compat_assess_profile(request: QuoteRequest, current_user: str = Depends(get_current_user)):
    """Report-aligned /assess route alias."""
    del current_user
    return _run_full_assessment(request.model_dump(), include_sensitivity=True)


@router.post("/what-if")
def simulate_what_if(request: WhatIfRequest, current_user: str = Depends(get_current_user)):
    """Conversational & multi-scenario What-If premium simulator."""
    del current_user
    scenarios = [s.model_dump() for s in request.scenarios]
    result = explanation_service.simulate_what_if(
        baseline_profile=request.baseline.model_dump(),
        scenarios=scenarios,
        evaluate_fn=_evaluate_core_pipeline,
        prompt_text=request.prompt,
    )
    return {"status": "success", "disclaimer": settings.disclaimer, **result}


@router.post("/reverse-optimize")
def reverse_optimize(request: ReverseOptimizeRequest, current_user: str = Depends(get_current_user)):
    """Find controllable health/lifestyle changes to achieve a target premium."""
    del current_user
    result = explanation_service.reverse_optimize(
        baseline_profile=request.baseline.model_dump(),
        target_premium=request.target_premium,
        evaluate_fn=_evaluate_core_pipeline,
    )
    return {"status": "success", "disclaimer": settings.disclaimer, **result}


@router.get("/cohorts")
def get_cohorts(current_user: str = Depends(get_current_user)):
    """Return discovered health risk cohorts and summary benchmarks."""
    del current_user
    return {"status": "success", "cohorts": cohort_service.list_cohorts()}


@router.post("/cohort-pool")
def simulate_cohort_pool(request: CohortPoolRequest, current_user: str = Depends(get_current_user)):
    """Simulate population risk pool economics before and after wellness intervention."""
    del current_user
    result = cohort_service.simulate_risk_pool(request.model_dump())
    return {"status": "success", "disclaimer": settings.disclaimer, **result}


@router.get("/history")
def get_quote_history(limit: int = 10, current_user: str = Depends(get_current_user)):
    """Return recent persisted quote entries."""
    return {"items": quote_service.get_history(limit=limit, user_id=current_user)}
