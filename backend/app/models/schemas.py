"""Pydantic schemas for API request and response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthCheckResponse(BaseModel):
    status: str
    app: str
    version: str
    env: str
    disclaimer: str


class QuoteRequest(BaseModel):
    age: int = Field(..., ge=18, le=100)
    sex: Literal["male", "female"]
    bmi: float = Field(..., ge=10.0, le=60.0)
    children: int = Field(..., ge=0, le=10)
    smoker: bool
    region: Literal["northeast", "northwest", "southeast", "southwest"]

    # Clinical & Lifestyle EHR parameters (defaults preserve 6-field compatibility)
    systolic_bp: float = Field(120.0, ge=80.0, le=240.0)
    diastolic_bp: float = Field(80.0, ge=45.0, le=150.0)
    fasting_glucose: float = Field(95.0, ge=50.0, le=400.0)
    hba1c: float = Field(5.4, ge=3.5, le=15.0)
    cholesterol: float = Field(185.0, ge=80.0, le=450.0)
    triglycerides: float = Field(130.0, ge=30.0, le=700.0)
    physical_activity_level: Literal["sedentary", "moderate", "active"] = "moderate"
    alcohol_use: Literal["none", "moderate", "heavy"] = "none"
    chronic_conditions: int = Field(0, ge=0, le=10)


HealthProfileRequest = QuoteRequest


class QuoteResponse(BaseModel):
    status: str
    premium_estimate: float
    risk_score: float
    explanation: str

    # Extended connected assessment outputs
    rf_premium_estimate: float = 0.0
    xgb_premium_estimate: float = 0.0
    base_ensemble_estimate: float = 0.0
    monthly_equivalent: float = 0.0
    confidence_interval: dict[str, float] = Field(default_factory=dict)

    risk_tier: str = "Moderate"
    rf_risk_score: float = 0.0
    xgb_risk_score: float = 0.0
    clinical_flags: list[str] = Field(default_factory=list)
    risk_adjustment_pct: float = 0.0
    risk_adjustment_amount: float = 0.0
    recommended_plan_tier: str = "Standard Balanced Plan"

    cohort: dict[str, Any] = Field(default_factory=dict)
    anomaly: dict[str, Any] = Field(default_factory=dict)
    shap_explainability: dict[str, Any] = Field(default_factory=dict)
    scientific_evidence: list[dict[str, Any]] = Field(default_factory=list)
    sensitivity: list[dict[str, Any]] = Field(default_factory=list)
    model_metrics: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str = ""


class WhatIfScenarioInput(BaseModel):
    name: str = "Scenario"
    overrides: dict[str, Any] = Field(default_factory=dict)


class WhatIfRequest(BaseModel):
    baseline: QuoteRequest
    prompt: str | None = None
    scenarios: list[WhatIfScenarioInput] = Field(default_factory=list)


class ReverseOptimizeRequest(BaseModel):
    baseline: QuoteRequest
    target_premium: float = Field(..., ge=500.0, le=100000.0)


class CohortPoolRequest(BaseModel):
    pool_size: int = Field(1000, ge=50, le=10000)
    smoker_rate: float = Field(0.20, ge=0.0, le=0.80)
    sedentary_rate: float = Field(0.32, ge=0.0, le=0.90)
    wellness_adoption_rate: float = Field(0.35, ge=0.0, le=1.0)
    expense_loading_pct: float = Field(0.15, ge=0.0, le=0.50)
