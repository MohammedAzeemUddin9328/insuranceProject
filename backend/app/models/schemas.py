"""Pydantic schemas for API request and response models."""

from typing import Literal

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


class QuoteResponse(BaseModel):
    status: str
    premium_estimate: float
    risk_score: float
    explanation: str
