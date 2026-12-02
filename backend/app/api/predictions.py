"""Prediction-related API endpoints."""

from fastapi import APIRouter, Depends

from app.api.auth import get_current_user
from app.models.schemas import QuoteRequest, QuoteResponse
from app.services.premium_service import PremiumService
from app.services.quote_service import QuoteService
from app.services.risk_service import RiskService

router = APIRouter(prefix="/api/v1/predict", tags=["Predictions"])

premium_service = PremiumService()
risk_service = RiskService()
quote_service = QuoteService()


@router.post("/quote", response_model=QuoteResponse)
def create_quote(request: QuoteRequest, current_user: str = Depends(get_current_user)):
    """Generate a premium estimate and risk score using trained models."""
    profile = request.model_dump()
    premium = premium_service.predict(profile)
    risk_score = risk_service.predict(profile)

    response = QuoteResponse(
        status="success",
        premium_estimate=round(float(premium), 2),
        risk_score=round(float(risk_score), 4),
        explanation=(
            "Premium and risk score produced by trained synthetic models. "
            "This is a project demo model and not a real underwriting decision."
        ),
    )

    quote_service.save_quote({
        **profile,
        "user_id": current_user,
        "premium_estimate": response.premium_estimate,
        "risk_score": response.risk_score,
    })
    return response


@router.get("/history")
def get_quote_history(limit: int = 10, current_user: str = Depends(get_current_user)):
    """Return recent persisted quote entries."""
    return {"items": quote_service.get_history(limit=limit, user_id=current_user)}

