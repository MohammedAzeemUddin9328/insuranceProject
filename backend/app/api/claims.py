"""Claims API endpoints."""

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.auth import get_current_admin, get_current_user
from app.services.claim_service import ClaimService

router = APIRouter(prefix="/api/v1/claims", tags=["Claims"])
service = ClaimService()


class ClaimCreateRequest(BaseModel):
    user_id: str | None = None
    claim_type: Literal["hospitalization", "surgery", "dental", "other"]
    amount: float = Field(..., ge=0)
    status: Literal["submitted"] = "submitted"
    description: str


class ClaimStatusUpdateRequest(BaseModel):
    status: Literal["submitted", "approved", "rejected", "pending"]
    reviewer: str | None = None


@router.post("")
def create_claim(payload: ClaimCreateRequest, current_user: str = Depends(get_current_user)):
    claim = payload.model_dump()
    claim["user_id"] = current_user
    return service.create_claim(claim)


@router.get("")
def list_claims(limit: int = 20, current_user: str = Depends(get_current_user)):
    return {"items": service.list_claims(limit=limit, user_id=current_user)}


@router.patch("/{claim_id}/status")
def update_claim_status(
    claim_id: str,
    payload: ClaimStatusUpdateRequest,
    current_admin: str = Depends(get_current_admin),
):
    del current_admin
    return service.update_status(claim_id=claim_id, status=payload.status, reviewer=payload.reviewer)
