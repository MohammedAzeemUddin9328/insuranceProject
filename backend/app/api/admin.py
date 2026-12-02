"""Admin-only endpoints."""

from fastapi import APIRouter, Depends

from app.api.auth import get_current_admin
from app.services.claim_service import ClaimService

router = APIRouter(prefix="/api/v1/admin", tags=["Admin"])
service = ClaimService()


@router.get("/claims")
def list_all_claims(limit: int = 20, current_admin: str = Depends(get_current_admin)):
    del current_admin
    return {"items": service.list_claims(limit=limit)}
