"""User API endpoints."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.auth import get_current_user
from app.services.user_service import UserService

router = APIRouter(prefix="/api/v1/users", tags=["Users"])
service = UserService()


class UserCreateRequest(BaseModel):
    name: str
    email: str
    age: int
    city: str
    phone: str


@router.post("")
def create_user(payload: UserCreateRequest, current_user: str = Depends(get_current_user)):
    del current_user
    return service.create_user(payload.model_dump())


@router.get("")
def list_users(limit: int = 20, current_user: str = Depends(get_current_user)):
    del current_user
    return {"items": service.list_users(limit=limit)}
