"""Authentication endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.database.mongodb import get_database
from app.services.auth_service import AuthService

router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])
# Support both /api/v1/auth and /api/auth for compatibility
compat_router = APIRouter(prefix="/api/auth", tags=["Auth"])
service = AuthService()
security = HTTPBearer(auto_error=False)


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = "user"


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


def _register_impl(payload: RegisterRequest):
    return service.register(payload.model_dump())


def _login_impl(payload: LoginRequest):
    return service.login(payload.model_dump())


def _me_impl(current_user: str):
    db = get_database()
    user = db["users"].find_one({"email": current_user.lower().strip()})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "id": str(user.get("_id", current_user)),
        "name": user.get("name", ""),
        "email": user.get("email", current_user),
        "role": user.get("role", "user"),
        "created_at": user.get("created_at"),
    }


def _logout_impl():
    return {"status": "success", "message": "Logged out successfully"}


@router.post("/register")
def register_user(payload: RegisterRequest):
    return _register_impl(payload)


@router.post("/login")
def login_user(payload: LoginRequest):
    return _login_impl(payload)


@router.get("/me")
def get_me(current_user: str = Depends(lambda c=Depends(security): get_current_user(c))):
    return _me_impl(current_user)


@router.post("/logout")
def logout_user(current_user: str = Depends(lambda c=Depends(security): get_current_user(c))):
    return _logout_impl()


# Compat routes (no version prefix)
@compat_router.post("/register")
def compat_register(payload: RegisterRequest):
    return _register_impl(payload)


@compat_router.post("/login")
def compat_login(payload: LoginRequest):
    return _login_impl(payload)


@compat_router.get("/me")
def compat_me(current_user: str = Depends(lambda c=Depends(security): get_current_user(c))):
    return _me_impl(current_user)


@compat_router.post("/logout")
def compat_logout(current_user: str = Depends(lambda c=Depends(security): get_current_user(c))):
    return _logout_impl()


def get_current_user(credentials: HTTPAuthorizationCredentials | None = Depends(security)) -> str:
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail="Missing or invalid authorization header")
    return service.decode_token(credentials.credentials)


def get_current_admin(credentials: HTTPAuthorizationCredentials | None = Depends(security)) -> str:
    email = get_current_user(credentials)
    db = get_database()
    user = db["users"].find_one({"email": email.lower().strip()})
    if not user or user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return email

