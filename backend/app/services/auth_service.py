"""Authentication service with JWT support."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException
from jose import jwt
from passlib.context import CryptContext

from app.config import settings
from app.database.mongodb import get_database

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")


class AuthService:
    def __init__(self) -> None:
        self.collection_name = "users"

    def register(self, payload: dict[str, Any]) -> dict[str, Any]:
        db = get_database()
        email = payload["email"].lower().strip()
        existing = db[self.collection_name].find_one({"email": email})
        if existing:
            raise HTTPException(status_code=400, detail="User already exists")

        role = payload.get("role", "user").lower().strip() if payload.get("role") else "user"
        if role not in {"user", "admin"}:
            raise HTTPException(status_code=422, detail="Role must be user or admin")
        if role == "admin" and not settings.allow_admin_registration:
            raise HTTPException(status_code=403, detail="Admin registration is disabled")
        hashed_password = pwd_context.hash(payload["password"][:72])
        user = {
            "name": payload["name"],
            "email": email,
            "password_hash": hashed_password,
            "role": role,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        db[self.collection_name].insert_one(user)
        token = self._create_token(email)
        return {"id": str(user.get("_id", "unknown")), "name": user["name"], "email": email, "role": role, "token": token}

    def login(self, payload: dict[str, Any]) -> dict[str, Any]:
        db = get_database()
        email = payload["email"].lower().strip()
        user = db[self.collection_name].find_one({"email": email})
        if not user:
            raise HTTPException(status_code=401, detail="Invalid credentials")

        if not pwd_context.verify(payload["password"][:72], user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid credentials")

        token = self._create_token(email)
        return {"id": str(user.get("_id", "unknown")), "name": user["name"], "email": email, "role": user.get("role", "user"), "token": token}

    def decode_token(self, token: str) -> str:
        try:
            payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
        except jwt.ExpiredSignatureError as exc:
            raise HTTPException(status_code=401, detail="Token expired") from exc
        except jwt.JWTError as exc:
            raise HTTPException(status_code=401, detail="Invalid token") from exc

        email = payload.get("sub")
        if not email:
            raise HTTPException(status_code=401, detail="Invalid token")
        return email

    def _create_token(self, email: str) -> str:
        to_encode = {
            "sub": email,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes),
        }
        return jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)
