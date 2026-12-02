"""MongoDB-backed models for project entities."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class UserRecord(BaseModel):
    id: str = Field(default_factory=lambda: "user_" + __import__("uuid").uuid4().hex[:8])
    name: str
    email: str
    age: int = Field(..., ge=0, le=120)
    city: str
    phone: str
    created_at: str | None = None


class ClaimRecord(BaseModel):
    id: str = Field(default_factory=lambda: "claim_" + __import__("uuid").uuid4().hex[:8])
    user_id: str
    claim_type: Literal["hospitalization", "surgery", "dental", "other"]
    amount: float = Field(..., ge=0)
    status: Literal["submitted", "approved", "rejected", "pending"] = "submitted"
    description: str
    created_at: str | None = None
