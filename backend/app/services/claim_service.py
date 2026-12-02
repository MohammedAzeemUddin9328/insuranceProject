"""Service layer for claim records stored in MongoDB."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import HTTPException
from bson import ObjectId

from app.database.mongodb import get_database
from app.models.database_models import ClaimRecord


class ClaimService:
    def __init__(self) -> None:
        self.collection_name = "claims"

    def create_claim(self, payload: dict) -> dict:
        db = get_database()
        claim = ClaimRecord(**payload)
        claim.created_at = datetime.now(timezone.utc).isoformat()
        db[self.collection_name].insert_one(claim.model_dump())
        return claim.model_dump()

    def list_claims(self, limit: int = 20, user_id: str | None = None):
        db = get_database()
        query = {"user_id": user_id} if user_id else {}
        records = list(db[self.collection_name].find(query).sort("created_at", -1).limit(limit))
        normalized = []
        for record in records:
            item = dict(record)
            item["id"] = item.get("id") or str(item.get("_id", ""))
            item.pop("_id", None)
            normalized.append(item)
        return normalized

    def update_status(self, claim_id: str, status: str, reviewer: str | None = None):
        db = get_database()
        query = {"id": claim_id}
        if ObjectId.is_valid(claim_id):
            query = {"$or": [{"id": claim_id}, {"_id": ObjectId(claim_id)}]}

        record = db[self.collection_name].find_one(query)
        if not record:
            raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")

        update = {"status": status}
        if reviewer is not None:
            update["reviewer"] = reviewer

        db[self.collection_name].update_one(query, {"$set": update})
        updated = db[self.collection_name].find_one(query)
        item = dict(updated)
        item["id"] = item.get("id") or str(item.get("_id", ""))
        item.pop("_id", None)
        return item
