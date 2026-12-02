"""Service layer for user records stored in MongoDB."""

from __future__ import annotations

from datetime import datetime, timezone

from app.database.mongodb import get_database
from app.models.database_models import UserRecord


class UserService:
    def __init__(self) -> None:
        self.collection_name = "users"

    def create_user(self, payload: dict) -> dict:
        db = get_database()
        user = UserRecord(**payload)
        user.created_at = datetime.now(timezone.utc).isoformat()
        db[self.collection_name].insert_one(user.model_dump())
        return user.model_dump()

    def list_users(self, limit: int = 20):
        db = get_database()
        records = list(db[self.collection_name].find().sort("created_at", -1).limit(limit))
        normalized = []
        for record in records:
            item = dict(record)
            item["id"] = str(item.pop("_id", item.get("id")))
            normalized.append(item)
        return normalized
