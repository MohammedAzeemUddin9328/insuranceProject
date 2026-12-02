"""MongoDB-backed quote persistence service."""

from __future__ import annotations

from datetime import datetime, timezone

from app.database.mongodb import get_database


class QuoteService:
    """Store and list quote records in MongoDB."""

    def __init__(self) -> None:
        self.collection_name = "quotes"

    def save_quote(self, payload: dict) -> dict:
        db = get_database()
        record = {
            **payload,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "saved",
        }
        db[self.collection_name].insert_one(record)
        return {"status": "saved", "record": record}

    def get_history(self, limit: int = 10, user_id: str | None = None):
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
