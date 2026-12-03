"""
MongoDB connection helper with automatic in-memory fallback for demo/offline mode.
backend/app/database/mongodb.py
"""
from __future__ import annotations

import copy
import logging
import re
from typing import Any

from bson import ObjectId
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

from app.config import settings

logger = logging.getLogger(__name__)

_client: MongoClient | None = None
_use_memory_fallback: bool | None = None


class _InsertOneResult:
    def __init__(self, inserted_id: Any) -> None:
        self.inserted_id = inserted_id


class _InMemoryCursor:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = [copy.deepcopy(item) for item in items]

    def sort(self, field: str, direction: int = -1) -> "_InMemoryCursor":
        reverse = direction == -1
        self._items.sort(key=lambda item: str(item.get(field, "")), reverse=reverse)
        return self

    def limit(self, count: int) -> "_InMemoryCursor":
        self._items = self._items[: max(0, count)]
        return self

    def __iter__(self):
        return iter(self._items)


def _matches_query(doc: dict[str, Any], query: dict[str, Any] | None) -> bool:
    if not query:
        return True
    for key, val in query.items():
        if key == "$or" and isinstance(val, list):
            if not any(_matches_query(doc, sub) for sub in val):
                return False
            continue
        doc_val = doc.get(key)
        if isinstance(val, dict):
            if "$regex" in val:
                flags = re.IGNORECASE if "i" in val.get("$options", "") else 0
                if not re.search(val["$regex"], str(doc_val or ""), flags):
                    return False
                continue
        if doc_val != val:
            return False
    return True


class _InMemoryCollection:
    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []

    def insert_one(self, payload: dict[str, Any]) -> _InsertOneResult:
        doc = copy.deepcopy(payload)
        if "_id" not in doc:
            doc["_id"] = ObjectId()
        self._items.append(doc)
        return _InsertOneResult(doc["_id"])

    def find_one(self, query: dict[str, Any] | None = None) -> dict[str, Any] | None:
        for item in self._items:
            if _matches_query(item, query):
                return copy.deepcopy(item)
        return None

    def find(self, query: dict[str, Any] | None = None) -> _InMemoryCursor:
        matched = [item for item in self._items if _matches_query(item, query)]
        return _InMemoryCursor(matched)

    def update_one(self, query: dict[str, Any], update: dict[str, Any]) -> None:
        for item in self._items:
            if _matches_query(item, query):
                if "$set" in update and isinstance(update["$set"], dict):
                    for k, v in update["$set"].items():
                        item[k] = copy.deepcopy(v)
                break

    def count_documents(self, query: dict[str, Any] | None = None) -> int:
        return sum(1 for item in self._items if _matches_query(item, query))


class _InMemoryDatabase:
    def __init__(self) -> None:
        self._collections: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        if name not in self._collections:
            self._collections[name] = _InMemoryCollection()
        return self._collections[name]


_in_memory_db = _InMemoryDatabase()


def get_mongo_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=1000)
    return _client


def ping_db() -> bool:
    try:
        client = get_mongo_client()
        client.admin.command("ping")
        return True
    except ConnectionFailure as e:
        logger.warning(f"MongoDB ping failed: {e}")
        return False
    except Exception as e:
        logger.warning(f"MongoDB ping error: {e}")
        return False


def get_database():
    global _use_memory_fallback
    if _use_memory_fallback is None:
        if ping_db():
            _use_memory_fallback = False
        else:
            logger.warning("MongoDB unavailable — using in-memory fallback database for demo.")
            _use_memory_fallback = True
    if _use_memory_fallback:
        return _in_memory_db
    client = get_mongo_client()
    return client[settings.database_name]
