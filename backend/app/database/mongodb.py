"""
MongoDB connection helper (sync for now, async via motor later).
backend/app/database/mongodb.py:1
"""
import logging
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from app.config import settings

logger = logging.getLogger(__name__)

_client: MongoClient | None = None


def get_mongo_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=3000)
    return _client


def get_database():
    client = get_mongo_client()
    return client[settings.database_name]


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
