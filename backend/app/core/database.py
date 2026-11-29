"""
MongoDB connection using Motor (async driver).
Falls back gracefully if MongoDB is not available.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional
from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

logger = logging.getLogger(__name__)

_client: Optional[AsyncIOMotorClient] = None


def _mask_mongo_uri(uri: str) -> str:
    return re.sub(r"://[^/@]+@", "://***:***@", uri or "")


def get_client() -> Optional[AsyncIOMotorClient]:
    return _client


async def connect_db() -> None:
    global _client
    try:
        kwargs: Dict[str, Any] = {"serverSelectionTimeoutMS": 5000}
        if settings.mongo_uri.startswith("mongodb+srv://"):
            try:
                import certifi
                kwargs["tlsCAFile"] = certifi.where()
            except ImportError:
                pass
        _client = AsyncIOMotorClient(settings.mongo_uri, **kwargs)
        # Verify connection
        await _client.admin.command("ping")
        try:
            await _client[settings.mongo_db_name]["papers"].create_index(
                [("user_id", 1), ("created_at", -1)]
            )
        except Exception as idx_exc:
            logger.warning("Could not create papers index: %s", idx_exc)
        logger.info("Connected to MongoDB at %s", _mask_mongo_uri(settings.mongo_uri))
    except Exception as exc:
        logger.warning("MongoDB not available (%s). History features disabled.", exc)
        _client = None


async def close_db() -> None:
    global _client
    if _client:
        _client.close()
        logger.info("MongoDB connection closed.")
        _client = None


def get_db():
    """Return the database handle, or None if not connected."""
    if _client is None:
        return None
    return _client[settings.mongo_db_name]
