"""
MongoDB connection using Motor (async driver).
Falls back gracefully if MongoDB is not available.
"""

from __future__ import annotations

import logging
from typing import Optional
from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

logger = logging.getLogger(__name__)

_client: Optional[AsyncIOMotorClient] = None


def get_client() -> Optional[AsyncIOMotorClient]:
    return _client


async def connect_db() -> None:
    global _client
    try:
        _client = AsyncIOMotorClient(settings.mongo_uri, serverSelectionTimeoutMS=3000)
        # Verify connection
        await _client.admin.command("ping")
        logger.info("Connected to MongoDB at %s", settings.mongo_uri)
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
