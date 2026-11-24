"""
History Service
───────────────
CRUD operations for the papers collection in MongoDB.
Returns [] when MongoDB is unavailable.
"""

import logging
from typing import Optional

from app.core.database import get_db

logger = logging.getLogger(__name__)


async def list_papers(limit: int = 20, skip: int = 0) -> list[dict]:
    db = get_db()
    if db is None:
        return []
    try:
        cursor = db["papers"].find(
            {},
            {
                "_id": 1,
                "title": 1,
                "created_at": 1,
                "paper.docx_url": 1,
                "paper.latex_url": 1,
                "paper.pdf_url": 1,
            },
        ).sort("created_at", -1).skip(skip).limit(limit)
        docs = await cursor.to_list(length=limit)
        # Rename _id to paper_id
        for doc in docs:
            doc["paper_id"] = str(doc.pop("_id", ""))
        return docs
    except Exception as exc:
        logger.warning("list_papers error: %s", exc)
        return []


async def get_paper(paper_id: str) -> Optional[dict]:
    db = get_db()
    if db is None:
        return None
    try:
        doc = await db["papers"].find_one({"_id": paper_id})
        if doc:
            doc["paper_id"] = str(doc.pop("_id", ""))
        return doc
    except Exception as exc:
        logger.warning("get_paper error: %s", exc)
        return None


async def delete_paper(paper_id: str) -> bool:
    db = get_db()
    if db is None:
        return False
    try:
        result = await db["papers"].delete_one({"_id": paper_id})
        return result.deleted_count > 0
    except Exception as exc:
        logger.warning("delete_paper error: %s", exc)
        return False
