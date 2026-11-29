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


async def list_papers(
    user_id: Optional[str],
    limit: int = 20,
    skip: int = 0,
) -> list[dict]:
    if not user_id:
        return []

    from app.services.paper_store import list_memory_papers_for_user

    db = get_db()
    if db is None:
        return list_memory_papers_for_user(user_id, limit=limit, skip=skip)
    try:
        cursor = db["papers"].find(
            {"user_id": user_id},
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
        return list_memory_papers_for_user(user_id, limit=limit, skip=skip)


async def get_paper(paper_id: str) -> Optional[dict]:
    from app.services.paper_store import get_paper_record
    db = get_db()
    if db is not None:
        try:
            doc = await db["papers"].find_one({"_id": paper_id})
            if doc:
                doc["paper_id"] = str(doc.pop("_id", ""))
                return doc
        except Exception as exc:
            logger.warning("get_paper error: %s", exc)
    return await get_paper_record(paper_id)


async def delete_paper(paper_id: str) -> bool:
    from app.services.paper_store import delete_paper_record_from_store
    return await delete_paper_record_from_store(paper_id)
