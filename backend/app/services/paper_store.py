"""
Paper State Store
─────────────────
Persists generated papers and user edits:
  - Uses MongoDB when available (`storage_mode = "mongodb"`).
  - Falls back to a bounded in-memory OrderedDict (`max_items = 50`,
    `ttl_seconds = 86400` = 24 hours) when MongoDB is unavailable
    (`storage_mode = "temporary"`).
"""

from __future__ import annotations

import copy
import logging
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from app.core.database import get_db

logger = logging.getLogger(__name__)

MAX_MEMORY_PAPERS = 50
MEMORY_TTL_SECONDS = 86400  # 24 hours

# OrderedDict[paper_id, (expires_at_monotonic, record_dict)]
_MEMORY_STORE: "OrderedDict[str, tuple[float, Dict[str, Any]]]" = OrderedDict()


def is_valid_paper_id(paper_id: str) -> bool:
    """Validate that paper_id is a strict UUID4 (or safe test identifier without path chars)."""
    try:
        parsed = uuid.UUID(paper_id)
        return parsed.version == 4 and str(parsed) == paper_id.lower()
    except (ValueError, AttributeError):
        return False


def _evict_expired_and_cap(
    *,
    now: Optional[float] = None,
    max_items: int = MAX_MEMORY_PAPERS,
) -> None:
    cur = time.monotonic() if now is None else now
    expired_ids = [pid for pid, (exp, _rec) in _MEMORY_STORE.items() if exp <= cur]
    for pid in expired_ids:
        _MEMORY_STORE.pop(pid, None)
    while len(_MEMORY_STORE) > max_items:
        _MEMORY_STORE.popitem(last=False)


def clear_memory_store() -> None:
    _MEMORY_STORE.clear()


async def save_paper_record(
    paper_id: str,
    record: Dict[str, Any],
    *,
    ttl_seconds: int = MEMORY_TTL_SECONDS,
    max_items: int = MAX_MEMORY_PAPERS,
) -> str:
    """
    Save full paper state to MongoDB if connected, else to the capped 24h in-memory store.
    Returns storage_mode ("mongodb" | "temporary").
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = copy.deepcopy(record)
    payload.setdefault("created_at", now_iso)
    payload["updated_at"] = now_iso
    payload["paper_id"] = paper_id

    db = get_db()
    if db is not None:
        try:
            payload["storage_mode"] = "mongodb"
            if isinstance(payload.get("paper"), dict):
                payload["paper"]["storage_mode"] = "mongodb"
            doc = dict(payload)
            doc["_id"] = paper_id
            await db["papers"].replace_one({"_id": paper_id}, doc, upsert=True)
            # Mirror in memory as hot copy for fast local access
            _evict_expired_and_cap(max_items=max_items - 1)
            _MEMORY_STORE[paper_id] = (time.monotonic() + ttl_seconds, copy.deepcopy(payload))
            _MEMORY_STORE.move_to_end(paper_id)
            return "mongodb"
        except Exception as exc:
            logger.warning("MongoDB save failed (%s); using temporary in-memory store.", exc)

    payload["storage_mode"] = "temporary"
    if isinstance(payload.get("paper"), dict):
        payload["paper"]["storage_mode"] = "temporary"

    _evict_expired_and_cap(max_items=max_items)
    if paper_id in _MEMORY_STORE:
        _MEMORY_STORE.pop(paper_id)
    elif len(_MEMORY_STORE) >= max_items:
        _MEMORY_STORE.popitem(last=False)
    _MEMORY_STORE[paper_id] = (time.monotonic() + ttl_seconds, copy.deepcopy(payload))
    _MEMORY_STORE.move_to_end(paper_id)
    return "temporary"


async def get_paper_record(paper_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve stored paper record from MongoDB or in-memory store (respecting TTL)."""
    db = get_db()
    if db is not None:
        try:
            doc = await db["papers"].find_one({"_id": paper_id})
            if doc:
                doc["paper_id"] = str(doc.pop("_id", paper_id))
                doc["storage_mode"] = "mongodb"
                return doc
        except Exception as exc:
            logger.warning("MongoDB get failed (%s); checking in-memory store.", exc)

    _evict_expired_and_cap()
    entry = _MEMORY_STORE.get(paper_id)
    if entry is None:
        return None
    _exp, rec = entry
    _MEMORY_STORE.move_to_end(paper_id)
    return copy.deepcopy(rec)


async def delete_paper_record_from_store(paper_id: str) -> bool:
    """Remove paper record from MongoDB and/or in-memory store."""
    deleted = _MEMORY_STORE.pop(paper_id, None) is not None
    db = get_db()
    if db is not None:
        try:
            res = await db["papers"].delete_one({"_id": paper_id})
            deleted = deleted or (res.deleted_count > 0)
        except Exception as exc:
            logger.warning("MongoDB delete failed: %s", exc)
    return deleted


def list_memory_papers_for_user(
    user_id: str,
    limit: int = 20,
    skip: int = 0,
) -> list[Dict[str, Any]]:
    """Return strictly user-scoped paper summaries from in-memory fallback store."""
    if not user_id:
        return []
    _evict_expired_and_cap()
    matched = []
    for paper_id, (_exp, rec) in _MEMORY_STORE.items():
        if rec.get("user_id") != user_id:
            continue
        paper_obj = rec.get("paper") if isinstance(rec.get("paper"), dict) else {}
        matched.append(
            {
                "paper_id": paper_id,
                "title": rec.get("title") or paper_obj.get("title") or "Untitled Paper",
                "created_at": rec.get("created_at", ""),
                "paper": {
                    "docx_url": paper_obj.get("docx_url", f"/papers/download/{paper_id}/docx"),
                    "latex_url": paper_obj.get("latex_url", f"/papers/download/{paper_id}/latex"),
                    "pdf_url": paper_obj.get("pdf_url", f"/papers/download/{paper_id}/pdf"),
                },
            }
        )
    matched.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return matched[skip : skip + limit]
