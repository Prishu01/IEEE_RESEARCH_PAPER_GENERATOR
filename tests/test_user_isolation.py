"""
Targeted Tests — Per-User Paper History & Ownership Isolation
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from app.api import auth as auth_module
from app.api import papers as papers_api
from app.services.paper_store import clear_memory_store, save_paper_record


def _make_record(paper_id: str, title: str, user_id: str) -> dict:
    return {
        "paper_id": paper_id,
        "user_id": user_id,
        "title": title,
        "created_at": "2026-11-29T10:00:00+00:00",
        "input_data": {
            "title": title,
            "authors": [{"name": "Test Author", "institution": "SISTec"}],
        },
        "paper": {
            "paper_id": paper_id,
            "title": title,
            "abstract": "Focused abstract for isolation verification.",
            "index_terms": ["Security", "Isolation"],
            "sections": [
                {"section_name": "I. Introduction", "content": "Intro citing [1]."},
                {"section_name": "II. Methodology", "content": "Method details [1]."},
            ],
            "references": [
                {
                    "ref_number": 1,
                    "title": "Tenant Isolation Patterns",
                    "authors": ["A. Researcher"],
                    "year": 2025,
                    "venue": "IEEE Security",
                }
            ],
            "figures": [],
            "docx_url": f"/papers/download/{paper_id}/docx",
            "latex_url": f"/papers/download/{paper_id}/latex",
            "pdf_url": f"/papers/download/{paper_id}/pdf",
            "markdown_url": f"/papers/download/{paper_id}/markdown",
        },
    }


def test_per_user_history_and_ownership_isolation():
    auth_module._MEMORY_USERS.clear()
    clear_memory_store()

    paper_a = str(uuid.uuid4())
    paper_b = str(uuid.uuid4())
    out_a = papers_api._OUTPUT_DIR / paper_a
    out_b = papers_api._OUTPUT_DIR / paper_b

    client = TestClient(main.app)
    try:
        with patch("app.api.auth.get_db", return_value=None), patch(
            "app.services.paper_store.get_db", return_value=None
        ), patch("app.services.history_service.get_db", return_value=None):
            res_a = client.post(
                "/api/auth/signup",
                json={
                    "full_name": "Alice Verma",
                    "email": "alice@sistec.ac.in",
                    "password": "passwordAlice123",
                    "affiliation": "SISTec",
                },
            )
            res_b = client.post(
                "/api/auth/signup",
                json={
                    "full_name": "Bob Sharma",
                    "email": "bob@sistec.ac.in",
                    "password": "passwordBob123",
                    "affiliation": "SISTec",
                },
            )
            assert res_a.status_code == 200
            assert res_b.status_code == 200

            token_a = res_a.json()["token"]
            user_a = res_a.json()["user"]["user_id"]
            token_b = res_b.json()["token"]
            user_b = res_b.json()["user"]["user_id"]

            asyncio.run(save_paper_record(paper_a, _make_record(paper_a, "Alice Private IEEE Paper", user_a)))
            asyncio.run(save_paper_record(paper_b, _make_record(paper_b, "Bob Private IEEE Paper", user_b)))

            # History is strictly scoped per signed-in user
            hist_a = client.get("/papers/history", headers={"Authorization": f"Bearer {token_a}"})
            assert hist_a.status_code == 200
            ids_a = [p["paper_id"] for p in hist_a.json()["papers"]]
            assert ids_a == [paper_a]

            hist_b = client.get("/papers/history", headers={"Authorization": f"Bearer {token_b}"})
            assert hist_b.status_code == 200
            ids_b = [p["paper_id"] for p in hist_b.json()["papers"]]
            assert ids_b == [paper_b]

            # Anonymous & guest callers see zero history
            hist_anon = client.get("/papers/history")
            assert hist_anon.status_code == 200
            assert hist_anon.json()["papers"] == []

            hist_guest = client.get("/papers/history", headers={"X-Guest-Session": "guest_session_123456"})
            assert hist_guest.status_code == 200
            assert hist_guest.json()["papers"] == []

            # User B cannot view, update, download, or delete User A's paper
            assert client.get(f"/papers/{paper_a}", headers={"Authorization": f"Bearer {token_b}"}).status_code == 403
            assert client.put(
                f"/papers/{paper_a}",
                headers={"Authorization": f"Bearer {token_b}"},
                json={"abstract": "Tampered"},
            ).status_code == 403
            assert client.delete(f"/papers/{paper_a}", headers={"Authorization": f"Bearer {token_b}"}).status_code == 403
            for fmt in ("pdf", "docx", "latex", "markdown"):
                assert (
                    client.get(
                        f"/papers/download/{paper_a}/{fmt}",
                        headers={"Authorization": f"Bearer {token_b}"},
                    ).status_code
                    == 403
                )

            # Unauthenticated callers get 401 on User A's paper & downloads
            assert client.get(f"/papers/{paper_a}").status_code == 401
            assert client.get(f"/papers/download/{paper_a}/pdf").status_code == 401

            # User A can view, download, and delete their own paper
            own_get = client.get(f"/papers/{paper_a}", headers={"Authorization": f"Bearer {token_a}"})
            assert own_get.status_code == 200
            assert own_get.json()["title"] == "Alice Private IEEE Paper"

            own_pdf = client.get(f"/papers/download/{paper_a}/pdf", headers={"Authorization": f"Bearer {token_a}"})
            assert own_pdf.status_code == 200
            assert own_pdf.content.startswith(b"%PDF")

            own_del = client.delete(f"/papers/{paper_a}", headers={"Authorization": f"Bearer {token_a}"})
            assert own_del.status_code == 200
            assert client.get("/papers/history", headers={"Authorization": f"Bearer {token_a}"}).json()["papers"] == []
    finally:
        clear_memory_store()
        auth_module._MEMORY_USERS.clear()
        shutil.rmtree(out_a, ignore_errors=True)
        shutil.rmtree(out_b, ignore_errors=True)
