"""
Targeted Test — On-Demand Export Recovery When Disk Files Are Missing (Ephemeral Cloud Storage)
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from app.api import papers as papers_api
from app.services.paper_store import clear_memory_store, save_paper_record


def test_downloads_recover_missing_files_from_stored_record(tmp_path):
    """If outputs/<paper_id> is wiped (e.g. Render restart/redeploy), downloads rebuild cleanly from DB."""
    clear_memory_store()
    paper_id = str(uuid.uuid4())
    record = {
        "paper_id": paper_id,
        "title": "Ephemeral Disk Recovery Test",
        "input_data": {
            "title": "Ephemeral Disk Recovery Test",
            "authors": [{"name": "Asha Nair", "institution": "SISTec"}],
        },
        "paper": {
            "paper_id": paper_id,
            "title": "Ephemeral Disk Recovery Test",
            "abstract": "This study evaluates automatic export recovery when temporary container files expire.",
            "index_terms": ["Cloud", "Recovery"],
            "sections": [
                {"section_name": "I. Introduction", "content": "Introduction text citing [1]."},
                {"section_name": "II. Methodology", "content": "Method details [1]."},
            ],
            "references": [
                {
                    "ref_number": 1,
                    "title": "Cloud Persistence Patterns",
                    "authors": ["A. Roy"],
                    "year": 2024,
                    "venue": "IEEE Cloud",
                }
            ],
            "figures": [],
        },
    }

    real_out_dir = papers_api._OUTPUT_DIR / paper_id
    if real_out_dir.exists():
        shutil.rmtree(real_out_dir, ignore_errors=True)

    client = TestClient(main.app)
    try:
        with patch("app.services.paper_store.get_db", return_value=None):
            asyncio.run(save_paper_record(paper_id, record))

            # Ensure files do NOT exist on disk initially
            assert not (real_out_dir / f"{paper_id}.pdf").exists()

            r_pdf = client.get(f"/papers/download/{paper_id}/pdf")
            assert r_pdf.status_code == 200
            assert len(r_pdf.content) > 500
            assert r_pdf.content.startswith(b"%PDF")

            r_docx = client.get(f"/papers/download/{paper_id}/docx")
            assert r_docx.status_code == 200
            assert len(r_docx.content) > 1000

            r_latex = client.get(f"/papers/download/{paper_id}/latex")
            assert r_latex.status_code == 200
            assert len(r_latex.content) > 500

            r_md = client.get(f"/papers/download/{paper_id}/markdown")
            assert r_md.status_code == 200
            assert b"Ephemeral Disk Recovery Test" in r_md.content
    finally:
        clear_memory_store()
        if real_out_dir.exists():
            shutil.rmtree(real_out_dir, ignore_errors=True)
