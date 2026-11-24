"""
Phase C Tests — Section Editor, Single-Source-of-Truth Saving, Regeneration,
User-Edit Protection ('accuracy 91.2%'), and Temporary In-Memory TTL Store
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
import zipfile
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import docx
from fastapi.testclient import TestClient

import main
from app.schemas.paper import (
    DraftSection,
    GeneratedPaperResponse,
    PaperReference,
    ResearchPaperInput,
    ReviewerOutput,
)
from app.services import paper_store


def _seed_paper_record(paper_id: str) -> ResearchPaperInput:
    inp = ResearchPaperInput(
        title="Grounded Sensor Anomaly Screening",
        problem_statement="Field sensors suffer intermittent noise and false triggers in rural sites.",
        description="A lightweight time-series workflow for distributed sensor anomaly screening.",
        technologies=["Python", "SciPy"],
        dataset="SensorBench-100",
        methodology="Time-series segments from SensorBench-100 are filtered in SciPy and Python as shown in Fig. 1.",
        results=None,
    )
    refs = [
        PaperReference(ref_number=1, title="Ref One Signal Processing", authors=["A. Roy"], year=2022, source_api="openalex"),
        PaperReference(ref_number=2, title="Ref Two Edge Filtering", authors=["B. Lee"], year=2023, source_api="arxiv"),
        PaperReference(ref_number=3, title="Ref Three Spectral Faults", authors=["C. Tan"], year=2024, source_api="crossref"),
    ]
    sections = [
        DraftSection(section_name="I. Introduction", content="Sensor anomalies motivate filtering [1].", is_placeholder=False),
        DraftSection(section_name="II. Related Work", content="Prior work [2] and [3] studied wavelets.", is_placeholder=False),
        DraftSection(section_name="III. Methodology", content="Python and SciPy process SensorBench-100 as shown in Fig. 1.", is_placeholder=False),
        DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: accuracy value].", is_placeholder=True),
        DraftSection(section_name="VI. Conclusion", content="Concludes architecture pending evaluation.", is_placeholder=False),
    ]
    abstract = " ".join(["summary"] * 110) + ". Uses Python and SciPy [1]. Metrics remain [TO BE FILLED: accuracy value]."
    resp = GeneratedPaperResponse(
        paper_id=paper_id,
        title=inp.title,
        abstract=abstract,
        index_terms=["sensors", "SciPy"],
        sections=sections,
        references=refs,
        reviewer_report=ReviewerOutput(passed=True, warnings=[]),
        storage_mode="temporary",
        original_abstract=abstract,
        original_sections=[s.model_copy(deep=True) for s in sections],
    )
    asyncio.run(
        paper_store.save_paper_record(
            paper_id,
            {
                "paper_id": paper_id,
                "title": inp.title,
                "input_data": inp.model_dump(),
                "paper": resp.model_dump(),
                "original_abstract": abstract,
                "original_sections": [s.model_dump() for s in sections],
                "original_references": [r.model_dump() for r in refs],
                "all_references": [r.model_dump() for r in refs],
            },
        )
    )
    return inp


def test_user_edit_accuracy_survives_unchanged_in_all_exports_with_reviewer_info():
    """
    A user edit containing 'accuracy 91.2%' must NEVER be rewritten by grounding,
    must survive saving in all exports (.docx, .tex, .pdf), and must appear as an
    informational reviewer note ('User-provided') rather than blocking errors.
    """
    paper_id = str(uuid.uuid4())
    _seed_paper_record(paper_id)
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id

    try:
        with patch("app.services.paper_store.get_db", return_value=None):
            client = TestClient(main.app)
            get_resp = client.get(f"/papers/{paper_id}")
            assert get_resp.status_code == 200

            current_paper = get_resp.json()["paper"]
            updated_sections = list(current_paper["sections"])
            updated_sections[3]["content"] = "Experimental test evaluation reached accuracy 91.2% across all held-out traces."
            updated_sections[3]["user_edited"] = True

            put_resp = client.put(
                f"/papers/{paper_id}",
                json={
                    "abstract": current_paper["abstract"],
                    "sections": updated_sections,
                    "edited_sections": ["V. Results and Discussion"],
                },
            )
            assert put_resp.status_code == 200, put_resp.text
            saved = put_resp.json()

            # 1. Exact user-typed text survives untouched (never replaced with [TO BE FILLED])
            res_sec = saved["sections"][3]
            assert "accuracy 91.2%" in res_sec["content"]
            assert res_sec["user_edited"] is True
            assert saved["storage_mode"] == "temporary"

            # 2. Reviewer emits a user-provided info note (not an error!)
            assert saved["reviewer_report"]["passed"] is True
            info_msgs = [
                w["message"] for w in saved["reviewer_report"]["warnings"]
                if w["severity"] == "info"
            ]
            assert any("User-provided" in m and "91.2%" in m for m in info_msgs), (
                f"Expected user-provided info note for 91.2%, got: {saved['reviewer_report']['warnings']}"
            )
            err_msgs = [
                w["message"] for w in saved["reviewer_report"]["warnings"]
                if w["severity"] == "error" and "91.2%" in w["message"]
            ]
            assert not err_msgs, f"User-edited 91.2% should not fail Review: {err_msgs}"

            # 3. Single source of truth across DOCX, LaTeX, and PDF exports
            docx_file = out_dir / f"{paper_id}.docx"
            tex_file = out_dir / f"{paper_id}.tex"
            pdf_file = out_dir / f"{paper_id}.pdf"
            assert docx_file.exists() and tex_file.exists() and pdf_file.exists()

            doc_obj = docx.Document(str(docx_file))
            docx_text = "\n".join(p.text for p in doc_obj.paragraphs)
            assert "accuracy 91.2%" in docx_text

            tex_text = tex_file.read_text(encoding="utf-8")
            assert r"accuracy 91.2\%" in tex_text

            raw_pdf = pdf_file.read_bytes()
            chunks = [raw_pdf.decode("latin-1", errors="ignore")]
            for m in re.finditer(rb"stream[\r\n]*(.*?)endstream", raw_pdf, re.DOTALL):
                s_bytes = m.group(1).strip()
                dec = None
                try:
                    dec = zlib.decompress(s_bytes)
                except Exception:
                    try:
                        raw85 = s_bytes[:-2] if s_bytes.endswith(b"~>") else s_bytes
                        dec = zlib.decompress(base64.a85decode(raw85, adobe=False))
                    except Exception:
                        pass
                if dec is not None:
                    text_ops = dec.decode("latin-1", errors="ignore")
                    chunks.append(text_ops)
                    chunks.append("".join(re.findall(r"\(([^()]*)\)", text_ops)))
            pdf_text = "\n".join(chunks)
            assert "91.2%" in pdf_text
    finally:
        paper_store.clear_memory_store()
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)


def test_edit_renumbers_citations_drops_uncited_and_regenerate_grounds_only_target():
    """
    Editing citations renumbers them by first appearance and drops uncited refs;
    regenerating one section grounds ONLY the regenerated text via Fact Sheet without
    touching the user's edited section.
    """
    paper_id = str(uuid.uuid4())
    _seed_paper_record(paper_id)
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id

    try:
        with patch("app.services.paper_store.get_db", return_value=None):
            client = TestClient(main.app)
            rec = client.get(f"/papers/{paper_id}").json()["paper"]

            # Reorder citations: cite [3] first in Abstract, cite [1] in Intro, drop [2] entirely
            edited_secs = list(rec["sections"])
            edited_secs[0]["content"] = "Sensor anomalies motivate filtering [1]."
            edited_secs[1]["content"] = "Related studies covered earlier filtering."  # drops [2] and [3]
            edited_secs[3]["content"] = "User benchmark recorded accuracy 91.2% cleanly."
            edited_secs[3]["user_edited"] = True

            put_resp = client.put(
                f"/papers/{paper_id}",
                json={
                    "abstract": "Summary cites [3] first. " + rec["abstract"],
                    "sections": edited_secs,
                    "edited_sections": ["V. Results and Discussion", "II. Related Work"],
                },
            )
            assert put_resp.status_code == 200
            saved = put_resp.json()

            # [3] appeared first -> becomes [1] (Ref Three); [1] appeared second -> becomes [2] (Ref One); Ref Two dropped!
            ref_titles = [r["title"] for r in saved["references"]]
            assert ref_titles == ["Ref Three Spectral Faults", "Ref One Signal Processing"], f"Got: {ref_titles}"
            assert [r["ref_number"] for r in saved["references"]] == [1, 2]
            assert "Summary cites [1] first." in saved["abstract"]

            # Regenerate ONLY II. Related Work with mocked LLM inventing 99.8% and PyTorch
            fake_regen = json.dumps({
                "section_name": "II. Related Work",
                "content": "Prior filtering [2] using PyTorch achieved 99.8% sensitivity.",
                "is_placeholder": False,
            })
            with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=fake_regen):
                reg_resp = client.post(
                    f"/papers/{paper_id}/regenerate-section",
                    json={"section_name": "II. Related Work"},
                )
            assert reg_resp.status_code == 200
            after_regen = reg_resp.json()

            rw = after_regen["sections"][1]
            assert rw["user_edited"] is False
            assert "PyTorch" not in rw["content"] and "99.8%" not in rw["content"]
            assert "[TO BE FILLED:" in rw["content"]

            # Meanwhile user's Results edit 'accuracy 91.2%' remains 100% untouched!
            assert "accuracy 91.2%" in after_regen["sections"][3]["content"]
            assert after_regen["sections"][3]["user_edited"] is True
    finally:
        paper_store.clear_memory_store()
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)


def test_memory_store_uuid4_cap_and_ttl_expiry():
    """In-memory store enforces uuid4 check, max capacity eviction, and TTL expiration."""
    paper_store.clear_memory_store()
    assert paper_store.is_valid_paper_id(str(uuid.uuid4())) is True
    assert paper_store.is_valid_paper_id("../etc/passwd") is False
    assert paper_store.is_valid_paper_id("not-a-uuid") is False

    with patch("app.services.paper_store.get_db", return_value=None):
        p1, p2, p3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
        asyncio.run(paper_store.save_paper_record(p1, {"paper": {"title": "P1"}}, max_items=2))
        asyncio.run(paper_store.save_paper_record(p2, {"paper": {"title": "P2"}}, max_items=2))
        asyncio.run(paper_store.save_paper_record(p3, {"paper": {"title": "P3"}}, max_items=2))

        # Evicted p1 when cap=2
        assert asyncio.run(paper_store.get_paper_record(p1)) is None
        assert asyncio.run(paper_store.get_paper_record(p2)) is not None
        assert asyncio.run(paper_store.get_paper_record(p3)) is not None

        # Negative TTL expires immediately on next access
        p_exp = str(uuid.uuid4())
        asyncio.run(paper_store.save_paper_record(p_exp, {"paper": {"title": "Old"}}, ttl_seconds=-1, max_items=10))
        assert asyncio.run(paper_store.get_paper_record(p_exp)) is None
    paper_store.clear_memory_store()
