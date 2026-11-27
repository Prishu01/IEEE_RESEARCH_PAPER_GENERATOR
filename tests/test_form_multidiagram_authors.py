"""
Targeted Tests — Multi-Select Diagram Types & Dynamic Team Member Inputs
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main
from app.exporters import _build_latex_author_block, export_latex
from app.orchestrator.pipeline import STAGE_DIAGRAM, STAGE_DONE, run_pipeline
from app.schemas.paper import (
    AuthorInfo,
    DraftSection,
    IEEESectionPlan,
    LiteratureOutput,
    PaperReference,
    PlannerOutput,
    ResearchPaperInput,
    ReviewerOutput,
    SimilarityReport,
    WriterOutput,
)


def _base_payload(**overrides):
    data = {
        "title": "Edge IoT Environmental Telemetry System",
        "problem_statement": "Small farms lack automated soil and temperature telemetry across dispersed plots.",
        "description": "A modular edge telemetry architecture combining microcontrollers and lightweight messaging.",
        "technologies": ["ESP32", "MQTT", "FastAPI"],
        "methodology": "Sensor nodes transmit periodic packets over MQTT to a FastAPI ingestion pipeline.",
    }
    data.update(overrides)
    return data


def test_schema_multi_diagram_selection_and_optional_behavior():
    """Verify 0-4 diagram selections normalize, deduplicate, and preserve legacy fallback."""
    multi = ResearchPaperInput(**_base_payload(diagram_types=["flowchart", "sequence", "flowchart"]))
    assert multi.diagram_types == ["flowchart", "sequence"]
    assert multi.resolved_diagram_types() == ["flowchart", "sequence"]

    empty_sel = ResearchPaperInput(**_base_payload(diagram_types=[]))
    assert empty_sel.diagram_types == []
    assert empty_sel.resolved_diagram_types() == []

    legacy = ResearchPaperInput(**_base_payload(diagram_type="data_flow"))
    assert legacy.diagram_types is None
    assert legacy.resolved_diagram_types() == ["data_flow"]


def test_dynamic_team_member_validation_and_latex_author_transfer(tmp_path):
    """Verify optional 1-author & 4-author inputs validate via API and flow distinctly into LaTeX export."""
    client = TestClient(main.app)

    # 1. Optional completely omitted authors
    r_empty = client.post("/papers/validate", json=_base_payload(authors=[], diagram_types=[]))
    assert r_empty.status_code == 200

    # 2. Single author with partial optional fields
    r_one = client.post(
        "/papers/validate",
        json=_base_payload(authors=[{"name": "Solo Researcher", "institution": "Solo Institute"}]),
    )
    assert r_one.status_code == 200
    assert r_one.json()["paper"]["authors"][0]["name"] == "Solo Researcher"

    # 3. Four distinct team members (no duplication across members)
    four_authors = [
        {"name": "Asha Nair", "department": "Dept. of ECE", "institution": "Alpha Univ", "city": "Kochi", "country": "India", "email": "asha@alpha.edu"},
        {"name": "Bikram Das", "department": "Dept. of CSE", "institution": "Beta Inst", "city": "Kolkata", "country": "India", "email": "bikram@beta.edu"},
        {"name": "Chetan Rao", "department": "School of AI", "institution": "Gamma Tech", "city": "Pune", "country": "India", "email": "chetan@gamma.edu"},
        {"name": "Divya Menon", "department": "Dept. of IT", "institution": "Delta College", "city": "Chennai", "country": "India", "email": "divya@delta.edu"},
    ]
    r_four = client.post("/papers/validate", json=_base_payload(authors=four_authors, diagram_types=["architecture", "sequence"]))
    assert r_four.status_code == 200
    validated_authors = r_four.json()["paper"]["authors"]
    assert len(validated_authors) == 4
    assert [a["email"] for a in validated_authors] == [a["email"] for a in four_authors]

    # Verify LaTeX author block transfers actual user details cleanly with zero duplication
    author_objs = [AuthorInfo(**a) for a in validated_authors]
    tex_author_block = "\n".join(_build_latex_author_block(author_objs, None, None))
    for a in four_authors:
        assert tex_author_block.count(a["name"]) == 1
        assert tex_author_block.count(a["email"]) == 1
        assert tex_author_block.count(a["institution"]) == 1
    assert r"\linebreakand" in tex_author_block

    tex_out = tmp_path / "authors.tex"
    export_latex(
        path=tex_out,
        title="Team Author Test",
        author_names=None,
        affiliation=None,
        authors=author_objs,
        abstract="Sample abstract.",
        index_terms=["IoT"],
        sections=[DraftSection(section_name="I. Introduction", content="Intro.")],
        references=[],
    )
    tex_src = tex_out.read_text(encoding="utf-8")
    assert "Asha Nair" in tex_src and "Divya Menon" in tex_src


def test_pipeline_generates_only_selected_diagram_types_and_skips_when_empty(tmp_path):
    """Pipeline generates all selected diagram_types (excluding unselected) and passes figures to formatter."""
    mock_plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Method"),
        ],
        search_queries=["esp32 mqtt iot"],
        index_terms=["IoT", "MQTT"],
        missing_info_flags=[],
    )
    mock_lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="MQTT Telemetry Study", authors=["A. Roy"], year=2023, source_api="crossref")],
        query_used=["esp32 mqtt"],
    )
    mock_writer = WriterOutput(
        abstract=" ".join(["word"] * 170) + " Builds on [1].",
        index_terms=["IoT", "MQTT"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Intro [1]."),
            DraftSection(section_name="III. Methodology", content="Workflow in Fig. 1 and [1]."),
        ],
    )

    async def _run_case(selected_types):
        inp = ResearchPaperInput(**_base_payload(diagram_types=selected_types))
        captured_formatter_kwargs = {}

        async def fake_formatter(**kwargs):
            captured_formatter_kwargs.update(kwargs)
            return {
                "docx_path": str(tmp_path / "p.docx"),
                "latex_path": str(tmp_path / "p.tex"),
                "zip_path": str(tmp_path / "p.zip"),
                "pdf_path": str(tmp_path / "p.pdf"),
                "markdown_path": str(tmp_path / "p.md"),
                "pdf_method": "pdflatex",
                "pdf_fallback_reason": None,
            }

        events = []
        with patch("app.orchestrator.pipeline.PlannerAgent.run", new=AsyncMock(return_value=mock_plan)), \
             patch("app.orchestrator.pipeline.LiteratureAgent.run", new=AsyncMock(return_value=mock_lit)), \
             patch("app.orchestrator.pipeline.WriterAgent.run", new=AsyncMock(return_value=mock_writer)), \
             patch("app.orchestrator.pipeline.FormatterAgent.run", side_effect=fake_formatter), \
             patch("app.orchestrator.pipeline.ReviewerAgent.run", new=AsyncMock(return_value=ReviewerOutput(passed=True, warnings=[]))), \
             patch("app.orchestrator.pipeline.compute_similarity_report", new=AsyncMock(return_value=SimilarityReport(method_used="6-gram", disclaimer="ok"))), \
             patch("app.orchestrator.pipeline.save_paper_record", new=AsyncMock(return_value="memory")), \
             patch("app.agents.diagram_agent.settings.groq_api_key", ""), \
             patch("app.agents.diagram_agent.settings.gemini_api_key", ""), \
             patch("app.agents.diagram_agent.settings.openai_api_key", ""):
            async for ev in run_pipeline(inp):
                events.append(ev)
        return events, captured_formatter_kwargs

    # Case A: Two selected diagram types -> generates ONLY flowchart + sequence
    ev_two, fmt_two = asyncio.run(_run_case(["flowchart", "sequence"]))
    done_two = next(e for e in ev_two if e["stage"] == STAGE_DONE)["data"]
    figs_two = fmt_two["figures"]
    try:
        assert len(figs_two) == 2
        assert [f["figure_number"] for f in figs_two] == [1, 2]
        assert "flowchart" in figs_two[0]["caption"].lower()
        assert "sequence" in figs_two[1]["caption"].lower()
        assert len(done_two["figures"]) == 2
    finally:
        for f in figs_two:
            p = Path(f["image_path"])
            if p.exists():
                p.unlink(missing_ok=True)

    # Case B: Empty selection [] -> generates 0 diagrams
    ev_zero, fmt_zero = asyncio.run(_run_case([]))
    diag_ev = next(e for e in ev_zero if e["stage"] == STAGE_DIAGRAM and e["status"] == "completed")
    assert diag_ev["data"]["skipped"] is True
    assert fmt_zero["figures"] == []


def test_react_form_and_api_expose_multidiagram_and_team_members():
    """Verify ProjectForm.jsx and paperApi.js include multi-select diagram UI and dynamic team members."""
    root = Path(__file__).resolve().parents[1]
    form_src = (root / "frontend-react" / "src" / "components" / "ProjectForm.jsx").read_text(encoding="utf-8")
    api_src = (root / "frontend-react" / "src" / "services" / "paperApi.js").read_text(encoding="utf-8")

    assert "Number of Team Members" in form_src
    for label in ("Full Name", "Department", "Institution / College / University", "City", "Country", "Email Address"):
        assert label in form_src
    for diag_label in ("System Architecture", "Process Flowchart", "Data Flow Diagram", "Sequence Diagram"):
        assert diag_label in form_src
    assert "diagram_types" in form_src and "diagram_types" in api_src
    assert "authors" in form_src and "authors" in api_src


def test_react_four_step_wizard_and_image_upload_wiring():
    """Verify 4-step wizard structure, multi-image upload input, and App uploadPaperFigure wiring."""
    root = Path(__file__).resolve().parents[1]
    form_src = (root / "frontend-react" / "src" / "components" / "ProjectForm.jsx").read_text(encoding="utf-8")
    app_src = (root / "frontend-react" / "src" / "App.jsx").read_text(encoding="utf-8")
    api_src = (root / "frontend-react" / "src" / "services" / "paperApi.js").read_text(encoding="utf-8")

    for step_title in ("Research Idea", "Authors & Resources", "Methodology", "Review & Generate"):
        assert step_title in form_src
    assert "Research Domain" in form_src
    assert "research_domain" in api_src
    assert 'id="wizard-image-upload"' in form_src
    assert "multiple" in form_src
    assert "uploadPaperFigure" in app_src
    assert "loading-bar-track" in app_src
    assert 'role="progressbar"' in app_src
    assert "AI Agent Workflow" not in app_src
