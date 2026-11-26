"""
Unit and integration tests for the IEEE Research Paper Generator pipeline
and the Diagram Agent.
"""

import asyncio
import json
import os
import shutil
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch
import pytest

from app.agents.diagram_agent import diagram, validate_diagram_spec, build_demo_diagram
from app.diagrams import render
from app.schemas.paper import ResearchPaperInput, DraftSection, LiteratureOutput, WriterOutput, PaperReference
from app.agents.writer_agent import WriterAgent
from app.agents.reviewer_agent import ReviewerAgent
from app.exporters import export_docx, export_latex
from app.orchestrator.pipeline import STEPS, run_pipeline, STAGE_DIAGRAM, STAGE_WRITING, STAGE_FORMATTING


@pytest.fixture
def sample_input():
    return {
        "title": "Automated Plant Disease Detection Using Deep Convolutional Networks",
        "problem_statement": "Manual crop disease identification is slow and error-prone.",
        "description": "An automated system utilizing computer vision for leaf lesion classification.",
        "technologies": ["Python", "TensorFlow", "ResNet-50", "OpenCV"],
        "methodology": "Images are preprocessed with OpenCV and classified using a fine-tuned ResNet-50.",
        "dataset": "PlantVillage",
        "results": "98.2% test accuracy achieved on validation set.",
    }


# ── Requirement 1 & 2: Diagram LLM call, JSON parsing & validation ────────────

def test_diagram_valid_json(sample_input):
    valid_json = json.dumps({
        "caption": "Proposed Detection Pipeline",
        "nodes": [
            {"id": "n1", "label": "Leaf Image Input"},
            {"id": "n2", "label": "OpenCV Preprocessing"},
            {"id": "n3", "label": "ResNet-50 Feature Extractor"},
            {"id": "n4", "label": "Disease Classification"}
        ],
        "edges": [
            {"from": "n1", "to": "n2"},
            {"from": "n2", "to": "n3"},
            {"from": "n3", "to": "n4"}
        ]
    })
    mock_llm = lambda prompt, **kwargs: valid_json
    spec = diagram(mock_llm, sample_input)

    assert spec is not None
    assert spec["id"] == "fig1"
    assert spec["caption"] == "Proposed Detection Pipeline"
    assert len(spec["nodes"]) == 4
    assert len(spec["edges"]) == 3


def test_diagram_invalid_json(sample_input):
    mock_llm = lambda prompt, **kwargs: "This is not valid JSON at all!"
    spec = diagram(mock_llm, sample_input)
    assert spec is None


def test_diagram_node_count_over_10(sample_input):
    over_limit_json = json.dumps({
        "caption": "Too many nodes",
        "nodes": [{"id": f"n{i}", "label": f"Step {i}"} for i in range(1, 12)],  # 11 nodes
        "edges": [{"from": f"n{i}", "to": f"n{i+1}"} for i in range(1, 11)]
    })
    mock_llm = lambda prompt, **kwargs: over_limit_json
    spec = diagram(mock_llm, sample_input)
    assert spec is None


def test_diagram_edge_count_over_14(sample_input):
    over_edge_json = json.dumps({
        "caption": "Too many edges",
        "nodes": [{"id": f"n{i}", "label": f"Step {i}"} for i in range(1, 6)],
        "edges": [{"from": "n1", "to": "n2"} for _ in range(15)]  # 15 edges
    })
    mock_llm = lambda prompt, **kwargs: over_edge_json
    spec = diagram(mock_llm, sample_input)
    assert spec is None


def test_diagram_edge_referencing_nonexistent_node(sample_input):
    bad_edge_json = json.dumps({
        "caption": "Broken reference",
        "nodes": [
            {"id": "n1", "label": "Input"},
            {"id": "n2", "label": "Output"}
        ],
        "edges": [
            {"from": "n1", "to": "ghost_node"}
        ]
    })
    mock_llm = lambda prompt, **kwargs: bad_edge_json
    spec = diagram(mock_llm, sample_input)
    assert spec is None


def test_diagram_invalid_label_markup(sample_input):
    markup_json = json.dumps({
        "caption": "Markup injection",
        "nodes": [
            {"id": "n1", "label": "<svg><circle/></svg>"},
            {"id": "n2", "label": "Valid Node"}
        ],
        "edges": [
            {"from": "n1", "to": "n2"}
        ]
    })
    mock_llm = lambda prompt, **kwargs: markup_json
    spec = diagram(mock_llm, sample_input)
    assert spec is None


# ── Requirement 4: Demo mode (no API key) ──────────────────────────────────────

def test_diagram_demo_mode_comma_separated():
    inp = {
        "title": "Speech Recognition",
        "technologies": "Audio Ingestion, STFT, Acoustic Model, Language Model, Decoded Text",
        "methodology": "Acoustic features processed via deep neural net."
    }
    spec = diagram(None, inp)
    assert spec is not None
    assert spec["id"] == "fig1"
    assert len(spec["nodes"]) == 5
    assert len(spec["edges"]) == 4
    assert spec["nodes"][0]["label"] == "Audio Ingestion"
    assert spec["nodes"][4]["label"] == "Decoded Text"


# ── Requirement 3: Graphviz rendering ─────────────────────────────────────────

def test_diagram_render_png(tmp_path):
    spec = {
        "id": "fig1",
        "caption": "Test Architecture",
        "nodes": [
            {"id": "a", "label": "Client Application"},
            {"id": "b", "label": "FastAPI Server"},
            {"id": "c", "label": "Classifier"}
        ],
        "edges": [
            {"from": "a", "to": "b", "label": "HTTP"},
            {"from": "b", "to": "c"}
        ]
    }
    out_file = tmp_path / "diagram_test.png"
    rendered = render(spec, out_file)
    assert rendered is not None
    assert Path(rendered).exists()
    assert Path(rendered).stat().st_size > 0


# ── Requirement 6: Writer cites Fig. 1 in Methodology ─────────────────────────

def test_writer_cites_fig1_in_methodology():
    writer = WriterAgent()
    draft = WriterOutput(
        abstract="This paper discusses machine learning models for vision tasks.",
        index_terms=["Machine Learning", "Vision"],
        sections=[
            DraftSection(
                section_name="III. Methodology",
                content="The data is processed using convolution kernels.",
                is_placeholder=False,
            )
        ]
    )
    ensured = writer._ensure_figure_citation(draft)
    methodology_sec = next(s for s in ensured.sections if "methodology" in s.section_name.lower())
    assert "Fig. 1" in methodology_sec.content


# ── Requirement 7: Exporters (DOCX with 8pt caption & LaTeX .zip) ──────────────

def test_exporters_docx_and_latex_zip(tmp_path):
    # Create dummy figure image
    figures_dir = tmp_path / "data" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    img_path = figures_dir / "fig1.png"
    render({
        "id": "fig1",
        "nodes": [{"id": "1", "label": "A"}, {"id": "2", "label": "B"}],
        "edges": [{"from": "1", "to": "2"}]
    }, img_path)

    sections = [
        DraftSection(
            section_name="III. Methodology",
            content="The complete framework is detailed in Fig. 1 below.",
            is_placeholder=False,
        )
    ]
    ref = PaperReference(
        ref_number=1,
        title="Deep Residual Learning",
        authors=["K. He"],
        year=2016,
        source_api="arxiv"
    )
    fig_info = {
        "id": "fig1",
        "caption": "Overall Deep Learning Pipeline",
        "image_path": str(img_path),
    }

    # 1. Test DOCX export
    docx_file = tmp_path / "test.docx"
    export_docx(
        path=docx_file,
        title="Test Paper",
        author_names="A. Researcher",
        affiliation="Institute",
        abstract="Sample abstract.",
        index_terms=["AI"],
        sections=sections,
        references=[ref],
        figure=fig_info,
    )
    assert docx_file.exists()
    assert docx_file.stat().st_size > 0

    # 2. Test LaTeX export + zip bundle
    tex_file = tmp_path / "test.tex"
    zip_path = export_latex(
        path=tex_file,
        title="Test Paper",
        author_names="A. Researcher",
        affiliation="Institute",
        abstract="Sample abstract.",
        index_terms=["AI"],
        sections=sections,
        references=[ref],
        figure=fig_info,
    )
    assert Path(zip_path).exists()
    assert zip_path.endswith(".zip")

    # Verify contents of ZIP archive
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "test.tex" in names
        assert any(n.startswith("figures/") for n in names)


# ── Requirement 8: Reviewer figure checks ─────────────────────────────────────

def test_reviewer_warns_when_figure_uncited():
    reviewer = ReviewerAgent()
    draft = WriterOutput(
        abstract="Short abstract for testing purposes only.",
        index_terms=["Test"],
        sections=[
            DraftSection(section_name="Methodology", content="No figure citation here.", is_placeholder=False)
        ]
    )
    fig = {"id": "fig1", "caption": "Uncited Figure"}
    warnings = reviewer._check_figures(draft, figure=fig)
    assert any("never cited" in w.message for w in warnings)


def test_reviewer_warns_when_citing_nonexistent_figure():
    reviewer = ReviewerAgent()
    draft = WriterOutput(
        abstract="Abstract.",
        index_terms=["Test"],
        sections=[
            DraftSection(section_name="Methodology", content="As depicted in Fig. 2, the pipeline runs.", is_placeholder=False)
        ]
    )
    warnings = reviewer._check_figures(draft, figure=None)
    assert any("no corresponding figure exists" in w.message for w in warnings)


def test_reviewer_passes_valid_figure_citation():
    reviewer = ReviewerAgent()
    draft = WriterOutput(
        abstract="Abstract.",
        index_terms=["Test"],
        sections=[
            DraftSection(section_name="Methodology", content="As depicted in Fig. 1, the pipeline runs.", is_placeholder=False)
        ]
    )
    fig = {"id": "fig1", "caption": "Valid Diagram"}
    warnings = reviewer._check_figures(draft, figure=fig)
    assert len(warnings) == 0


# ── Requirement 5: Pipeline STEPS ordering and integration ─────────────────────

def test_pipeline_steps_order():
    assert "diagram" in STEPS
    writing_idx = STEPS.index(STAGE_WRITING)
    diagram_idx = STEPS.index(STAGE_DIAGRAM)
    formatting_idx = STEPS.index(STAGE_FORMATTING)

    assert diagram_idx == writing_idx + 1
    assert formatting_idx == diagram_idx + 1


def test_run_pipeline_includes_diagram():
    """Integration test: verifies the diagram stage runs and figure info is in the final result."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan, ReviewerOutput, ReviewWarning

    paper_in = ResearchPaperInput(
        title="Automated Plant Disease Detection Using Convolutional Neural Networks",
        problem_statement="Detecting crop diseases manually is time-consuming and leads to yield losses.",
        description="A lightweight deep learning model for real-time leaf image lesion segmentation.",
        technologies=["Python", "TensorFlow", "ResNet-50", "OpenCV"],
        methodology="Images undergo preprocessing followed by fine-tuned ResNet classification.",
        dataset="PlantVillage",
        results="Achieved 97.5% classification accuracy on 10,000 images.",
    )

    mock_plan = PlannerOutput(
        sections=[IEEESectionPlan(section_name="III. Methodology", guidance="Describe workflow.")],
        search_queries=["plant disease detection"],
        index_terms=["Deep Learning", "Vision"],
        missing_info_flags=[],
    )
    mock_lit = LiteratureOutput(
        papers=[
            PaperReference(ref_number=1, title="Plant Disease CNN", authors=["J. Doe"], year=2021, source_api="arxiv")
        ],
        query_used=["plant disease detection"],
    )
    mock_draft = WriterOutput(
        abstract="Deep learning models are developed for disease recognition.",
        index_terms=["Deep Learning", "Vision"],
        sections=[
            DraftSection(
                section_name="III. Methodology",
                content="The methodology is illustrated in Fig. 1. Image features are extracted using [1].",
                is_placeholder=False,
            )
        ],
    )
    mock_review = ReviewerOutput(passed=True, warnings=[])
    mock_file_paths = {
        "docx_path": "/tmp/test.docx",
        "latex_path": "/tmp/test.tex",
        "zip_path": "/tmp/test.zip",
        "pdf_path": "/tmp/test.pdf",
    }

    # Build a demo diagram spec (no LLM needed)
    demo_spec = build_demo_diagram(["Python", "TensorFlow", "ResNet-50", "OpenCV"])

    async def _run():
        events = []
        async for event in run_pipeline(paper_in):
            events.append(event)
        return events

    # Mock ALL agents + DB save so the test runs fast and offline
    with patch("app.orchestrator.pipeline.PlannerAgent.run", new_callable=AsyncMock) as m_plan, \
         patch("app.orchestrator.pipeline.LiteratureAgent.run", new_callable=AsyncMock) as m_lit, \
         patch("app.orchestrator.pipeline.WriterAgent.run", new_callable=AsyncMock) as m_write, \
         patch("app.orchestrator.pipeline.DiagramAgent.run", new_callable=AsyncMock) as m_diag, \
         patch("app.orchestrator.pipeline.FormatterAgent.run", new_callable=AsyncMock) as m_fmt, \
         patch("app.orchestrator.pipeline.ReviewerAgent.run", new_callable=AsyncMock) as m_rev, \
         patch("app.orchestrator.pipeline._save_to_db", new_callable=AsyncMock) as m_db, \
         patch("app.orchestrator.pipeline.render") as m_render:
        m_plan.return_value = mock_plan
        m_lit.return_value = mock_lit
        m_write.return_value = mock_draft
        m_diag.return_value = demo_spec
        m_fmt.return_value = mock_file_paths
        m_rev.return_value = mock_review
        m_db.return_value = None

        def fake_render(spec, path):
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"FAKE_PNG")
            return str(p)

        m_render.side_effect = fake_render

        events = asyncio.run(_run())

    stages = [e["stage"] for e in events]
    assert "diagram" in stages

    done_event = next(e for e in events if e["stage"] == "done")
    paper_res = done_event["data"]

    # Verify figure stored in paper dict and pdf_url set
    assert "figure" in paper_res
    assert paper_res["figure"] is not None
    assert paper_res["figure"]["id"] == "fig1"
    assert "caption" in paper_res["figure"]
    fig_img = Path(paper_res["figure"]["image_path"])
    assert fig_img.exists()
    assert paper_res["pdf_url"] == f"/papers/download/{paper_res['paper_id']}/pdf"
    fig_img.unlink(missing_ok=True)


def test_formatter_pdf_embeds_figure(tmp_path):
    """Phase 2: FormatterAgent._write_pdf embeds Fig. 1 and 8 pt caption."""
    from app.agents.formatter_agent import FormatterAgent

    img_path = tmp_path / "fig1.png"
    rendered = render({
        "id": "fig1",
        "nodes": [{"id": "n1", "label": "Input"}, {"id": "n2", "label": "Output"}],
        "edges": [{"from": "n1", "to": "n2"}],
    }, img_path)
    assert rendered is not None and img_path.exists()

    sections = [
        DraftSection(
            section_name="III. Methodology",
            content="The workflow is illustrated in Fig. 1 for end-to-end processing.",
            is_placeholder=False,
        )
    ]
    ref = PaperReference(
        ref_number=1,
        title="Sample Paper",
        authors=["A. Author"],
        year=2024,
        source_api="arxiv",
    )
    fig_info = {
        "id": "fig1",
        "caption": "End-to-End Processing Architecture",
        "image_path": str(img_path),
    }

    formatter = FormatterAgent()
    pdf_without = tmp_path / "no_fig.pdf"
    pdf_with = tmp_path / "with_fig.pdf"

    formatter._write_pdf(
        path=pdf_without,
        title="Test Paper",
        author_names="A. Author",
        affiliation="Institute",
        abstract="Short abstract.",
        index_terms=["AI"],
        sections=sections,
        references=[ref],
        figure=None,
    )
    formatter._write_pdf(
        path=pdf_with,
        title="Test Paper",
        author_names="A. Author",
        affiliation="Institute",
        abstract="Short abstract.",
        index_terms=["AI"],
        sections=sections,
        references=[ref],
        figure=fig_info,
    )

    assert pdf_with.exists()
    assert pdf_with.stat().st_size > pdf_without.stat().st_size
    raw_without = pdf_without.read_bytes()
    raw_with = pdf_with.read_bytes()
    assert b"/Subtype /Image" not in raw_without
    assert b"/Subtype /Image" in raw_with


# ── Phase 4: FastAPI SPA serving, 404 isolation, and History fallback ─────────

def test_spa_serving_and_api_404_isolation():
    """GET / and /history serve React index.html; unknown API/figure/health paths return 404."""
    from fastapi.testclient import TestClient
    import main

    client = TestClient(main.app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "text/html" in r_root.headers.get("content-type", "")

    r_hist = client.get("/history")
    assert r_hist.status_code == 200
    assert "text/html" in r_hist.headers.get("content-type", "")

    for unknown in (
        "/papers/does-not-exist/xyz",
        "/figures/nonexistent.png",
        "/api/unknown",
        "/health/unknown",
    ):
        resp = client.get(unknown)
        assert resp.status_code == 404, f"Expected 404 for {unknown}, got {resp.status_code}"
        assert "text/html" not in resp.headers.get("content-type", "")


def test_history_endpoint_without_mongodb():
    """GET /papers/history works gracefully when MongoDB is unavailable."""
    from fastapi.testclient import TestClient
    import main

    with patch("app.services.history_service.get_db", return_value=None):
        client = TestClient(main.app)
        resp = client.get("/papers/history")
        assert resp.status_code == 200
        assert resp.json() == {"papers": [], "count": 0}


# ── Phase 5: End-to-end parity verification tests ─────────────────────────────

def test_downloads_docx_latex_zip_and_pdf(tmp_path):
    """DOCX, LaTeX (.zip with figures/), and PDF downloads all serve valid files."""
    import io
    import uuid
    from fastapi.testclient import TestClient
    import main
    from app.agents.formatter_agent import FormatterAgent

    paper_id = f"test_dl_{uuid.uuid4().hex[:8]}"
    outputs_subdir = Path(__file__).resolve().parents[1] / "outputs" / paper_id

    img_path = tmp_path / "fig1.png"
    render({
        "id": "fig1",
        "nodes": [{"id": "n1", "label": "Input"}, {"id": "n2", "label": "Output"}],
        "edges": [{"from": "n1", "to": "n2"}],
    }, img_path)

    draft = WriterOutput(
        abstract="Sample IEEE abstract for download verification.",
        index_terms=["IEEE", "Automation"],
        sections=[
            DraftSection(
                section_name="III. Methodology",
                content="Architecture is shown in Fig. 1 with verified workflow [1].",
                is_placeholder=False,
            )
        ],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Verified Ref", authors=["A. One"], year=2025, source_api="arxiv")],
        query_used=["automation"],
    )
    fig = {"id": "fig1", "caption": "Download Test Figure", "image_path": str(img_path)}

    try:
        asyncio.run(
            FormatterAgent().run(
                paper_id=paper_id,
                title="Download Verification Paper",
                writer_output=draft,
                literature=lit,
                author_names="A. One",
                affiliation="Test Dept",
                figure=fig,
            )
        )

        client = TestClient(main.app)

        # DOCX
        r_docx = client.get(f"/papers/download/{paper_id}/docx")
        assert r_docx.status_code == 200
        assert r_docx.content[:2] == b"PK"

        # LaTeX ZIP
        r_latex = client.get(f"/papers/download/{paper_id}/latex")
        assert r_latex.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_latex.content), "r") as zf:
            names = zf.namelist()
            assert f"{paper_id}.tex" in names
            assert "figures/fig1.png" in names

        # PDF
        r_pdf = client.get(f"/papers/download/{paper_id}/pdf")
        assert r_pdf.status_code == 200
        assert r_pdf.content.startswith(b"%PDF")
        assert b"/Subtype /Image" in r_pdf.content
    finally:
        shutil.rmtree(outputs_subdir, ignore_errors=True)


def test_figures_static_serving():
    """GET /figures/<filename> serves rendered PNG files."""
    import uuid
    from fastapi.testclient import TestClient
    import main

    figures_dir = Path(__file__).resolve().parents[1] / "data" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fname = f"test_fig_{uuid.uuid4().hex[:8]}.png"
    fig_path = figures_dir / fname

    try:
        render({
            "id": "fig1",
            "nodes": [{"id": "n1", "label": "A"}, {"id": "n2", "label": "B"}],
            "edges": [{"from": "n1", "to": "n2"}],
        }, fig_path)
        assert fig_path.exists()

        client = TestClient(main.app)
        resp = client.get(f"/figures/{fname}")
        assert resp.status_code == 200
        assert resp.content.startswith(b"\x89PNG")
    finally:
        fig_path.unlink(missing_ok=True)


def test_pipeline_error_event_on_missing_api_key():
    """Missing API key emits an explicit error stage event without hanging."""
    paper_in = ResearchPaperInput(
        title="Missing API Key Handling Test Paper",
        problem_statement="Testing error propagation when no LLM API key is configured.",
        description="Ensures SSE stream yields stage=error instead of freezing.",
        technologies=["Python", "FastAPI"],
        methodology="Simulate missing key ValueError inside PlannerAgent.",
    )

    async def _run():
        return [ev async for ev in run_pipeline(paper_in)]

    with patch("app.orchestrator.pipeline.PlannerAgent.run", new_callable=AsyncMock) as m_plan:
        m_plan.side_effect = ValueError("No LLM API key configured!")
        events = asyncio.run(_run())

    err_events = [e for e in events if e["stage"] == "error"]
    assert len(err_events) == 1
    assert err_events[0]["status"] == "error"
    assert "No LLM API key" in err_events[0]["data"]["message"]


def test_fabricated_citation_rejected():
    """Fabricated citation numbers outside the verified pool are stripped by Writer and flagged by Reviewer."""
    lit = LiteratureOutput(
        papers=[
            PaperReference(
                ref_number=1,
                title="Verified Paper",
                authors=["K. Verified"],
                year=2024,
                doi="10.1000/verified.1",
                source_api="crossref",
            )
        ],
        query_used=["verified"],
    )
    raw_draft = WriterOutput(
        abstract="Abstract referencing [1] and fabricated [99] over 100 words " + ("word " * 105),
        index_terms=["Testing"],
        sections=[
            DraftSection(section_name="Introduction", content="Based on [1] and fake [99].", is_placeholder=False),
            DraftSection(section_name="Related Work", content="Prior work [1].", is_placeholder=False),
            DraftSection(section_name="Methodology", content="Shown in Fig. 1 using [1].", is_placeholder=False),
            DraftSection(section_name="Results", content="Evaluated cleanly.", is_placeholder=False),
            DraftSection(section_name="Conclusion", content="Concluded.", is_placeholder=False),
        ],
    )

    # 1. Writer sanitizer strips [99] while keeping [1]
    sanitized = WriterAgent()._sanitize_citations(raw_draft, {1})
    assert "[99]" not in sanitized.sections[0].content
    assert "[1]" in sanitized.sections[0].content

    # 2. Reviewer flags un-sanitized [99] as error -> passed=False
    review = asyncio.run(ReviewerAgent().run(raw_draft, lit, figure={"id": "fig1", "caption": "Arch"}))
    assert review.passed is False
    assert any(w.severity == "error" and "[99]" in w.message for w in review.warnings)


# ── Commit 1: Writer grounding & deterministic placeholder enforcement ─────────

def test_writer_grounding_replaces_invented_metrics_when_results_blank():
    """When Results is blank, invented metrics/hardware/comparative claims are replaced with [TO BE FILLED: ...]."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    inp = ResearchPaperInput(
        title="Real-Time Plant Disease Detection Using Lightweight CNNs",
        problem_statement="Manual crop disease identification is slow for rural farmers.",
        description="A MobileNetV3 leaf disease classifier converted to TensorFlow Lite.",
        technologies=["Python", "TensorFlow", "MobileNetV3", "Raspberry Pi"],
        dataset="PlantVillage",
        methodology="Images resized to 224x224 with 15% random brightness scaling train MobileNetV3.",
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=["plant disease"],
        index_terms=["Plant disease"],
        missing_info_flags=["Results not provided"],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="LeafNet", authors=["J. Doe"], year=2024, source_api="arxiv")],
        query_used=["plant disease"],
    )

    fabricated_llm_json = json.dumps({
        "abstract": (
            " ".join(["context"] * 130) + " "
            "We propose MobileNetV3 delivering 94.3% accuracy and competitive accuracy "
            "at sub-90 ms latency on a Raspberry Pi 4 in 3.2 MB, outperforming state-of-the-art methods [1]."
        ),
        "index_terms": ["CNN", "Edge"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Leaf classification matters [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "Prior CNN studies exist [1].", "is_placeholder": False},
            {
                "section_name": "III. Methodology",
                "content": (
                    "Images resized to 224x224 with 15% brightness scaling are trained with learning rate 1e-4, "
                    "batch size of 32, for 25 epochs on 38 classes in Fig. 1."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "V. Results and Discussion",
                "content": "The model reaches 94.3% accuracy, F1 score 0.93, and 3.2 MB size on Raspberry Pi 4, outperforms baselines.",
                "is_placeholder": False,
            },
            {"section_name": "VI. Conclusion", "content": "A compact architecture was presented.", "is_placeholder": False},
            {"section_name": "References", "content": "References are pending.", "is_placeholder": True},
        ],
    })

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock) as m_chat:
        m_chat.return_value = fabricated_llm_json
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    # Meta section 'References' was stripped from body sections
    assert all(s.section_name.lower() != "references" for s in out.sections)

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)
    for forbidden in (
        "94.3",
        "3.2 MB",
        "90 ms",
        "25 epochs",
        "batch size of 32",
        "1e-4",
        "Raspberry Pi 4",
        "0.93",
        "38 classes",
        "outperform",
        "state-of-the-art",
        "competitive accuracy",
    ):
        assert forbidden.lower() not in combined.lower(), f"Fabricated token survived: {forbidden}"

    # User-provided numbers (224x224 and 15%) remain intact
    assert "224x224" in combined
    assert "15%" in combined

    # Both Abstract and Results contain explicit [TO BE FILLED: ...] placeholders
    assert "[TO BE FILLED:" in out.abstract
    results_sec = next(s for s in out.sections if "result" in s.section_name.lower())
    assert results_sec.is_placeholder is True
    assert "[TO BE FILLED:" in results_sec.content


# ── Commit 2: Reviewer grounding check with allow-list ────────────────────────

def test_reviewer_allows_legitimate_numbers():
    """Reviewer allow-lists input numbers, citations [3], Fig. 1, years, and 224x224 dimensions."""
    inp = ResearchPaperInput(
        title="Leaf Classifier",
        problem_statement="Crop diseases hurt agricultural yield around the world.",
        description="Lightweight leaf disease classification pipeline for mobile devices.",
        technologies=["TensorFlow", "MobileNetV3"],
        methodology="Input frames are resized to 224x224 before feature extraction.",
        results="Achieved 98.2% validation accuracy.",
    )
    lit = LiteratureOutput(
        papers=[
            PaperReference(ref_number=1, title="R1", authors=["A"], year=2024, source_api="arxiv"),
            PaperReference(ref_number=2, title="R2", authors=["B"], year=2024, source_api="arxiv"),
            PaperReference(ref_number=3, title="R3", authors=["C"], year=2024, source_api="arxiv"),
        ],
        query_used=["leaf"],
    )
    abstract_text = " ".join(["word"] * 150) + " Achieves 98.2% accuracy based on [1], [2], [3]."
    draft = WriterOutput(
        abstract=abstract_text,
        index_terms=["Vision"],
        sections=[
            DraftSection(section_name="Introduction", content="Studied in 2024 by prior work [1].", is_placeholder=False),
            DraftSection(section_name="Related Work", content="Prior work [2] and [3].", is_placeholder=False),
            DraftSection(section_name="Methodology", content="Images at 224x224 enter Fig. 1.", is_placeholder=False),
            DraftSection(section_name="Results", content="Evaluated at 98.2% validation accuracy.", is_placeholder=False),
            DraftSection(section_name="Conclusion", content="Concluded cleanly.", is_placeholder=False),
        ],
    )
    review = asyncio.run(
        ReviewerAgent().run(draft, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp)
    )
    assert review.passed is True
    assert not any(w.severity == "error" for w in review.warnings)


def test_reviewer_flags_invented_metrics_and_outperform():
    """Reviewer flags invented %, MB, ms, epochs, learning rates, and outperform claims as errors."""
    inp = ResearchPaperInput(
        title="Leaf Classifier",
        problem_statement="Crop diseases hurt agricultural yield around the world.",
        description="Lightweight leaf disease classification pipeline.",
        technologies=["TensorFlow"],
        methodology="Images resized to 224x224 train a CNN.",
        results=None,
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="R1", authors=["A"], year=2024, source_api="arxiv")],
        query_used=["leaf"],
    )
    draft = WriterOutput(
        abstract=" ".join(["word"] * 115) + " Delivers 94.3% accuracy in 3.2 MB at 90 ms, outperforming baselines [1].",
        index_terms=["Vision"],
        sections=[
            DraftSection(section_name="Introduction", content="Intro [1].", is_placeholder=False),
            DraftSection(section_name="Related Work", content="Related work [1].", is_placeholder=False),
            DraftSection(section_name="Methodology", content="Trained 25 epochs at learning rate 1e-4 in Fig. 1.", is_placeholder=False),
            DraftSection(section_name="Results", content="Results placeholder.", is_placeholder=True),
            DraftSection(section_name="Conclusion", content="Conclusion.", is_placeholder=False),
        ],
    )
    review = asyncio.run(
        ReviewerAgent().run(draft, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp)
    )
    assert review.passed is False
    error_msgs = " ".join(w.message for w in review.warnings if w.severity == "error")
    for expected in ("94.3%", "3.2 MB", "90 ms", "25 epochs", "1e-4", "outperforming"):
        assert expected in error_msgs, f"Expected error for '{expected}' in: {error_msgs}"


# ── Commit 3: Missing sections recovery, max_tokens fallback & fail-loudly ────

def test_writer_recovers_missing_sections_via_followup(caplog):
    """When first LLM response truncates after Methodology, Writer runs a follow-up pass and recovers Results/Conclusion."""
    import logging
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    inp = ResearchPaperInput(
        title="Plant Disease Detection",
        problem_statement="Crop diseases hurt agricultural yield globally.",
        description="MobileNetV3 edge plant disease classification pipeline.",
        technologies=["Python", "TensorFlow", "MobileNetV3"],
        methodology="Images resized to 224x224 train MobileNetV3.",
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=["plant"],
        index_terms=["CNN"],
        missing_info_flags=[],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="LeafNet", authors=["A"], year=2024, source_api="arxiv")],
        query_used=["plant"],
    )

    truncated_first = (
        '{"abstract": "We propose MobileNetV3 [TO BE FILLED: results].", "index_terms": ["CNN"], "sections": ['
        '{"section_name": "I. Introduction", "content": "Intro text [1].", "is_placeholder": false},'
        '{"section_name": "II. Related Work", "content": "Related text [1].", "is_placeholder": false},'
        '{"section_name": "III. Methodology", "content": "Method shown in Fig. 1.", "is_placeholder": false},'
        '{"section_name": "V. Results and Discussion", "content": "Truncated mid sentence'
    )
    followup_second = json.dumps({
        "sections": [
            {"section_name": "V. Results and Discussion", "content": "Metrics are [TO BE FILLED: accuracy].", "is_placeholder": True},
            {"section_name": "VI. Conclusion", "content": "Paper concluded cleanly.", "is_placeholder": False},
        ]
    })
    abstract_third = " ".join(["summary"] * 165) + " MobileNetV3 workflow [TO BE FILLED: results] [1]."

    with caplog.at_level(logging.INFO), \
         patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock) as m_chat:
        m_chat.side_effect = [truncated_first, followup_second, abstract_third]
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    sec_names = " | ".join(s.section_name.lower() for s in out.sections)
    assert "results" in sec_names
    assert "conclusion" in sec_names
    assert m_chat.call_count == 3
    assert "Recovered 2 missing section(s) via follow-up pass." in caplog.text


def test_writer_fails_loudly_when_required_sections_still_missing():
    """If mandatory sections stay missing after follow-up, Writer raises RuntimeError and pipeline emits stage=error."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    inp = ResearchPaperInput(
        title="Plant Disease Detection",
        problem_statement="Crop diseases hurt agricultural yield globally.",
        description="MobileNetV3 edge plant disease classification pipeline.",
        technologies=["Python", "TensorFlow", "MobileNetV3"],
        methodology="Images resized to 224x224 train MobileNetV3.",
        results=None,
    )
    mock_plan = PlannerOutput(
        sections=[IEEESectionPlan(section_name="I. Introduction", guidance="Intro")],
        search_queries=["plant"],
        index_terms=["CNN"],
        missing_info_flags=[],
    )
    mock_lit = LiteratureOutput(papers=[], query_used=["plant"])
    incomplete_json = json.dumps({
        "abstract": "Abstract.",
        "index_terms": ["CNN"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Only intro.", "is_placeholder": False},
        ],
    })

    async def _run():
        return [ev async for ev in run_pipeline(inp)]

    with patch("app.orchestrator.pipeline.PlannerAgent.run", new_callable=AsyncMock, return_value=mock_plan), \
         patch("app.orchestrator.pipeline.LiteratureAgent.run", new_callable=AsyncMock, return_value=mock_lit), \
         patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=incomplete_json):
        events = asyncio.run(_run())

    err = next((e for e in events if e["stage"] == "error"), None)
    assert err is not None
    assert "missing required IEEE section(s)" in err["data"]["message"]


def test_llm_client_max_tokens_fallback():
    """When provider returns HTTP 400 rejecting max_tokens=8192, _groq_complete retries with 4096."""
    import httpx
    from app.agents import llm_client

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_400 = httpx.Response(400, json={"error": {"message": "max_tokens must be <= 4096"}}, request=req)
    resp_200 = httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}, request=req)

    seen_tokens = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            seen_tokens.append(json["max_tokens"])
            if json["max_tokens"] > 4096:
                return resp_400
            return resp_200

    with patch.object(llm_client.settings, "groq_api_key", "gsk_test_fake_key"), \
         patch("httpx.AsyncClient", FakeAsyncClient):
        result = asyncio.run(llm_client._groq_complete("sys", "user", None, 0.3, 8192))

    assert result == "ok"
    assert seen_tokens == [8192, 4096]


# ── Commit 4: Heading numeral deduplication & PDF glyph normalization ─────────

def test_headings_no_duplicate_roman_numerals_docx_and_pdf(tmp_path):
    """DOCX and PDF headings never duplicate leading Roman numerals (e.g. 'I. I. INTRODUCTION')."""
    from docx import Document
    from app.agents.formatter_agent import FormatterAgent
    from app.exporters import format_ieee_section_heading

    assert format_ieee_section_heading("I. Introduction", 0) == "I. INTRODUCTION"
    assert format_ieee_section_heading("II. II. Related Work", 1) == "II. RELATED WORK"
    assert format_ieee_section_heading("Methodology", 2) == "III. METHODOLOGY"

    sections = [
        DraftSection(section_name="I. Introduction", content="Intro paragraph.", is_placeholder=False),
        DraftSection(section_name="II. II. Related Work", content="Related work paragraph.", is_placeholder=False),
    ]
    refs = [PaperReference(ref_number=1, title="Paper", authors=["A. One"], year=2024, source_api="arxiv")]

    docx_path = tmp_path / "headings.docx"
    export_docx(docx_path, "Title", None, None, "Abstract.", ["AI"], sections, refs, figure=None)
    doc = Document(str(docx_path))
    texts = [p.text for p in doc.paragraphs]
    assert "I. INTRODUCTION" in texts
    assert "II. RELATED WORK" in texts
    assert not any("I. I." in t or "II. II." in t for t in texts)

    pdf_path = tmp_path / "headings.pdf"
    FormatterAgent()._write_pdf(pdf_path, "Title", None, None, "Abstract.", ["AI"], sections, refs, figure=None)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0


def test_pdf_glyph_sanitization_with_fa1437f8_text(tmp_path):
    """U+2011, U+2010, and U+202F from fa1437f8 normalize cleanly while preserving accents like Ramírez-Pereda."""
    from app.agents.formatter_agent import FormatterAgent, sanitize_pdf_text

    sample = "Real\u2011time sub\u2011100\u202fms inference; Ramírez\u2010Pereda; RiceLeafClassifier \u2010v1.0"
    cleaned = sanitize_pdf_text(sample)

    assert "\u2011" not in cleaned
    assert "\u2010" not in cleaned
    assert "\u202f" not in cleaned
    assert "Real-time" in cleaned
    assert "sub-100 ms" in cleaned
    assert "Ramírez-Pereda" in cleaned
    assert "RiceLeafClassifier -v1.0" in cleaned

    pdf_path = tmp_path / "glyphs.pdf"
    FormatterAgent()._write_pdf(
        path=pdf_path,
        title="Real\u2011Time Edge CNN",
        author_names="Blenda Ramírez\u2010Pereda",
        affiliation=None,
        abstract=cleaned,
        index_terms=["Edge AI"],
        sections=[DraftSection(section_name="I. Introduction", content=cleaned, is_placeholder=False)],
        references=[
            PaperReference(
                ref_number=1,
                title="RiceLeafClassifier \u2010v1.0",
                authors=["Blenda Ramírez\u2010Pereda"],
                year=2025,
                source_api="crossref",
            )
        ],
    )
    assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF")


# ── Commit 5: Citation renumbering, uncited pruning, abstracts & .tex/.bib ───

def test_citations_renumbered_and_uncited_dropped():
    """Citations in abstract + body (including [2]-[4] ranges) renumber by first appearance; uncited refs drop."""
    from app.agents.writer_agent import align_citations_and_references

    papers = [
        PaperReference(ref_number=i, title=f"Paper {i}", authors=[f"A{i}"], year=2024, source_api="arxiv")
        for i in range(1, 9)
    ]
    lit = LiteratureOutput(papers=papers, query_used=["cnn"])
    draft = WriterOutput(
        abstract="We extend [5] for edge classification.",
        index_terms=["CNN"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Intro builds on [5] and [7].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Baselines include [2]-[4].", is_placeholder=False),
        ],
    )

    aligned_draft, aligned_lit = align_citations_and_references(draft, lit)

    # First appearance order: 5 -> 1, 7 -> 2, 2 -> 3, 3 -> 4, 4 -> 5; uncited 1, 6, 8 dropped
    assert "[1]" in aligned_draft.abstract
    assert "[1] and [2]" in aligned_draft.sections[0].content
    assert "[3, 4, 5]" in aligned_draft.sections[1].content
    assert [(p.ref_number, p.title) for p in aligned_lit.papers] == [
        (1, "Paper 5"),
        (2, "Paper 7"),
        (3, "Paper 2"),
        (4, "Paper 3"),
        (5, "Paper 4"),
    ]


def test_latex_and_bib_citation_consistency(tmp_path):
    """Exported .tex and references.bib agree: every \\cite key is in .bib, every .bib entry is cited, ordered by first appearance."""
    import re
    from app.agents.writer_agent import align_citations_and_references
    from app.agents.formatter_agent import FormatterAgent

    papers = [
        PaperReference(ref_number=1, title="Unused Paper", authors=["U. One"], year=2020, source_api="arxiv"),
        PaperReference(ref_number=2, title="Second Cited", authors=["B. Two"], year=2022, doi="10.1000/two", source_api="crossref"),
        PaperReference(ref_number=3, title="Third Cited", authors=["C. Three"], year=2023, source_api="openalex"),
        PaperReference(ref_number=4, title="First Cited", authors=["D. Four"], year=2024, source_api="arxiv"),
    ]
    lit = LiteratureOutput(papers=papers, query_used=["cnn"])
    draft = WriterOutput(
        abstract="Abstract cites [4].",
        index_terms=["CNN"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Uses [4] and [2]-[3].", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content="Diagram in Fig. 1 with [2].", is_placeholder=False),
        ],
    )

    aligned_draft, aligned_lit = align_citations_and_references(draft, lit)
    assert aligned_draft.abstract == "Abstract cites [1]."
    assert "[1] and [2, 3]" in aligned_draft.sections[0].content

    # Also verify DOCX & PDF render cleanly with aligned citations/refs
    docx_out = tmp_path / "paper.docx"
    pdf_out = tmp_path / "paper.pdf"
    export_docx(docx_out, "Test", "Author", None, aligned_draft.abstract, aligned_draft.index_terms, aligned_draft.sections, aligned_lit.papers)
    FormatterAgent()._write_pdf(pdf_out, "Test", "Author", None, aligned_draft.abstract, aligned_draft.index_terms, aligned_draft.sections, aligned_lit.papers)
    assert docx_out.exists() and pdf_out.exists()

    # Export LaTeX + BibTeX zip
    tex_out = tmp_path / "paper.tex"
    zip_path = export_latex(tex_out, "Test", "Author", None, aligned_draft.abstract, aligned_draft.index_terms, aligned_draft.sections, aligned_lit.papers)

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert "paper.tex" in zf.namelist()
        assert "references.bib" in zf.namelist()
        tex_src = zf.read("paper.tex").decode("utf-8")
        bib_src = zf.read("references.bib").decode("utf-8")

    cite_keys_in_order: list[str] = []
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex_src):
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in cite_keys_in_order:
                cite_keys_in_order.append(k)

    bib_keys_in_order = re.findall(r"@\w+\{([^,\s]+),", bib_src)

    assert cite_keys_in_order == ["ref1", "ref2", "ref3"]
    assert bib_keys_in_order == cite_keys_in_order
    assert set(cite_keys_in_order) == set(bib_keys_in_order)
    assert "Unused Paper" not in bib_src


def test_literature_agent_populates_abstract_and_writer_prompt_includes_it():
    """LiteratureAgent extracts short abstracts (arXiv + OpenAlex) and WriterAgent shows them in prompt."""
    from app.agents.literature_agent import LiteratureAgent
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    lit_agent = LiteratureAgent()
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001</id>
        <title>Edge MobileNetV3</title>
        <summary>Quantized leaf classifier running offline on edge CPUs.</summary>
        <published>2024-01-10T00:00:00Z</published>
        <author><name>Jane Doe</name></author>
      </entry>
    </feed>"""
    arxiv_refs = lit_agent._parse_arxiv(arxiv_xml)
    assert len(arxiv_refs) == 1
    assert "Quantized leaf classifier" in (arxiv_refs[0].abstract or "")

    oa_ref = lit_agent._oa_to_ref({
        "title": "Plant Disease Survey",
        "authorships": [{"author": {"display_name": "John Smith"}}],
        "publication_year": 2023,
        "primary_location": {"source": {"display_name": "Sensors"}},
        "doi": "https://doi.org/10.1000/oa1",
        "abstract_inverted_index": {"Deep": [0], "CNNs": [1], "detect": [2], "leaf": [3], "blight.": [4]},
    })
    assert oa_ref.abstract == "Deep CNNs detect leaf blight."

    inp = ResearchPaperInput(
        title="Plant CNN",
        problem_statement="Crop losses occur due to late plant disease detection.",
        description="Edge CNN pipeline for leaf images.",
        technologies=["MobileNetV3"],
        methodology="Resizes leaf images and classifies disease.",
    )
    plan = PlannerOutput(sections=[IEEESectionPlan(section_name="I. Introduction", guidance="Intro")], search_queries=["plant"], index_terms=["CNN"], missing_info_flags=[])
    lit_out = LiteratureOutput(papers=[arxiv_refs[0].model_copy(update={"ref_number": 1})], query_used=["plant"])
    prompt = WriterAgent()._build_prompt(inp, plan, lit_out)
    assert "Quantized leaf classifier running offline on edge CPUs." in prompt


# ── Grounding v2 Commit 1: Design params, unlisted tools, versions & preservation ─

def test_user_details_preserved_untouched():
    """Everything the user typed (technologies, cosine similarity, top-k, dataset, chunking, embeddings) survives."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    dataset_desc = "Official university documents (admission brochure, academic regulations, course handbooks) in PDF format"
    inp = ResearchPaperInput(
        title="Retrieval-Augmented Generation Chatbot for University Student Queries",
        problem_statement="Students struggle to query institutional PDFs while chatbots hallucinate.",
        description="A RAG chatbot grounded solely in official PDFs.",
        technologies=["Python", "LangChain", "FAISS", "Sentence Transformers", "FastAPI", "React"],
        dataset=dataset_desc,
        methodology=(
            "Documents are split into overlapping chunks, embedded with Sentence Transformers, "
            "and indexed in FAISS for cosine similarity top-k retrieval."
        ),
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="IV. Implementation", guidance="Impl"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conc"),
        ],
        search_queries=["rag"],
        index_terms=["RAG", "FAISS"],
        missing_info_flags=[],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="RAG Paper", authors=["A. One"], year=2024, source_api="arxiv")],
        query_used=["rag"],
    )

    llm_json = json.dumps({
        "abstract": (
            " ".join(["context"] * 135) + " "
            f"We present a RAG chatbot over {dataset_desc} using FAISS, LangChain, "
            "Sentence Transformers, FastAPI, and React. Evaluation is [TO BE FILLED: evaluation metrics]."
        ),
        "index_terms": ["RAG"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Uses chunking and embeddings [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "Builds on prior retrieval work [1].", "is_placeholder": False},
            {
                "section_name": "III. Methodology",
                "content": (
                    "As shown in Fig. 1, PDFs undergo chunking and are embedded with Sentence Transformers, "
                    "stored in FAISS, and queried via top-k cosine similarity retrieval."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "IV. Implementation",
                "content": "The stack integrates Python, LangChain, FAISS, Sentence Transformers, FastAPI, and React.",
                "is_placeholder": False,
            },
            {"section_name": "V. Results and Discussion", "content": "Metrics are [TO BE FILLED: accuracy].", "is_placeholder": True},
            {"section_name": "VI. Conclusion", "content": "The system integrates FAISS and LangChain.", "is_placeholder": False},
        ],
    })

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_json):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)
    for expected in (
        "FAISS",
        "LangChain",
        "Sentence Transformers",
        "FastAPI",
        "React",
        "cosine similarity",
        "top-k",
        "embeddings",
        "chunking",
        dataset_desc,
    ):
        assert expected in combined, f"Expected user phrase missing: {expected}"


def test_writer_strips_design_params_unlisted_tools_and_versions():
    """Chunk sizes, top-k=5, 768-dim, all-MiniLM-L6-v2, PyMuPDF, Docker, Python 3.10, flat index, and 50 students are stripped cleanly."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    inp = ResearchPaperInput(
        title="Retrieval-Augmented Generation Chatbot",
        problem_statement="Students struggle to query scattered institutional PDF documents.",
        description="A RAG chatbot answering queries from official university PDFs.",
        technologies=["Python", "LangChain", "FAISS", "Sentence Transformers", "FastAPI", "React"],
        dataset="Official university documents in PDF format",
        methodology="PDFs are parsed, chunked, embedded with Sentence Transformers, and retrieved with FAISS cosine similarity.",
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="IV. Implementation", guidance="Impl"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conc"),
        ],
        search_queries=["rag"],
        index_terms=["RAG"],
        missing_info_flags=[],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="RAG", authors=["A"], year=2024, source_api="arxiv")],
        query_used=["rag"],
    )

    llm_json = json.dumps({
        "abstract": " ".join(["context"] * 145) + " Presents a RAG chatbot over PDFs. Evaluation is [TO BE FILLED: latency].",
        "index_terms": ["RAG"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Uses Sentence Transformers [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "See prior work [1].", "is_placeholder": False},
            {
                "section_name": "III. Methodology",
                "content": (
                    "As shown in Fig. 1, PDFs are segmented into 500-character chunks with a 50-character overlap, "
                    "producing 768-dimensional embeddings, and the top-k (k=5) neighbors are fetched."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "IV. Implementation",
                "content": (
                    "Built with Python 3.10, PyMuPDF, and 'all-MiniLM-L6-v2', stored in a flat index, "
                    "and containerized with Docker."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "V. Results and Discussion",
                "content": "Future user study with 50 students is [TO BE FILLED: precision].",
                "is_placeholder": True,
            },
            {"section_name": "VI. Conclusion", "content": "System architecture described.", "is_placeholder": False},
        ],
    })

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_json):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)
    for banned in ("500-character", "50-character", "768", "k=5", "PyMuPDF", "all-MiniLM-L6-v2", "3.10", "flat index", "Docker", "50 students"):
        assert banned not in combined, f"Banned parameter survived: {banned}"

    # Python tool name preserved without invented 3.10 version, and chunk phrasing stays readable
    assert "Python" in combined
    assert "chunks of [TO BE FILLED: chunk size]" in combined
    assert "vector index" in combined


# ── Grounding v2 Commit 2: Regression fixtures for 3b3ebcf5 and fa1437f8 ──────

def _assert_sentences_readable(text: str) -> None:
    import re
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for sent in sentences:
        s = sent.strip()
        assert s, f"Empty sentence found in: {text}"
        assert not re.fullmatch(r"[.,;:!?\s]+", s), f"Punctuation-only sentence: {s}"
        assert not re.match(r"^(?:And|But|Or|Nor|Yet|So)\b[,.\s]", s), f"Dangling conjunction start: {s}"


def test_regression_3b3ebcf5_grounding():
    """Full text of paper 3b3ebcf5 with Results blank strips all invented params, tools, claims, and uncited RW."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    inp = ResearchPaperInput(
        title="Retrieval-Augmented Generation Chatbot for University Student Queries",
        problem_statement="University students struggle to access accurate answers from official institutional PDFs.",
        description="A RAG-based chatbot answering student queries solely from official university documents.",
        technologies=["Python", "LangChain", "FAISS", "Sentence Transformers", "FastAPI", "React"],
        dataset="Official university documents (admission brochure, academic regulations, course handbooks) in PDF format",
        methodology=(
            "Official PDFs are split into overlapping chunks, embedded with Sentence Transformers, "
            "stored in FAISS, and queried with top-k cosine similarity before constrained LLM generation."
        ),
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="IV. Implementation", guidance="Impl"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=["rag university"],
        index_terms=["RAG", "FAISS"],
        missing_info_flags=[],
    )
    lit = LiteratureOutput(
        papers=[
            PaperReference(ref_number=i, title=f"Ref {i}", authors=["A"], year=2024, source_api="arxiv")
            for i in range(1, 7)
        ],
        query_used=["rag university"],
    )

    llm_3b3ebcf5 = json.dumps({
        "abstract": (
            " ".join(["context"] * 60) + " "
            "Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm for knowledge-aware question answering, "
            "yet its application to university-specific policy documents remains underexplored. This work presents a RAG-based "
            "chatbot that answers student queries solely from official university PDFs, ensuring factual consistency and source "
            "traceability. Official documents—including admission brochures, academic regulations, and course handbooks—are parsed, "
            "split into overlapping chunks, and embedded with a Sentence-Transformers model. The embeddings are indexed in FAISS, "
            "and for each user query the system retrieves the top-k most similar chunks by cosine similarity. Preliminary evaluations "
            "demonstrate that the system can locate relevant passages within [TO BE FILLED: latency] and produce responses that "
            "reference the source documents. Future work will assess user satisfaction."
        ),
        "index_terms": ["RAG", "FAISS"],
        "sections": [
            {
                "section_name": "I. Introduction",
                "content": (
                    "University students frequently rely on chat interfaces. This paper introduces a RAG system using FAISS and "
                    "Sentence-Transformers. The resulting chatbot delivers accurate, source-referenced answers to student inquiries."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "II. Related Work",
                "content": (
                    "RAG has been applied to academic search [1]. Prior studies have demonstrated the effectiveness of "
                    "Sentence-Transformers [2] and FAISS [3]. LangChain supports document pipelines [4]. Recent multi-agent "
                    "studies [5] and PDF RAG work [6] motivate our design. The system also leverages overlapping chunking to "
                    "preserve contextual continuity, a technique validated in prior retrieval studies."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "III. Methodology",
                "content": (
                    "The proposed architecture is illustrated in Fig. 1. PDF documents are parsed, then segmented into "
                    "500-character chunks with a 50-character overlap. Each chunk produces 768-dimensional embeddings via "
                    "Sentence-Transformers [2]. During inference, the top-k (k=5) nearest neighbors by cosine similarity are "
                    "retrieved and passed via LangChain to FastAPI and React."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "IV. Implementation",
                "content": (
                    "The implementation stack comprises Python 3.10, LangChain, FAISS, and Sentence-Transformers. PDF parsing is "
                    "performed with PyMuPDF, while embeddings use 'all-MiniLM-L6-v2'. The FAISS index is persisted to disk as a "
                    "flat index behind FastAPI and React, containerized with Docker."
                ),
                "is_placeholder": False,
            },
            {
                "section_name": "V. Results and Discussion",
                "content": (
                    "Preliminary qualitative assessments indicate that the chatbot retrieves segments. Future evaluations will "
                    "involve a user study with a sample of 50 students measuring [TO BE FILLED: F1]."
                ),
                "is_placeholder": True,
            },
            {
                "section_name": "VI. Conclusion",
                "content": (
                    "The study demonstrates the feasibility of a retrieval-augmented chatbot answering queries with FAISS and "
                    "Sentence-Transformers. While quantitative evaluation is pending, early qualitative results suggest that "
                    "the approach can provide accurate, context-aware responses."
                ),
                "is_placeholder": False,
            },
        ],
    })

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_3b3ebcf5):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)
    for banned in (
        "500-character",
        "50-character",
        "768",
        "k=5",
        "PyMuPDF",
        "all-MiniLM-L6-v2",
        "Python 3.10",
        "Docker",
        "50 students",
        "preliminary evaluations demonstrate",
        "validated in prior",
        "early qualitative results",
        "demonstrates the feasibility",
    ):
        assert banned.lower() not in combined.lower(), f"Banned 3b3ebcf5 token survived: {banned}"

    # User technologies and generic concepts remain intact
    for preserved in ("FAISS", "LangChain", "FastAPI", "React", "cosine similarity", "top-k"):
        assert preserved in combined, f"Missing preserved user term: {preserved}"

    _assert_sentences_readable(out.abstract)
    for sec in out.sections:
        _assert_sentences_readable(sec.content)


def test_regression_fa1437f8_grounding():
    """Full text of plant-disease paper fa1437f8 with Results blank strips invented metrics, hardware, and model variant."""
    from app.schemas.paper import PlannerOutput, IEEESectionPlan

    inp = ResearchPaperInput(
        title="Real-Time Plant Disease Detection Using Lightweight CNNs on Edge Devices",
        problem_statement="Manual crop disease identification is slow for rural farmers.",
        description="A lightweight MobileNetV3-based leaf classifier converted to TensorFlow Lite for edge inference.",
        technologies=["Python", "TensorFlow", "TensorFlow Lite", "MobileNetV3", "OpenCV", "Raspberry Pi"],
        dataset="PlantVillage",
        methodology="Leaf images are resized to 224x224, augmented, and used to fine-tune MobileNetV3 before TensorFlow Lite conversion.",
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=["plant disease"],
        index_terms=["PlantVillage", "MobileNetV3"],
        missing_info_flags=[],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="LeafNet", authors=["A"], year=2024, source_api="arxiv")],
        query_used=["plant disease"],
    )

    llm_fa1437f8 = json.dumps({
        "abstract": (
            " ".join(["context"] * 130) + " "
            "This work presents a MobileNetV3 classifier on PlantVillage maintaining sub\u2011100\u202fms inference latency "
            "on a Raspberry\u202fPi\u202f4. The resulting model occupies 3.2\u202fMB and delivers 94.3\u202f% top\u20111 accuracy, "
            "outperforming several state\u2011of\u2011the\u2011art baselines [1]."
        ),
        "index_terms": ["MobileNetV3"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Builds a MobileNetV3 pipeline on Raspberry Pi [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "Lightweight edge models have been studied [1].", "is_placeholder": False},
            {
                "section_name": "III. Methodology",
                "content": (
                    "As shown in Fig. 1, PlantVillage images are resized to 224x224, augmented by 30° and ±20%. "
                    "A MobileNetV3-small backbone is fine-tuned with learning rate 1e-4 over 25 epochs, achieving 90 ms "
                    "on a Raspberry Pi 4 in Python 3.10 and TensorFlow 2.x."
                ),
                "is_placeholder": False,
            },
            {"section_name": "V. Results and Discussion", "content": "Early results show 94.3% accuracy.", "is_placeholder": True},
            {"section_name": "VI. Conclusion", "content": "Demonstrates the feasibility of offline inference.", "is_placeholder": False},
        ],
    })

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_fa1437f8):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)
    for banned in ("94.3%", "3.2 MB", "90 ms", "100 ms", "25 epochs", "1e-4", "Raspberry Pi 4", "MobileNetV3-small", "outperforming", "state-of-the-art"):
        assert banned.lower() not in combined.lower(), f"Banned fa1437f8 token survived: {banned}"

    assert "224x224" in combined
    assert "MobileNetV3" in combined
    _assert_sentences_readable(out.abstract)


# ── Grounding v2 Commit 3: Reviewer v2 checks & internal consistency ──────────

def test_reviewer_v2_flags_design_params_outcomes_uncited_rw_and_dim_mismatch():
    """Reviewer flags design params, unlisted tools/versions, outcome claims, uncited RW, and 384/768 mismatch with sentence + reason."""
    inp = ResearchPaperInput(
        title="RAG Chatbot",
        problem_statement="Students struggle to query scattered institutional PDFs.",
        description="A RAG chatbot grounded in official university PDFs.",
        technologies=["Python", "LangChain", "FAISS", "Sentence Transformers", "FastAPI", "React"],
        dataset="Official university documents in PDF format",
        methodology="PDFs are split into chunks, embedded with Sentence Transformers, and indexed in FAISS for cosine similarity.",
        results=None,
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="RAG", authors=["A"], year=2024, source_api="arxiv")],
        query_used=["rag"],
    )
    bad_draft = WriterOutput(
        abstract=" ".join(["word"] * 110) + " Preliminary evaluations demonstrate low latency [1].",
        index_terms=["RAG"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Delivers accurate answers [1].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Uses chunking validated in prior retrieval studies.", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content="Fig. 1 splits PDFs into 500-character chunks, 768-dimensional embeddings, k=5.", is_placeholder=False),
            DraftSection(section_name="IV. Implementation", content="Built with Python 3.10, PyMuPDF, all-MiniLM-L6-v2, and Docker in a flat index.", is_placeholder=False),
            DraftSection(section_name="V. Results and Discussion", content="Evaluated on 50 students [TO BE FILLED: F1].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Demonstrates the feasibility of RAG.", is_placeholder=False),
        ],
    )

    review = asyncio.run(
        ReviewerAgent().run(bad_draft, lit, figure={"id": "fig1", "caption": "RAG"}, input_data=inp)
    )
    assert review.passed is False
    error_msgs = [w.message for w in review.warnings if w.severity == "error"]
    joined = "\n".join(error_msgs)

    for expected in (
        "500-character",
        "768-dimensional",
        "k=5",
        "Python 3.10",
        "PyMuPDF",
        "all-MiniLM-L6-v2",
        "Docker",
        "flat index",
        "50 students",
        "Preliminary evaluations demonstrate",
        "Delivers accurate",
        "Uncited Related Work claim",
        "produces 384-dimensional embeddings, not 768-dimensional",
        "Sentence:",
    ):
        assert expected in joined, f"Expected Reviewer error containing '{expected}', got:\n{joined}"


def test_reviewer_v2_allows_user_technologies_and_common_terms():
    """User-listed technologies and common terms (cosine similarity, top-k, embeddings, chunking) are NOT flagged."""
    inp = ResearchPaperInput(
        title="Retrieval-Augmented Generation Chatbot",
        problem_statement="Students struggle to search scattered institutional PDFs.",
        description="A RAG chatbot answering queries from official university PDFs.",
        technologies=["Python", "LangChain", "FAISS", "Sentence Transformers", "FastAPI", "React"],
        dataset="Official university documents (admission brochure, academic regulations, course handbooks) in PDF format",
        methodology="PDFs undergo chunking, Sentence Transformers embeddings, and FAISS top-k cosine similarity retrieval.",
        results=None,
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="RAG", authors=["A"], year=2024, source_api="arxiv")],
        query_used=["rag"],
    )
    clean_draft = WriterOutput(
        abstract=" ".join(["word"] * 150) + " Uses FAISS and Sentence Transformers [1]. Evaluation is [TO BE FILLED: latency].",
        index_terms=["RAG", "FAISS"],
        sections=[
            DraftSection(section_name="I. Introduction", content="The chatbot uses LangChain, FastAPI, and React [1].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Prior work validated semantic retrieval [1].", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content="Fig. 1 shows chunking, embeddings, FAISS, and top-k cosine similarity.", is_placeholder=False),
            DraftSection(section_name="IV. Implementation", content="Built using Python, LangChain, FAISS, Sentence Transformers, FastAPI, and React.", is_placeholder=False),
            DraftSection(section_name="V. Results and Discussion", content="Evaluation is [TO BE FILLED: accuracy].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Summarizes the architecture and pending evaluation.", is_placeholder=False),
        ],
    )

    review = asyncio.run(
        ReviewerAgent().run(clean_draft, lit, figure={"id": "fig1", "caption": "RAG"}, input_data=inp)
    )
    assert review.passed is True, f"Unexpected Reviewer errors: {[w for w in review.warnings if w.severity == 'error']}"


def test_citation_exception_allows_cited_ref_term_and_flags_uncited():
    """
    Citation exception: terms (like 'MobileNetV3') appearing in a sentence with citation [5]
    must survive in BOTH Writer and Reviewer when reference 5's title/abstract contains them,
    while the same name WITHOUT a citation or user input is flagged/replaced.
    """
    from app.agents.writer_agent import WriterAgent
    from app.agents.reviewer_agent import ReviewerAgent

    inp = ResearchPaperInput(
        title="Edge Crop Disease Classifier",
        problem_statement="Farmers need on-device disease screening from leaf imagery.",
        description="Lightweight leaf classification workflow.",
        technologies=["Python"],
        methodology="Leaf images are classified after preprocessing as shown in Fig. 1.",
        results=None,
    )
    refs = [
        PaperReference(ref_number=1, title="Plant Leaf Classification Survey", authors=["A. Roy"], venue="IEEE", year=2023, source_api="openalex"),
        PaperReference(ref_number=5, title="Searching for MobileNetV3 on Edge Hardware", authors=["A. Howard"], venue="ICCV", year=2019, source_api="arxiv"),
    ]
    lit = LiteratureOutput(papers=refs, query_used=["edge crop disease"])

    draft = WriterOutput(
        abstract=" ".join(["study"] * 145) + " We design a leaf classification workflow using Python. Metrics remain [TO BE FILLED: accuracy].",
        index_terms=["edge", "plant"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Leaf screening requires lightweight workflows [1].", is_placeholder=False),
            DraftSection(
                section_name="II. Related Work",
                content=(
                    "Prior architecture MobileNetV3 reduced mobile latency in visual recognition [5]. "
                    "By contrast, MobileNetV3 was also assumed for our private pipeline without citation."
                ),
                is_placeholder=False,
            ),
            DraftSection(section_name="III. Methodology", content="The workflow shown in Fig. 1 processes images using Python.", is_placeholder=False),
            DraftSection(section_name="V. Results and Discussion", content="Accuracy is [TO BE FILLED: accuracy].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Summarizes the workflow awaiting [TO BE FILLED: evaluation].", is_placeholder=False),
        ],
    )

    # 1. Reviewer check BEFORE Writer stripping: cited sentence [5] passes, uncited sentence fails
    rev_before = asyncio.run(
        ReviewerAgent().run(draft, lit, figure={"id": "fig1", "caption": "Workflow"}, input_data=inp)
    )
    err_msgs = [w.message for w in rev_before.warnings if w.severity == "error"]
    assert any("MobileNetV3" in m and "without citation" in m for m in err_msgs), f"Uncited MobileNetV3 should be flagged: {err_msgs}"
    assert not any("[5]" in m and "MobileNetV3" in m for m in err_msgs), f"Cited MobileNetV3 [5] should NOT be flagged: {err_msgs}"

    # 2. Writer grounding: keeps cited "MobileNetV3 ... [5]", replaces uncited "MobileNetV3"
    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    rw_text = grounded.sections[1].content
    assert "MobileNetV3 reduced mobile latency in visual recognition [5]." in rw_text
    assert "without citation" in rw_text
    # Ensure uncited second occurrence of MobileNetV3 was replaced
    assert rw_text.count("MobileNetV3") == 1, f"Expected exactly 1 surviving cited MobileNetV3, got: {rw_text}"

    # 3. Reviewer check AFTER Writer grounding: passes cleanly
    rev_after = asyncio.run(
        ReviewerAgent().run(grounded, lit, figure={"id": "fig1", "caption": "Workflow"}, input_data=inp)
    )
    assert rev_after.passed is True, f"Unexpected Reviewer errors after grounding: {[w for w in rev_after.warnings if w.severity == 'error']}"
