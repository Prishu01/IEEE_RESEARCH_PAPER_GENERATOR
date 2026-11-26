"""
Phase E Tests — 4 IEEE Diagram Types, Fact-Sheet Grounding of Diagram Specs,
Editable Nodes/Edges Rendering, and Custom Diagram Upload
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import main
from app.agents.diagram_agent import (
    VALID_DIAGRAM_TYPES,
    build_demo_diagram,
    diagram,
    ground_diagram_spec,
    validate_diagram_spec,
)
from app.diagrams import render as render_diagram
from app.schemas.paper import (
    DraftSection,
    FigureItem,
    GeneratedPaperResponse,
    PaperReference,
    ResearchPaperInput,
    ReviewerOutput,
)
from app.services import paper_store
from app.services.figures import FIGURES_DIR


def _make_png_bytes(color=(40, 40, 40)) -> bytes:
    img = Image.new("RGB", (200, 120), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _seed_paper_for_diagram(paper_id: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    diag_path = FIGURES_DIR / f"{paper_id}_diag1.png"
    diag_spec = {
        "id": "fig1",
        "diagram_type": "architecture",
        "caption": "Initial system architecture",
        "nodes": [
            {"id": "n1", "label": "FastAPI Input"},
            {"id": "n2", "label": "PyTorch Engine"},
            {"id": "n3", "label": "Output Store"},
        ],
        "edges": [
            {"from": "n1", "to": "n2", "label": "features"},
            {"from": "n2", "to": "n3", "label": "predictions"},
        ],
    }
    rendered = render_diagram(diag_spec, diag_path)
    assert rendered and Path(rendered).exists()

    inp = ResearchPaperInput(
        title="Grounded Pipeline Verification",
        problem_statement="Validate grounded diagram rendering across types.",
        description="System combining FastAPI and PyTorch.",
        technologies=["FastAPI", "PyTorch"],
        dataset="SensorSet-50",
        methodology="FastAPI ingests inputs for PyTorch processing.",
        diagram_type="architecture",
    )
    fig1 = FigureItem(
        id="fig1",
        caption=diag_spec["caption"],
        image_path=str(diag_path),
        url=f"/figures/{diag_path.name}",
        section_name="III. Methodology",
        figure_number=1,
        is_diagram=True,
    )
    sections = [
        DraftSection(section_name="I. Introduction", content="Introduces FastAPI pipeline [1].", is_placeholder=False),
        DraftSection(section_name="II. Related Work", content="Prior work [1].", is_placeholder=False),
        DraftSection(section_name="III. Methodology", content="FastAPI feeds PyTorch as shown in Fig. 1.", is_placeholder=False),
        DraftSection(section_name="V. Results and Discussion", content="[TO BE FILLED: experimental results].", is_placeholder=True),
        DraftSection(section_name="VI. Conclusion", content="Concludes system design.", is_placeholder=False),
    ]
    refs = [PaperReference(ref_number=1, title="FastAPI Architecture Study", authors=["B. Rao"], year=2024, source_api="openalex")]
    resp = GeneratedPaperResponse(
        paper_id=paper_id,
        title=inp.title,
        abstract=" ".join(["word"] * 110) + ". Uses FastAPI [1].",
        index_terms=["FastAPI", "PyTorch"],
        sections=sections,
        references=refs,
        reviewer_report=ReviewerOutput(passed=True, warnings=[]),
        figure=fig1,
        figures=[fig1],
        diagram_spec=diag_spec,
    )
    asyncio.run(
        paper_store.save_paper_record(
            paper_id,
            {
                "paper_id": paper_id,
                "title": inp.title,
                "input_data": inp.model_dump(),
                "paper": resp.model_dump(),
                "diagram_spec": diag_spec,
                "original_abstract": resp.abstract,
                "original_sections": [s.model_dump() for s in sections],
                "all_references": [r.model_dump() for r in refs],
            },
        )
    )
    return diag_path


def test_all_four_diagram_types_render_valid_png(tmp_path):
    """Demo and spec renderer produce valid PNGs for all 4 IEEE diagram types."""
    for dtype in sorted(VALID_DIAGRAM_TYPES):
        spec = build_demo_diagram(
            ["User Upload", "Validate Check?", "PostgreSQL Store", "FastAPI Engine"],
            title="Test Architecture",
            diagram_type=dtype,
        )
        assert spec["diagram_type"] == dtype
        out_png = tmp_path / f"{dtype}.png"
        result = render_diagram(spec, out_png)
        assert result is not None
        assert out_png.exists()
        raw = out_png.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        with Image.open(out_png) as img:
            assert img.width > 100 and img.height > 40


def test_validate_diagram_spec_enforces_limits_and_references():
    """Validator rejects >10 nodes, >14 edges, bad edge endpoints, and HTML tags."""
    too_many_nodes = {
        "nodes": [{"id": f"n{i}", "label": f"Step {i}"} for i in range(11)],
        "edges": [],
    }
    spec, err = validate_diagram_spec(too_many_nodes)
    assert spec is None and "10" in err

    too_many_edges = {
        "nodes": [{"id": "n1", "label": "Start"}, {"id": "n2", "label": "End"}],
        "edges": [{"from": "n1", "to": "n2"} for _ in range(15)],
    }
    spec, err = validate_diagram_spec(too_many_edges)
    assert spec is None and "14" in err

    bad_edge = {
        "nodes": [{"id": "n1", "label": "Start"}],
        "edges": [{"from": "n1", "to": "n99"}],
    }
    spec, err = validate_diagram_spec(bad_edge)
    assert spec is None and "n99" in err

    html_label = {
        "nodes": [{"id": "n1", "label": "<b>Bad</b>"}],
        "edges": [],
    }
    spec, err = validate_diagram_spec(html_label)
    assert spec is None


def test_diagram_grounding_strips_hallucinated_tools_and_preserves_fact_sheet():
    """Hallucinated libraries/metrics in LLM diagram output are stripped while Fact Sheet + generic words survive."""
    inp = ResearchPaperInput(
        title="Grounded FastAPI Orchestration",
        problem_statement="Reduce latency in document retrieval.",
        description="Uses FastAPI and PostgreSQL with a Vector Store.",
        technologies=["FastAPI", "PostgreSQL"],
        methodology="FastAPI forwards requests through a Dispatcher into PostgreSQL.",
        diagram_type="data_flow",
    )

    def fake_llm(**kwargs):
        return json.dumps(
            {
                "diagram_type": "data_flow",
                "caption": "FastAPI with Redis 7.0 achieving 98% throughput",
                "nodes": [
                    {"id": "n1", "label": "FastAPI Gateway"},
                    {"id": "n2", "label": "Redis Cache"},
                    {"id": "n3", "label": "ResNet-50 Scorer"},
                    {"id": "n4", "label": "PostgreSQL Storage"},
                ],
                "edges": [
                    {"from": "n1", "to": "n2", "label": "64 GB stream"},
                    {"from": "n2", "to": "n4", "label": "data"},
                ],
            }
        )

    spec = diagram(fake_llm, inp)
    assert spec is not None
    assert spec["diagram_type"] == "data_flow"
    labels = " | ".join(n["label"] for n in spec["nodes"])
    edge_labels = " | ".join(e.get("label", "") for e in spec["edges"])
    combined = f"{spec['caption']} | {labels} | {edge_labels}"

    # Fact sheet & generic roles survive
    assert "FastAPI" in labels
    assert "PostgreSQL" in labels
    assert "Cache" in labels
    assert "Gateway" in labels

    # Hallucinated tools & numbers must not survive
    for forbidden in ("Redis", "ResNet-50", "98%", "64 GB", "7.0"):
        assert forbidden not in combined


def test_diagram_caption_word_boundary_trimming_and_fig_prefix_stripping():
    """Diagram captions strip leading 'Fig. 1.', survive cleanly >60 chars up to 140 chars, and trim at word boundary with ellipsis."""
    inp = ResearchPaperInput(
        title="Programmable Low-Power Agricultural Irrigation Telemetry Pipeline",
        problem_statement="Reduce groundwater waste on smallholder farms.",
        description="Wireless soil moisture aggregation workflow using Arduino and FastAPI telemetry sensors.",
        technologies=["Arduino", "FastAPI"],
        methodology="Field nodes transmit telemetry via Arduino gateways to FastAPI storage.",
        diagram_type="architecture",
    )

    mid_caption = "Fig. 1. System architecture of the proposed agricultural irrigation pipeline with Arduino nodes and FastAPI backend"
    spec_mid = ground_diagram_spec(
        {"diagram_type": "architecture", "caption": mid_caption, "nodes": [{"id": "n1", "label": "Arduino"}], "edges": []},
        inp,
    )
    assert not spec_mid["caption"].lower().startswith("fig.")
    assert len(spec_mid["caption"]) > 60
    assert spec_mid["caption"].endswith("backend")

    very_long_caption = (
        "Fig. 1: End-to-end architecture detailing continuous agricultural telemetry acquisition, threshold validation, "
        "field gateway coordination, persistence workflows, and multi-stage alerting for smallholder farms"
    )
    spec_long = ground_diagram_spec(
        {"diagram_type": "architecture", "caption": very_long_caption, "nodes": [{"id": "n1", "label": "Arduino"}], "edges": []},
        inp,
    )
    assert len(spec_long["caption"]) <= 140
    assert spec_long["caption"].endswith("...")
    # Ensure last trimmed word before ellipsis is a complete word from the original caption, not cut mid-word
    stem_before_dots = spec_long["caption"][:-3].split()[-1]
    assert re.search(rf"\b{re.escape(stem_before_dots)}\b", very_long_caption)


def test_diagram_update_and_custom_upload_endpoints():
    """PUT /diagram re-renders editable nodes/edges; POST /diagram/upload replaces diagram figure."""
    paper_id = str(uuid.uuid4())
    diag_path = _seed_paper_for_diagram(paper_id)
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id
    created_files: list[Path] = [diag_path]

    try:
        with patch("app.services.paper_store.get_db", return_value=None):
            client = TestClient(main.app)

            # 1. Invalid spec (>10 nodes) rejected cleanly
            bad_res = client.put(
                f"/papers/{paper_id}/diagram",
                json={
                    "diagram_type": "flowchart",
                    "caption": "Too big",
                    "nodes": [{"id": f"n{i}", "label": f"Step {i}"} for i in range(11)],
                    "edges": [],
                },
            )
            assert bad_res.status_code in (400, 422)

            # 2. Valid spec updates diagram_spec and renders a fresh PNG
            ok_res = client.put(
                f"/papers/{paper_id}/diagram",
                json={
                    "diagram_type": "sequence",
                    "caption": "Updated FastAPI Sequence Flow",
                    "nodes": [
                        {"id": "n1", "label": "Client"},
                        {"id": "n2", "label": "FastAPI"},
                        {"id": "n3", "label": "PyTorch Model"},
                    ],
                    "edges": [
                        {"from": "n1", "to": "n2", "label": "1. request"},
                        {"from": "n2", "to": "n3", "label": "2. infer"},
                    ],
                },
            )
            assert ok_res.status_code == 200, ok_res.text
            body = ok_res.json()
            assert body["diagram_spec"]["diagram_type"] == "sequence"
            assert body["diagram_spec"]["caption"] == "Updated FastAPI Sequence Flow"
            assert body["figure"]["caption"] == "Updated FastAPI Sequence Flow"
            new_url = body["figure"]["url"]
            new_disk = FIGURES_DIR / Path(new_url).name
            created_files.append(new_disk)
            assert new_disk.exists()

            # 3. Invalid custom upload rejected cleanly
            bad_upload = client.post(
                f"/papers/{paper_id}/diagram/upload",
                files={"file": ("evil.png", b"not-a-real-png", "image/png")},
                data={"caption": "Bad Diagram"},
            )
            assert bad_upload.status_code == 400

            # 4. Valid custom diagram upload replaces the diagram image
            good_png = _make_png_bytes((75, 75, 75))
            up_res = client.post(
                f"/papers/{paper_id}/diagram/upload",
                files={"file": ("custom_diag.png", good_png, "image/png")},
                data={"caption": "User Drawn Architecture"},
            )
            assert up_res.status_code == 200, up_res.text
            up_body = up_res.json()
            assert up_body["figure"]["is_diagram"] is True
            assert up_body["figure"]["caption"] == "User Drawn Architecture"
            uploaded_disk = FIGURES_DIR / Path(up_body["figure"]["url"]).name
            created_files.append(uploaded_disk)
            assert uploaded_disk.exists()
            assert uploaded_disk.name != Path(new_url).name
    finally:
        for p in created_files:
            if p.exists():
                p.unlink()
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
