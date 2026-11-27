"""
Phase F Tests — 4-Format Exports (DOCX, LaTeX .zip, PDF, Markdown),
Unicode Glyph Sanitization, No Duplicated Roman Headings, Bidirectional BibTeX Order,
and pdflatex Compilation with ReportLab Fallback
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import shutil
import uuid
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

import docx
from fastapi.testclient import TestClient
from PIL import Image

import main
from app.agents.formatter_agent import FormatterAgent, find_pdflatex
from app.agents.writer_agent import align_citations_and_references
from app.diagrams import render as render_diagram
from app.schemas.paper import (
    DraftSection,
    FigureItem,
    GeneratedPaperResponse,
    LiteratureOutput,
    PaperReference,
    ResearchPaperInput,
    ReviewerOutput,
    WriterOutput,
)
from app.services import paper_store
from app.services.figures import FIGURES_DIR


def _make_png_bytes(color=(50, 90, 130)) -> bytes:
    img = Image.new("RGB", (180, 110), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Decode ReportLab ASCII85+Flate streams into searchable ASCII text."""
    chunks: list[str] = [pdf_bytes.decode("latin-1", errors="ignore")]
    for match in re.finditer(rb"stream[\r\n]*(.*?)endstream", pdf_bytes, re.DOTALL):
        s_bytes = match.group(1).strip()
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
    return "\n".join(chunks)


def test_four_format_exports_preserve_edit_figures_headings_glyphs_and_bib_order(tmp_path):
    """All 4 exports keep user edit 'accuracy 91.2%', Fig. 1 & Fig. 2, zero bad glyphs/II. II., and ordered BibTeX."""
    paper_id = str(uuid.uuid4())
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig1_path = FIGURES_DIR / f"{paper_id}_diag.png"
    fig2_path = FIGURES_DIR / f"{paper_id}_res.png"

    render_diagram(
        {
            "id": "fig1",
            "diagram_type": "architecture",
            "caption": "FastAPI Pipeline Overview",
            "nodes": [{"id": "n1", "label": "FastAPI"}, {"id": "n2", "label": "Output"}],
            "edges": [{"from": "n1", "to": "n2", "label": "flow"}],
        },
        fig1_path,
    )
    fig2_path.write_bytes(_make_png_bytes((120, 40, 40)))

    try:
        refs_in = [
            PaperReference(ref_number=1, title="Unused Reference", authors=["Z. Zero"], year=2019, source_api="arxiv"),
            PaperReference(ref_number=2, title="Second Cited Work", authors=["B. Two"], year=2022, doi="10.1000/b", source_api="crossref"),
            PaperReference(ref_number=3, title="First Cited Architecture", authors=["A. One"], year=2024, url="https://example.org/one", source_api="openalex"),
        ]
        # Deliberately include U+2011, U+202F, black square U+25A0, replacement U+FFFD, duplicated Roman numerals
        raw_draft = WriterOutput(
            abstract=" ".join(["summary"] * 100) + " Real\u2011time sub\u2011100\u202fms system builds on [3].",
            index_terms=["FastAPI", "Evaluation"],
            sections=[
                DraftSection(section_name="I. I. Introduction", content="Motivation from [3]\u25a0 and [2]\ufffd.", is_placeholder=False),
                DraftSection(section_name="II. II. Related Work", content="Prior work [2] vs [3].", is_placeholder=False),
                DraftSection(section_name="III. Methodology", content="Workflow is shown in Fig. 1 with [3].", is_placeholder=False),
                DraftSection(section_name="IV. Results and Discussion", content="User observed accuracy 91.2% in Fig. 2.", is_placeholder=False, user_edited=True),
                DraftSection(section_name="V. Conclusion", content="Concludes grounded draft.", is_placeholder=False),
            ],
        )
        aligned_draft, aligned_lit = align_citations_and_references(raw_draft, LiteratureOutput(papers=refs_in, query_used=[]))

        figs = [
            {"id": "fig1", "caption": "FastAPI Pipeline Overview", "image_path": str(fig1_path), "section_name": "III. Methodology", "figure_number": 1},
            {"id": "fig2", "caption": "User Accuracy Chart", "image_path": str(fig2_path), "section_name": "IV. Results and Discussion", "figure_number": 2},
        ]
        with patch("app.agents.formatter_agent.find_pdflatex", return_value=(None, None)):
            result = asyncio.run(
                FormatterAgent().run(
                    paper_id=paper_id,
                    title="Grounded Export Evaluation — IEEE\u2011Test",
                    writer_output=aligned_draft,
                    literature=aligned_lit,
                    author_names="P. Verma",
                    affiliation="IEEE Lab",
                    figure=figs[0],
                    figures=figs,
                )
            )

        assert result["pdf_method"] == "reportlab"
        tex_path = Path(result["latex_path"])
        zip_path = Path(result["zip_path"])
        docx_path = Path(result["docx_path"])
        pdf_path = Path(result["pdf_path"])
        md_path = Path(result["markdown_path"])
        bib_path = tex_path.parent / "references.bib"

        for p in (tex_path, zip_path, docx_path, pdf_path, md_path, bib_path):
            assert p.exists() and p.stat().st_size > 0

        # 1. Inspect LaTeX + BibTeX + Zip
        tex_text = tex_path.read_text(encoding="utf-8")
        bib_text = bib_path.read_text(encoding="utf-8")
        assert "accuracy 91.2\\%" in tex_text
        assert r"\includegraphics[width=\columnwidth]{figures/fig1.png}" in tex_text
        assert r"\includegraphics[width=\columnwidth]{figures/fig2.png}" in tex_text
        assert "I. Introduction" not in tex_text  # IEEEtran uses \section{Introduction} without manual Roman prefix
        assert r"\section{Introduction}" in tex_text
        assert r"\section{Related Work}" in tex_text
        for bad in ("\u2011", "\u202f", "\u25a0", "\u25a1", "\ufffd"):
            assert bad not in tex_text
            assert bad not in bib_text

        cite_order: list[str] = []
        for grp in re.findall(r"\\cite\{([^}]+)\}", tex_text):
            for k in grp.split(","):
                k = k.strip()
                if k and k not in cite_order:
                    cite_order.append(k)
        bib_keys = re.findall(r"@article\{(ref\d+),", bib_text)
        assert cite_order == ["ref1", "ref2"]
        assert bib_keys == cite_order
        assert "Unused Reference" not in bib_text

        with zipfile.ZipFile(str(zip_path), "r") as zf:
            names = set(zf.namelist())
            assert f"{paper_id}.tex" in names
            assert "references.bib" in names
            assert "figures/fig1.png" in names
            assert "figures/fig2.png" in names

        # 2. Inspect DOCX
        doc = docx.Document(str(docx_path))
        docx_all = "\n".join(p.text for p in doc.paragraphs)
        assert "accuracy 91.2%" in docx_all
        assert "Fig. 1. FastAPI Pipeline Overview" in docx_all
        assert "Fig. 2. User Accuracy Chart" in docx_all
        assert "I. I." not in docx_all and "II. II." not in docx_all
        assert len(doc.inline_shapes) == 2

        # 3. Inspect PDF
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF")
        pdf_text = _extract_pdf_text(pdf_bytes)
        assert "accuracy 91.2%" in pdf_text
        assert "Fig. 1." in pdf_text
        assert "Fig. 2." in pdf_text
        assert "I. I." not in pdf_text and "II. II." not in pdf_text
        for bad in ("\u25a0", "\u25a1", "\ufffd"):
            assert bad not in pdf_text

        # 4. Inspect Markdown
        md_text = md_path.read_text(encoding="utf-8")
        assert "accuracy 91.2%" in md_text
        assert "![Fig. 1. FastAPI Pipeline Overview](figures/fig1.png)" in md_text
        assert "![Fig. 2. User Accuracy Chart](figures/fig2.png)" in md_text
        assert "## I. INTRODUCTION" in md_text
        assert "I. I." not in md_text and "II. II." not in md_text
        assert "## References" in md_text
        for bad in ("\u2011", "\u202f", "\u25a0", "\u25a1", "\ufffd"):
            assert bad not in md_text
    finally:
        for p in (fig1_path, fig2_path):
            if p.exists():
                p.unlink()
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)


def test_markdown_download_endpoint_and_pdflatex_paths(tmp_path):
    """GET /download/{id}/markdown serves .md; FormatterAgent uses pdflatex when present or ReportLab fallback."""
    paper_id = str(uuid.uuid4())
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{paper_id}.md"
    md_path.write_text("# Export Test\n\n**Abstract**— Sample text.\n", encoding="utf-8")

    try:
        client = TestClient(main.app)
        res = client.get(f"/papers/download/{paper_id}/markdown")
        assert res.status_code == 200
        assert "text/markdown" in res.headers["content-type"]
        assert "# Export Test" in res.text

        missing = client.get(f"/papers/download/{uuid.uuid4()}/markdown")
        assert missing.status_code == 404
    finally:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)

    # Test mocked pdflatex success path
    mock_pid = str(uuid.uuid4())
    mock_out = Path(__file__).resolve().parents[1] / "outputs" / mock_pid

    def fake_subprocess_run(cmd, cwd=None, **kwargs):
        exe_name = Path(cmd[0]).name.lower()
        work = Path(cwd)
        if "pdflatex" in exe_name:
            (work / f"{mock_pid}.aux").write_text("\\citation{ref1}\n", encoding="utf-8")
            (work / f"{mock_pid}.pdf").write_bytes(b"%PDF-1.4\n%mocked-pdflatex\n")
        return type("Proc", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()

    try:
        draft = WriterOutput(
            abstract=" ".join(["word"] * 100) + ". Uses [1].",
            index_terms=["Testing"],
            sections=[
                DraftSection(section_name="I. Introduction", content="Uses [1].", is_placeholder=False),
                DraftSection(section_name="V. Conclusion", content="Concludes.", is_placeholder=False),
            ],
        )
        lit = LiteratureOutput(
            papers=[PaperReference(ref_number=1, title="Ref One", authors=["A. Author"], year=2024, source_api="arxiv")],
            query_used=[],
        )
        with patch("app.agents.formatter_agent.find_pdflatex", return_value=("C:/TeX/pdflatex.exe", "C:/TeX/bibtex.exe")), \
             patch("app.agents.formatter_agent.subprocess.run", side_effect=fake_subprocess_run):
            res_paths = asyncio.run(
                FormatterAgent().run(
                    paper_id=mock_pid,
                    title="Mock pdflatex Build",
                    writer_output=draft,
                    literature=lit,
                )
            )
        assert res_paths["pdf_method"] == "pdflatex"
        assert Path(res_paths["pdf_path"]).read_bytes().startswith(b"%PDF-1.4")
    finally:
        if mock_out.exists():
            shutil.rmtree(mock_out, ignore_errors=True)

    # If pdflatex is actually installed on the host machine, also verify a REAL compile!
    real_pdflatex, _ = find_pdflatex()
    if real_pdflatex:
        real_pid = str(uuid.uuid4())
        real_out = Path(__file__).resolve().parents[1] / "outputs" / real_pid
        try:
            real_paths = asyncio.run(
                FormatterAgent().run(
                    paper_id=real_pid,
                    title="Real pdflatex Smoke Test",
                    writer_output=draft,
                    literature=lit,
                )
            )
            assert real_paths["pdf_method"] == "pdflatex"
            assert Path(real_paths["pdf_path"]).read_bytes().startswith(b"%PDF")
        finally:
            if real_out.exists():
                shutil.rmtree(real_out, ignore_errors=True)


def test_pdflatex_failure_falls_back_to_reportlab_with_reason():
    """When pdflatex fails with a LaTeX error, FormatterAgent falls back to ReportLab and exposes pdf_fallback_reason."""
    fail_pid = str(uuid.uuid4())
    fail_out = Path(__file__).resolve().parents[1] / "outputs" / fail_pid
    draft = WriterOutput(
        abstract=" ".join(["word"] * 100) + ". Uses [1].",
        index_terms=["Testing"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Uses [1].", is_placeholder=False),
            DraftSection(section_name="V. Conclusion", content="Concludes.", is_placeholder=False),
        ],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Ref One", authors=["A. Author"], year=2024, source_api="arxiv")],
        query_used=[],
    )

    def failing_subprocess_run(cmd, cwd=None, **kwargs):
        return type(
            "Proc",
            (),
            {"returncode": 1, "stdout": "! LaTeX Error: File 'missing_pkg.sty' not found.\n", "stderr": ""},
        )()

    try:
        with patch("app.agents.formatter_agent.find_pdflatex", return_value=("C:/TeX/pdflatex.exe", "C:/TeX/bibtex.exe")), \
             patch("app.agents.formatter_agent.subprocess.run", side_effect=failing_subprocess_run):
            res = asyncio.run(
                FormatterAgent().run(
                    paper_id=fail_pid,
                    title="Fallback Notice Test",
                    writer_output=draft,
                    literature=lit,
                )
            )
        assert res["pdf_method"] == "reportlab"
        assert res["pdf_fallback_reason"] and "missing_pkg.sty" in res["pdf_fallback_reason"]
        assert Path(res["pdf_path"]).exists()
        assert Path(res["pdf_path"]).read_bytes().startswith(b"%PDF")

        jsx_text = (
            Path(__file__).resolve().parents[1]
            / "frontend-react"
            / "src"
            / "components"
            / "ExportActions.jsx"
        ).read_text(encoding="utf-8")
        assert "pdf_fallback_reason" in jsx_text
        assert "ReportLab fallback PDF" in jsx_text
    finally:
        if fail_out.exists():
            shutil.rmtree(fail_out, ignore_errors=True)
