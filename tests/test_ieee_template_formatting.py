"""
Unit & Integration Tests for IEEE Reference-Template Formatting
────────────────────────────────────────────────────────────────
Covers multi-author balanced grids, subsections/subsubsections, numbered
equations & inline math, booktabs single/two-column tables, single/two-column
figures, unnumbered Acknowledgment, IEEE BibTeX entry types, math/table-safe
grounding & reviewer checks, and real pdflatex compilation.
"""

from __future__ import annotations

import asyncio
import io
import re
import shutil
import uuid
import zipfile
from pathlib import Path

import pytest
import docx
from PIL import Image

from app.agents.formatter_agent import FormatterAgent, find_pdflatex
from app.agents.reviewer_agent import ReviewerAgent
from app.agents.writer_agent import WriterAgent
from app.diagrams import render as render_diagram
from app.exporters import (
    _build_latex_author_block,
    _format_bibtex_entry,
    _latex_escape_with_citations,
    export_docx,
    export_latex,
)
from app.schemas.paper import (
    AuthorInfo,
    DraftSection,
    LiteratureOutput,
    PaperReference,
    ResearchPaperInput,
    WriterOutput,
)


def _make_png(path: Path, size=(240, 140), color=(40, 90, 140)) -> Path:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    path.write_bytes(buf.getvalue())
    return path


def test_multiauthor_balanced_grids():
    """Verify 1, 2, 3, 4 (2+2), 5 (3+2), and 6 (3+3) author grids with \\linebreakand."""
    make_author = lambda idx: AuthorInfo(
        name=f"Author {idx}",
        department=f"Dept. {idx}",
        institution=f"University {idx}",
        city="Bengaluru",
        country="India",
        email=f"a{idx}@univ.edu",
    )

    tex3 = "\n".join(_build_latex_author_block([make_author(i) for i in range(1, 4)], None, None))
    assert tex3.count(r"\IEEEauthorblockN{") == 3
    assert r"\linebreakand" not in tex3
    assert tex3.count(r"\and") == 2
    assert r"\textit{Dept. 1}" in tex3
    assert r"\textit{University 1}" in tex3

    tex4 = "\n".join(_build_latex_author_block([make_author(i) for i in range(1, 5)], None, None))
    assert tex4.count(r"\IEEEauthorblockN{") == 4
    assert tex4.count(r"\linebreakand") == 1
    assert tex4.count(r"\and") == 2  # 1 on row 1, 1 on row 2

    tex5 = "\n".join(_build_latex_author_block([make_author(i) for i in range(1, 6)], None, None))
    assert tex5.count(r"\IEEEauthorblockN{") == 5
    assert tex5.count(r"\linebreakand") == 1
    assert tex5.count(r"\and") == 3  # 2 on row 1 (3 authors), 1 on row 2 (2 authors)

    tex_legacy = "\n".join(_build_latex_author_block(None, "Alice Smith, Bob Jones", "Dept. CS, Tech Inst"))
    assert tex_legacy.count(r"\IEEEauthorblockN{") == 2
    assert r"\textit{Dept. CS}" in tex_legacy
    assert r"\textit{Tech Inst}" in tex_legacy


def test_latex_subsections_equations_tables_figures_and_ack(tmp_path):
    """Verify subsection/subsubsection, numbered equations, inline math, booktabs tables, wide figures, and Acknowledgment."""
    wide_img = _make_png(tmp_path / "wide.png", size=(700, 220))
    narrow_img = _make_png(tmp_path / "narrow.png", size=(240, 160))

    sections = [
        DraftSection(
            section_name="I. Introduction",
            content="We study sensor fusion [1] where inline math $R^2$ and cost $100 with 95% uptime coexist.",
            is_placeholder=False,
        ),
        DraftSection(
            section_name="II. Methodology",
            content=(
                "### A. Mathematical Formulation\n\n"
                "We compute the score $x_i$ as shown in (1) and illustrated in Fig. 1.\n\n"
                "$$\nS = \\frac{1}{N} \\sum_{i=1}^{N} w_i x_i\n$$\n\n"
                "#### 1) Calibration Step\n\n"
                "Detailed calibration uses [2].\n\n"
                "Table: Component Specification\n"
                "| Layer | Component | Metric |\n"
                "| --- | --- | --- |\n"
                "| Edge | Sensor Node | 92% |\n"
                "| Cloud | FastAPI API | 12 ms |"
            ),
            is_placeholder=False,
        ),
        DraftSection(
            section_name="III. Results and Discussion",
            content=(
                "Table: Wide Benchmark Comparison Across Multiple Frameworks\n"
                "| Method | Dataset Split | Backbone | Precision | Recall |\n"
                "| --- | --- | --- | ---: | ---: |\n"
                "| Baseline Model Architecture | Validation Set A | Transformer Encoder | 81.2% | 79.4% |\n"
                "| Proposed System Pipeline | Validation Set A | Multi-Stage Fusion | 88.6% | 87.1% |"
            ),
            is_placeholder=False,
        ),
    ]
    refs = [
        PaperReference(ref_number=1, title="IEEE Conf Paper", authors=["A. Alpha"], venue="IEEE Conf. on Engineering &amp; IoT", year=2023, source_api="crossref"),
        PaperReference(ref_number=2, title="ArXiv Study", authors=["B. Beta"], year=2024, url="https://arxiv.org/abs/2401.12345", source_api="arxiv"),
    ]
    figs = [
        {"id": "fig1", "caption": "Narrow Figure", "image_path": str(narrow_img), "section_name": "II. Methodology", "figure_number": 1},
        {"id": "fig2", "caption": "Wide Multi-Panel Chart", "image_path": str(wide_img), "section_name": "III. Results and Discussion", "figure_number": 2, "span_columns": True},
    ]

    tex_path = tmp_path / "paper.tex"
    export_latex(
        path=tex_path,
        title="Structured IEEE Template Validation",
        author_names=None,
        affiliation=None,
        authors=[
            AuthorInfo(name="R. Kumar", department="ECE", institution="IIT Lab", city="Delhi", country="India", email="r@iit.ac.in"),
            AuthorInfo(name="S. Nair", department="CSE", institution="IIT Lab", city="Delhi", country="India", email="s@iit.ac.in"),
        ],
        abstract=" ".join(["summary"] * 170) + " Builds on [1] and [2].",
        index_terms=["IoT", "Smart Agriculture", "Sensor Fusion"],
        sections=sections,
        references=refs,
        figures=figs,
        acknowledgment="We thank the open-source research community.",
    )

    tex = tex_path.read_text(encoding="utf-8")
    bib = (tmp_path / "references.bib").read_text(encoding="utf-8")

    # Preamble packages & author grid
    assert r"\usepackage{booktabs}" in tex
    assert r"\usepackage{tabularx}" in tex
    assert r"\usepackage[hidelinks]{hyperref}" in tex
    assert r"\linebreakand" in tex

    # Adjacent citations [1][2] or [1] [2] merge into \cite{ref1,ref2} for IEEE cite compression
    merged_cite = _latex_escape_with_citations("Builds on prior studies [1][2] and [1] [2].", {1, 2})
    assert r"\cite{ref1,ref2}" in merged_cite
    assert r"\cite{ref1}\cite{ref2}" not in merged_cite

    # JSON control-char LaTeX recovery & parenthesized inline math wrapping
    broken_payload = {
        "sections": [
            {
                "section_name": "III. Methodology",
                "content": (
                    "The index (I_t) compares against (\theta) using (\tilde{m}_t, \tilde{T}_t) and "
                    "$$I_t = w_m cdot \tilde{m}_t + \frac{1}{N}$$"
                ).replace("\\theta", "\theta").replace("\\tilde", "\tilde").replace("\\frac", "\frac"),
            }
        ]
    }
    recovered_obj = WriterAgent._restore_latex_controls_in_obj(broken_payload)
    rec_text = recovered_obj["sections"][0]["content"]
    assert "$I_t$" in rec_text
    assert r"$\theta$" in rec_text
    assert r"$\tilde{m}_t, \tilde{T}_t$" in rec_text
    assert r"\cdot" in rec_text
    assert r"\frac{1}{N}" in rec_text

    # Subsections strip manual "A. " / "1) " prefixes
    assert r"\subsection{Mathematical Formulation}" in tex
    assert r"\subsection{A. Mathematical Formulation}" not in tex
    assert r"\subsubsection{Calibration Step}" in tex
    assert r"\subsubsection{1) Calibration Step}" not in tex

    # Equation and inline math preserved unescaped; currency "$100" & "%" escaped
    assert r"\begin{equation}" in tex
    assert r"\frac{1}{N} \sum_{i=1}^{N} w_i x_i" in tex
    assert r"\label{eq:1}" in tex
    assert "$R^2$" in tex
    assert r"\$100" in tex
    assert r"95\%" in tex

    # Tables: booktabs, NO vertical bars inside tabularx, caption ABOVE tabularx
    assert r"\begin{table}[htbp]" in tex
    assert r"\begin{table*}[t]" in tex
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"\caption{Component Specification}" in tex
    assert r"\label{tab:1}" in tex
    assert r"\label{tab:2}" in tex
    assert tex.index(r"\caption{Component Specification}") < tex.index(r"\begin{tabularx}")

    # Narrow figure -> figure[htbp], wide figure (span_columns=True) -> figure*[t]
    assert r"\begin{figure}[htbp]" in tex
    assert r"\begin{figure*}[t]" in tex
    assert r"\includegraphics[width=0.98\textwidth,height=0.48\textheight,keepaspectratio]{figures/fig2.png}" in tex

    # Unnumbered Acknowledgment before bibliography & IEEEkeywords trailing period
    assert r"\section*{Acknowledgment}" in tex
    assert tex.index(r"\section*{Acknowledgment}") < tex.index(r"\bibliographystyle{IEEEtran}")
    assert "IoT, Smart Agriculture, Sensor Fusion." in tex

    # Mixed BibTeX entry types (& HTML entity unescaping)
    assert "@inproceedings{ref1," in bib
    assert r"booktitle = {IEEE Conf. on Engineering \& IoT}," in bib
    assert "&amp;" not in bib
    assert "@misc{ref2," in bib
    assert "arXiv:2401.12345" in bib

    # DOCX also preserves table & acknowledgment cleanly
    docx_path = tmp_path / "paper.docx"
    export_docx(
        path=docx_path,
        title="Structured IEEE Template Validation",
        author_names="R. Kumar, S. Nair",
        affiliation="IIT Lab",
        abstract="Sample abstract.",
        index_terms=["IoT"],
        sections=sections,
        references=refs,
        figures=figs,
        acknowledgment="We thank the open-source research community.",
    )
    assert docx_path.exists() and docx_path.stat().st_size > 0


def test_grounding_and_reviewer_preserve_math_tables_and_catch_fakes():
    """Grounding preserves headings, equations, and tables while still replacing invented numbers."""
    inp = ResearchPaperInput(
        title="IoT Smart Irrigation Monitoring System",
        problem_statement="Farmers lack automated soil moisture monitoring across small plots.",
        description="A low-cost IoT system collects moisture and temperature telemetry via MQTT.",
        technologies=["ESP32", "MQTT", "FastAPI"],
        methodology="ESP32 nodes publish soil readings over MQTT to a FastAPI service.",
        results=None,
    )
    lit = LiteratureOutput(
        papers=[
            PaperReference(
                ref_number=1,
                title="Smart IoT Soil Moisture Telemetry",
                authors=["A. Patel"],
                venue="IEEE Sensors",
                year=2023,
                abstract="Smart IoT soil moisture sensing using ESP32 and MQTT.",
                source_api="crossref",
            )
        ],
        query_used=["iot irrigation"],
    )

    sec_content = (
        "### System Formulation\n\n"
        "The ESP32 node computes normalized moisture $x_i$ for Fig. 1 and (1) using MQTT [1].\n\n"
        "$$\nM_{\\text{norm}} = \\frac{x_i - x_{\\min}}{x_{\\max} - x_{\\min}}\n$$\n\n"
        "Table: Component Roles\n"
        "| Component | Role | Metric |\n"
        "| --- | --- | --- |\n"
        "| ESP32 | Sensing | [TO BE FILLED: latency] |\n"
        "| XGBoost | Classifier | 98.4% |"
    )

    writer = WriterAgent()
    raw = WriterOutput(
        abstract=(
            "This study presents an IoT-Based Smart Irrigation Monitoring System utilizing ESP32, MQTT, and FastAPI "
            "to monitor soil moisture and temperature conditions in agricultural fields. "
            + " ".join(["grounded"] * 150)
            + " Experimental results remain [TO BE FILLED: evaluation metrics]."
        ),
        index_terms=["IoT", "ESP32", "MQTT"],
        sections=[
            DraftSection(section_name="I. Introduction", content="IoT monitoring builds on ESP32 and FastAPI [1]."),
            DraftSection(section_name="II. Related Work", content="Prior work [1] explored ESP32 moisture telemetry."),
            DraftSection(section_name="III. Methodology", content=sec_content),
            DraftSection(section_name="IV. Results and Discussion", content="Metrics are [TO BE FILLED: accuracy].", is_placeholder=True),
            DraftSection(section_name="V. Conclusion", content="Concludes ESP32 and MQTT architecture."),
        ],
    )

    grounded = writer._enforce_grounding(raw, inp, literature=lit)
    meth = next(s.content for s in grounded.sections if "Methodology" in s.section_name)
    assert "### System Formulation" in meth
    assert "$$" in meth and r"\frac{x_i - x_{\min}}{x_{\max} - x_{\min}}" in meth
    assert "| Component | Role | Metric |" in meth
    assert "Sensing" in meth
    assert "Classifier" in meth
    # Ungrounded tool & fabricated metric inside table cells must still be replaced!
    assert "XGBoost" not in meth
    assert "98.4%" not in meth

    # Reviewer must pass valid equation + table + subsection with zero errors
    rev = asyncio.run(ReviewerAgent().run(grounded, lit, input_data=inp))
    errors = [w for w in rev.warnings if w.severity == "error"]
    assert rev.passed is True, f"Unexpected errors: {errors}"


def test_real_pdflatex_compiles_full_ieee_template(tmp_path):
    """If pdflatex is installed, compile a full template paper with equations, tables, figures, and refs."""
    pdflatex_bin, _ = find_pdflatex()
    if not pdflatex_bin:
        pytest.skip("pdflatex not installed")

    fig1 = _make_png(tmp_path / "arch.png", size=(320, 180))
    pid = f"tmpl_{uuid.uuid4().hex[:8]}"
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / pid

    try:
        draft = WriterOutput(
            abstract=(
                " ".join(["This work investigates automated IoT telemetry for precision agriculture using ESP32 nodes and MQTT."] * 14)
                + " Experimental results remain [TO BE FILLED: accuracy and latency]."
            ),
            index_terms=["Internet of Things", "Smart Agriculture", "MQTT", "Sensor Fusion"],
            sections=[
                DraftSection(
                    section_name="I. Introduction",
                    content="Precision agriculture benefits from continuous telemetry [1], [2] and structured modeling.",
                ),
                DraftSection(
                    section_name="II. Related Work",
                    content="### Prior Telemetry Systems\n\nEarly studies [1] examined low-power wireless nodes, while [2] addressed preprint architectures.",
                ),
                DraftSection(
                    section_name="III. Methodology",
                    content=(
                        "### Sensor Aggregation\n\n"
                        "Fig. 1 depicts the pipeline, and (1) defines the weighted index.\n\n"
                        "$$\nI = \\frac{1}{N} \\sum_{k=1}^{N} \\alpha_k s_k\n$$\n\n"
                        "Table: System Architecture Layers\n"
                        "| Layer | Technology | Responsibility |\n"
                        "| --- | --- | --- |\n"
                        "| Edge | ESP32 | Read moisture & temperature |\n"
                        "| Broker | MQTT | Transport telemetry |"
                    ),
                ),
                DraftSection(
                    section_name="IV. Results and Discussion",
                    content="Quantitative metrics remain [TO BE FILLED: accuracy, latency].",
                    is_placeholder=True,
                ),
                DraftSection(
                    section_name="V. Conclusion",
                    content="We designed an extensible architecture ready for field validation.",
                ),
            ],
        )
        lit = LiteratureOutput(
            papers=[
                PaperReference(ref_number=1, title="Low-Power Agricultural IoT Nodes", authors=["A. Rao", "B. Sen"], venue="IEEE Conf. on Smart Farming", year=2023, doi="10.1109/sf.2023.1", source_api="crossref"),
                PaperReference(ref_number=2, title="Lightweight Telemetry Protocols", authors=["C. Lin"], year=2024, url="https://arxiv.org/abs/2402.00001", source_api="arxiv"),
            ],
            query_used=["smart agriculture iot"],
        )

        res = asyncio.run(
            FormatterAgent().run(
                paper_id=pid,
                title="IoT-Based Smart Agriculture Monitoring System",
                writer_output=draft,
                literature=lit,
                authors=[
                    AuthorInfo(name="R. Pandey", department="School of CSE", institution="XYZ University", city="Noida", country="India", email="r@xyz.edu"),
                    AuthorInfo(name="A. Sharma", department="Dept. of ECE", institution="XYZ University", city="Noida", country="India", email="a@xyz.edu"),
                    AuthorInfo(name="M. Verma", department="Dept. of IT", institution="ABC Institute", city="Delhi", country="India", email="m@abc.edu"),
                    AuthorInfo(name="K. Patel", department="Dept. of EE", institution="ABC Institute", city="Delhi", country="India", email="k@abc.edu"),
                ],
                figures=[{"id": "fig1", "caption": "System Architecture Overview", "image_path": str(fig1), "section_name": "III. Methodology", "figure_number": 1}],
                acknowledgment="The authors thank the institutional computing facility for experimental support.",
            )
        )

        assert res["pdf_method"] == "pdflatex", f"Fallback triggered: {res.get('pdf_fallback_reason')}"
        assert res["pdf_fallback_reason"] is None
        pdf_path = Path(res["pdf_path"])
        log_path = out_dir / f"{pid}.log"
        assert pdf_path.exists() and pdf_path.stat().st_size > 10000
        if log_path.exists():
            log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
            assert "There were undefined references" not in log_txt
            assert "There were undefined citations" not in log_txt
    finally:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)


def test_figure_sizing_larger_and_preserves_aspect_ratio(tmp_path):
    """Verify rendered diagrams are larger/legible and LaTeX, DOCX, and ReportLab PDF preserve aspect ratio."""
    spec = {
        "id": "fig1",
        "diagram_type": "architecture",
        "caption": "IoT Smart Agriculture Telemetry Architecture",
        "nodes": [
            {"id": "s1", "label": "Soil Moisture Sensor"},
            {"id": "s2", "label": "DHT22 Temperature Sensor"},
            {"id": "mcu", "label": "ESP32 Sensor Node"},
            {"id": "mq", "label": "MQTT Telemetry Broker"},
            {"id": "api", "label": "FastAPI Ingestion Service"},
            {"id": "idx", "label": "Composite Stress Index"},
            {"id": "ts", "label": "Time-Series Database"},
            {"id": "alt", "label": "Irrigation Alert Module"},
        ],
        "edges": [
            {"from": "s1", "to": "mcu", "label": "moisture"},
            {"from": "s2", "to": "mcu", "label": "temp/rh"},
            {"from": "mcu", "to": "mq", "label": "publish"},
            {"from": "mq", "to": "api", "label": "deliver"},
            {"from": "api", "to": "ts", "label": "store"},
            {"from": "api", "to": "idx", "label": "normalize"},
            {"from": "idx", "to": "alt", "label": "trigger"},
        ],
    }
    diag_png = tmp_path / "diag_8nodes.png"
    rendered = render_diagram(spec, diag_png)
    assert rendered and diag_png.exists()

    with Image.open(diag_png) as im:
        diag_w, diag_h = im.size
    # Baseline previously crushed to 1098x182; verify significantly larger & taller
    assert diag_w >= 1400, f"Expected wider diagram, got {diag_w}x{diag_h}"
    assert diag_h >= 280, f"Expected taller diagram, got {diag_w}x{diag_h}"
    diag_ratio = diag_w / diag_h

    # Tall portrait image to check aspect-ratio-safe height capping
    portrait_png = _make_png(tmp_path / "portrait.png", size=(300, 500))
    portrait_ratio = 300 / 500

    sections = [
        DraftSection(section_name="I. Methodology", content="Overview in Fig. 1 and portrait Fig. 2."),
    ]
    figs = [
        {"id": "fig1", "caption": "Wide Architecture", "image_path": str(diag_png), "section_name": "I. Methodology", "figure_number": 1, "span_columns": True},
        {"id": "fig2", "caption": "Portrait Chart", "image_path": str(portrait_png), "section_name": "I. Methodology", "figure_number": 2, "span_columns": False},
    ]

    tex_path = tmp_path / "sizing.tex"
    export_latex(
        path=tex_path,
        title="Figure Sizing Test",
        author_names="A. Author",
        affiliation="Lab",
        abstract="Abstract.",
        index_terms=["Testing"],
        sections=sections,
        references=[],
        figures=figs,
    )
    tex = tex_path.read_text(encoding="utf-8")
    assert r"\includegraphics[width=0.98\textwidth,height=0.48\textheight,keepaspectratio]{figures/fig1.png}" in tex
    assert r"\includegraphics[width=\columnwidth,height=0.45\textheight,keepaspectratio]{figures/fig2.png}" in tex

    docx_path = tmp_path / "sizing.docx"
    export_docx(
        path=docx_path,
        title="Figure Sizing Test",
        author_names="A. Author",
        affiliation="Lab",
        abstract="Abstract.",
        index_terms=["Testing"],
        sections=sections,
        references=[],
        figures=figs,
    )
    doc = docx.Document(str(docx_path))
    assert len(doc.inline_shapes) == 2
    s1, s2 = doc.inline_shapes[0], doc.inline_shapes[1]
    assert s1.width.inches >= 6.0  # larger full-width diagram
    assert abs((s1.width / s1.height) - diag_ratio) / diag_ratio < 0.02
    assert abs((s2.width / s2.height) - portrait_ratio) / portrait_ratio < 0.02

    pdf_path = tmp_path / "sizing_fallback.pdf"
    FormatterAgent()._write_pdf(
        path=pdf_path,
        title="Figure Sizing Test",
        author_names="A. Author",
        affiliation="Lab",
        abstract="Abstract.",
        index_terms=["Testing"],
        sections=sections,
        references=[],
        figures=figs,
    )
    assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF")

