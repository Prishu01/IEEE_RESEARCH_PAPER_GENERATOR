"""
Exporters Module
────────────────
Handles formatting and exporting of research papers to:
  1. Word (.docx) with IEEE two-column styling, inserting figures after the
     first paragraph citing them with 'Fig. 1. <caption>' in 8 pt.
  2. LaTeX (.tex) with IEEEtran class and figure environments.
     Returns the .tex as a .zip together with the figures folder.
  3. PDF (.pdf) via reportlab.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from app.agents.writer_agent import _CITATION_EXPR_RE, _expand_citation_match
from app.schemas.paper import DraftSection, PaperReference

logger = logging.getLogger(__name__)

# LaTeX escape character mapping
_LATEX_CHAR_MAP = {
    "\\": r"\textbackslash{}",
    "&":  r"\&",
    "%":  r"\%",
    "$":  r"\$",
    "#":  r"\#",
    "_":  r"\_",
    "{":  r"\{",
    "}":  r"\}",
    "~":  r"\textasciitilde{}",
    "^":  r"\textasciicircum{}",
}


def latex_escape(text: str) -> str:
    """Escape special LaTeX characters using single-pass lookup."""
    return "".join(_LATEX_CHAR_MAP.get(ch, ch) for ch in text)


def format_ieee_reference(ref: PaperReference) -> str:
    """Format reference to standard IEEE citation string."""
    authors = ", ".join(ref.authors) if ref.authors else "Unknown Author"
    year = f", {ref.year}" if ref.year else ""
    venue = f" {ref.venue}," if ref.venue else ""
    doi = f" doi: {ref.doi}." if ref.doi else (f" {ref.url}." if ref.url else "")
    return f"[{ref.ref_number}] {authors}, \"{ref.title}\",{venue}{year}.{doi}"


_ROMAN_NUMERALS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def strip_roman_prefix(section_name: str) -> str:
    """Strip any single or duplicated leading Roman numeral prefix (e.g. 'I. I. Intro' -> 'Intro')."""
    return re.sub(r"^(?:[IVXLCDM]+\.\s*)+", "", section_name.strip(), flags=re.IGNORECASE).strip()


def format_ieee_section_heading(section_name: str, index: int) -> str:
    """Return canonical IEEE heading with exactly one leading Roman numeral."""
    clean = strip_roman_prefix(section_name)
    roman = _ROMAN_NUMERALS[index] if index < len(_ROMAN_NUMERALS) else str(index + 1)
    return f"{roman}. {clean.upper()}"


def export_docx(
    path: Path | str,
    title: str,
    author_names: Optional[str],
    affiliation: Optional[str],
    abstract: str,
    index_terms: List[str],
    sections: List[DraftSection],
    references: List[PaperReference],
    figure: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Builds an IEEE-styled Word document (.docx).
    Requirement:
      Inserts the image after the first paragraph that cites it, with
      the caption 'Fig. 1. <caption>' below in 8 pt font.
    """
    doc_path = Path(path).resolve()
    doc_path.parent.mkdir(parents=True, exist_ok=True)

    doc = docx.Document()

    # Page setup: Letter size, 0.75" margins
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    # ── Title ────────────────────────────────────────────────────────────────
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(6)
    title_run = title_p.add_run(title)
    title_run.font.name = "Times New Roman"
    title_run.font.size = Pt(20)
    title_run.font.bold = True

    # ── Author & Affiliation ─────────────────────────────────────────────────
    if author_names:
        auth_p = doc.add_paragraph()
        auth_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        auth_p.paragraph_format.space_after = Pt(2)
        auth_run = auth_p.add_run(author_names)
        auth_run.font.name = "Times New Roman"
        auth_run.font.size = Pt(11)

    if affiliation:
        aff_p = doc.add_paragraph()
        aff_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        aff_p.paragraph_format.space_after = Pt(12)
        aff_run = aff_p.add_run(affiliation)
        aff_run.font.name = "Times New Roman"
        aff_run.font.size = Pt(10)
        aff_run.font.italic = True

    # ── Abstract ─────────────────────────────────────────────────────────────
    abs_p = doc.add_paragraph()
    abs_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    abs_p.paragraph_format.space_after = Pt(4)
    abs_bold = abs_p.add_run("Abstract—")
    abs_bold.font.name = "Times New Roman"
    abs_bold.font.size = Pt(9)
    abs_bold.font.bold = True
    abs_run = abs_p.add_run(abstract)
    abs_run.font.name = "Times New Roman"
    abs_run.font.size = Pt(9)
    abs_run.font.italic = True

    # ── Index Terms ──────────────────────────────────────────────────────────
    if index_terms:
        it_p = doc.add_paragraph()
        it_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        it_p.paragraph_format.space_after = Pt(12)
        it_bold = it_p.add_run("Index Terms—")
        it_bold.font.name = "Times New Roman"
        it_bold.font.size = Pt(9)
        it_bold.font.bold = True
        it_run = it_p.add_run(", ".join(index_terms))
        it_run.font.name = "Times New Roman"
        it_run.font.size = Pt(9)

    # Figure tracking
    fig_inserted = False
    fig_img_path = None
    fig_caption = "System Architecture Overview"
    if figure and isinstance(figure, dict):
        raw_img = figure.get("image_path")
        if raw_img and Path(raw_img).exists():
            fig_img_path = Path(raw_img)
        fig_caption = figure.get("caption", fig_caption)

    # ── Sections ─────────────────────────────────────────────────────────────
    section_idx = 0
    for sec in sections:
        if sec.section_name.lower() in ("title", "abstract", "index terms", "references"):
            continue

        # Heading (e.g. III. METHODOLOGY) with deduplicated Roman numeral
        heading_text = format_ieee_section_heading(sec.section_name, section_idx)
        section_idx += 1
        head_p = doc.add_paragraph()
        head_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        head_p.paragraph_format.space_before = Pt(10)
        head_p.paragraph_format.space_after = Pt(4)
        head_run = head_p.add_run(heading_text)
        head_run.font.name = "Times New Roman"
        head_run.font.size = Pt(10)
        head_run.font.bold = True

        paragraphs = [p.strip() for p in sec.content.split("\n\n") if p.strip()]
        for para_text in paragraphs:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Inches(0.2)
            p.paragraph_format.space_after = Pt(4)
            p_run = p.add_run(para_text)
            p_run.font.name = "Times New Roman"
            p_run.font.size = Pt(10)

            # Check if this paragraph cites Fig. 1
            if fig_img_path and not fig_inserted and re.search(r"(?:Fig\.|Figure)\s*1\b", para_text, re.IGNORECASE):
                _insert_docx_figure(doc, fig_img_path, fig_caption)
                fig_inserted = True

        # Fallback: if in Methodology and figure not yet inserted
        if fig_img_path and not fig_inserted and "methodology" in sec.section_name.lower():
            _insert_docx_figure(doc, fig_img_path, fig_caption)
            fig_inserted = True

    # ── References ───────────────────────────────────────────────────────────
    ref_head_p = doc.add_paragraph()
    ref_head_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ref_head_p.paragraph_format.space_before = Pt(12)
    ref_head_p.paragraph_format.space_after = Pt(6)
    ref_head_run = ref_head_p.add_run("REFERENCES")
    ref_head_run.font.name = "Times New Roman"
    ref_head_run.font.size = Pt(10)
    ref_head_run.font.bold = True

    for ref in references:
        rp = doc.add_paragraph()
        rp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        rp.paragraph_format.left_indent = Inches(0.25)
        rp.paragraph_format.first_line_indent = Inches(-0.25)
        rp.paragraph_format.space_after = Pt(3)
        rp_run = rp.add_run(format_ieee_reference(ref))
        rp_run.font.name = "Times New Roman"
        rp_run.font.size = Pt(8)

    doc.save(str(doc_path))
    logger.info("Saved DOCX to %s", doc_path)
    return str(doc_path)


def _insert_docx_figure(doc: docx.Document, img_path: Path, caption: str) -> None:
    """Inserts a figure image and 8 pt caption into the docx Document."""
    try:
        fig_p = doc.add_paragraph()
        fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fig_p.paragraph_format.space_before = Pt(6)
        fig_p.paragraph_format.space_after = Pt(2)
        fig_run = fig_p.add_run()
        fig_run.add_picture(str(img_path), width=Inches(3.4))

        # Caption: 8 pt font below image
        cap_p = doc.add_paragraph()
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.paragraph_format.space_before = Pt(2)
        cap_p.paragraph_format.space_after = Pt(8)
        cap_run = cap_p.add_run(f"Fig. 1. {caption}")
        cap_run.font.name = "Times New Roman"
        cap_run.font.size = Pt(8)
    except Exception as exc:
        logger.warning("Could not insert figure into DOCX: %s", exc)


def export_latex(
    path: Path | str,
    title: str,
    author_names: Optional[str],
    affiliation: Optional[str],
    abstract: str,
    index_terms: List[str],
    sections: List[DraftSection],
    references: List[PaperReference],
    figure: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Builds an IEEEtran LaTeX document (.tex) with figures.
    Requirement:
      Inserts a figure environment with \\includegraphics.
      Returns the .tex as a .zip together with the figures folder.
    """
    tex_path = Path(path).resolve()
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [
        r"\documentclass[conference]{IEEEtran}",
        r"\IEEEoverridecommandlockouts",
        r"\usepackage{cite}",
        r"\usepackage{amsmath,amssymb,amsfonts}",
        r"\usepackage{algorithmic}",
        r"\usepackage{graphicx}",
        r"\usepackage{textcomp}",
        r"\usepackage{xcolor}",
        r"\usepackage{hyperref}",
        r"\begin{document}",
        "",
        r"\title{" + latex_escape(title) + r"}",
    ]

    if author_names or affiliation:
        auth_str = latex_escape(author_names or "Anonymous")
        aff_str = latex_escape(affiliation or "")
        lines.append(
            r"\author{\IEEEauthorblockN{" + auth_str + r"}"
            + (r"\IEEEauthorblockA{" + aff_str + r"}" if aff_str else "")
            + r"}"
        )

    lines += [r"\maketitle", ""]

    valid_ref_nums = {ref.ref_number for ref in references}

    lines += [
        r"\begin{abstract}",
        _latex_escape_with_citations(abstract, valid_ref_nums),
        r"\end{abstract}",
        "",
    ]

    if index_terms:
        lines += [
            r"\begin{IEEEkeywords}",
            latex_escape(", ".join(index_terms)),
            r"\end{IEEEkeywords}",
            "",
        ]

    # Figure setup
    fig_inserted = False
    fig_caption = "System Architecture and Workflow Overview"
    fig_image_file = None

    if figure and isinstance(figure, dict):
        raw_img = figure.get("image_path")
        if raw_img and Path(raw_img).exists():
            fig_image_file = Path(raw_img)
        fig_caption = figure.get("caption", fig_caption)

    # Ensure figures directory next to tex file
    tex_figures_dir = tex_path.parent / "figures"
    tex_figures_dir.mkdir(parents=True, exist_ok=True)
    if fig_image_file and fig_image_file.exists():
        target_fig_path = tex_figures_dir / "fig1.png"
        shutil.copyfile(str(fig_image_file), str(target_fig_path))

    for sec in sections:
        if sec.section_name.lower() in ("title", "abstract", "index terms", "references"):
            continue

        sec_title = strip_roman_prefix(sec.section_name)
        lines.append(r"\section{" + latex_escape(sec_title) + "}")

        paragraphs = [p.strip() for p in sec.content.split("\n\n") if p.strip()]
        for para in paragraphs:
            lines.append(_latex_escape_with_citations(para, valid_ref_nums))
            lines.append("")

            # Insert figure environment after the first paragraph that cites Fig. 1
            if fig_image_file and not fig_inserted and re.search(r"(?:Fig\.|Figure)\s*1\b", para, re.IGNORECASE):
                lines.append(r"\begin{figure}[htbp]")
                lines.append(r"\centerline{\includegraphics[width=\columnwidth]{figures/fig1.png}}")
                lines.append(r"\caption{" + latex_escape(fig_caption) + r"}")
                lines.append(r"\label{fig1}")
                lines.append(r"\end{figure}")
                lines.append("")
                fig_inserted = True

        if fig_image_file and not fig_inserted and "methodology" in sec.section_name.lower():
            lines.append(r"\begin{figure}[htbp]")
            lines.append(r"\centerline{\includegraphics[width=\columnwidth]{figures/fig1.png}}")
            lines.append(r"\caption{" + latex_escape(fig_caption) + r"}")
            lines.append(r"\label{fig1}")
            lines.append(r"\end{figure}")
            lines.append("")
            fig_inserted = True

    # References via BibTeX (references.bib)
    lines.append(r"\bibliographystyle{IEEEtran}")
    lines.append(r"\bibliography{references}")
    lines.append("")
    lines.append(r"\end{document}")

    # Write .tex and references.bib files
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    bib_path = tex_path.parent / "references.bib"
    bib_entries = [_format_bibtex_entry(ref) for ref in references]
    bib_path.write_text("\n\n".join(bib_entries) + ("\n" if bib_entries else ""), encoding="utf-8")

    # Create .zip package containing .tex, references.bib, and figures/ folder
    zip_path = tex_path.with_suffix(".zip")
    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(str(tex_path), arcname=tex_path.name)
        zf.write(str(bib_path), arcname="references.bib")
        if tex_figures_dir.exists():
            for fig_file in tex_figures_dir.iterdir():
                if fig_file.is_file():
                    zf.write(str(fig_file), arcname=f"figures/{fig_file.name}")

    logger.info("Saved LaTeX to %s, BibTeX to %s, and ZIP to %s", tex_path, bib_path, zip_path)
    return str(zip_path)


def _latex_escape_with_citations(text: str, valid_ref_nums: set[int]) -> str:
    """Escape LaTeX text while converting valid [n] / [1]-[3] markers into \\cite{refN}."""
    parts: List[str] = []
    cursor = 0
    for m in _CITATION_EXPR_RE.finditer(text):
        parts.append(latex_escape(text[cursor:m.start()]))
        nums = _expand_citation_match(m, valid_ref_nums)
        if nums:
            parts.append(r"\cite{" + ",".join(f"ref{n}" for n in nums) + "}")
        else:
            parts.append(latex_escape(m.group(0)))
        cursor = m.end()
    parts.append(latex_escape(text[cursor:]))
    return "".join(parts)


def _format_bibtex_entry(ref: PaperReference) -> str:
    """Format a PaperReference as a BibTeX @article entry keyed by refN."""
    cite_key = f"ref{ref.ref_number}"
    authors = " and ".join(ref.authors) if ref.authors else "Unknown Author"
    year = str(ref.year) if ref.year else "n.d."
    venue = ref.venue or ref.source_api or "Preprint"
    lines = [
        f"@article{{{cite_key},",
        f"  author = {{{latex_escape(authors)}}},",
        f"  title = {{{{{latex_escape(ref.title)}}}}},",
        f"  journal = {{{latex_escape(venue)}}},",
        f"  year = {{{latex_escape(year)}}},",
    ]
    if ref.doi:
        lines.append(f"  doi = {{{ref.doi}}},")
    elif ref.url:
        lines.append(f"  url = {{{ref.url}}},")
    lines.append("}")
    return "\n".join(lines)
