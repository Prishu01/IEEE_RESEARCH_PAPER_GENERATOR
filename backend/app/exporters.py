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
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from app.agents.writer_agent import _CITATION_EXPR_RE, _expand_citation_match
from app.schemas.paper import DraftSection, PaperReference

logger = logging.getLogger(__name__)

_UNICODE_EXPORT_TRANS = str.maketrans({
    "\u2010": "-",     # hyphen
    "\u2011": "-",     # non-breaking hyphen (e.g. Real-time)
    "\u2012": "-",     # figure dash
    "\u2013": "-",     # en-dash
    "\u2212": "-",     # minus sign
    "\u2014": " -- ",  # em-dash
    "\u00a0": " ",     # non-breaking space
    "\u2009": " ",     # thin space
    "\u200a": " ",     # hair space
    "\u202f": " ",     # narrow non-breaking space
    "\u200b": "",      # zero-width space
    "\u200c": "",      # zero-width non-joiner
    "\u200d": "",      # zero-width joiner
    "\ufeff": "",      # BOM
    "\ufffd": "",      # replacement character
    "\u25a0": "",      # black square
    "\u25a1": "",      # white square
    "\u2018": "'",     # left single quote
    "\u2019": "'",     # right single quote
    "\u201c": '"',     # left double quote
    "\u201d": '"',     # right double quote
    "\u2026": "...",   # ellipsis
    "\u2022": "*",     # bullet
    "\u2192": "->",    # right arrow
    "\u2190": "<-",    # left arrow
    "\u2264": "<=",    # less-than or equal
    "\u2265": ">=",    # greater-than or equal
    "\u2248": "~=",    # approximately equal
})


def sanitize_export_text(text: str) -> str:
    """
    Normalize Unicode punctuation/whitespace/box glyphs unsupported by Type1 PDF
    and LaTeX fonts while preserving cp1252/Latin-1 accents (such as 'Ramírez-Pereda').
    """
    cleaned = (text or "").translate(_UNICODE_EXPORT_TRANS)
    out: List[str] = []
    for ch in cleaned:
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            decomposed = unicodedata.normalize("NFKD", ch)
            ascii_fallback = decomposed.encode("ascii", "ignore").decode("ascii")
            out.append(ascii_fallback if ascii_fallback else " ")
    return "".join(out)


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
    """Sanitize Unicode glyphs and escape special LaTeX characters using single-pass lookup."""
    clean = sanitize_export_text(text)
    return "".join(_LATEX_CHAR_MAP.get(ch, ch) for ch in clean)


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


def _resolve_figures_list(
    figure: Optional[Dict[str, Any]],
    figures: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    raw_list = list(figures) if figures else ([figure] if figure and isinstance(figure, dict) else [])
    resolved: List[Dict[str, Any]] = []
    for idx, fg in enumerate(raw_list, start=1):
        if not isinstance(fg, dict):
            continue
        raw_img = fg.get("image_path")
        img_p = Path(raw_img) if raw_img and Path(raw_img).exists() else None
        if img_p is None:
            continue
        fig_num = int(fg.get("figure_number") or idx)
        resolved.append({
            "num": fig_num,
            "caption": fg.get("caption") or f"Figure {fig_num}",
            "image_path": img_p,
            "section_name": fg.get("section_name") or ("III. Methodology" if fig_num == 1 else ""),
        })
    return resolved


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
    figures: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Builds an IEEE-styled Word document (.docx), inserting each figure after
    the first paragraph citing Fig. N (or at the end of its assigned section)
    with caption 'Fig. N. <caption>' in 8 pt font.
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

    fig_entries = _resolve_figures_list(figure, figures)
    inserted_nums: set[int] = set()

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

            for fg in fig_entries:
                n = fg["num"]
                if n not in inserted_nums and re.search(rf"(?:Fig\.|Figure)\s*{n}\b", para_text, re.IGNORECASE):
                    _insert_docx_figure(doc, fg["image_path"], fg["caption"], figure_number=n)
                    inserted_nums.add(n)

        sec_clean = strip_roman_prefix(sec.section_name).lower()
        for fg in fig_entries:
            n = fg["num"]
            target_clean = strip_roman_prefix(fg["section_name"]).lower() if fg["section_name"] else ""
            if n not in inserted_nums and (
                (target_clean and target_clean == sec_clean)
                or (not target_clean and "methodology" in sec_clean)
            ):
                _insert_docx_figure(doc, fg["image_path"], fg["caption"], figure_number=n)
                inserted_nums.add(n)

    for fg in fig_entries:
        if fg["num"] not in inserted_nums:
            _insert_docx_figure(doc, fg["image_path"], fg["caption"], figure_number=fg["num"])
            inserted_nums.add(fg["num"])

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


def _insert_docx_figure(doc: docx.Document, img_path: Path, caption: str, figure_number: int = 1) -> None:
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
        cap_run = cap_p.add_run(f"Fig. {figure_number}. {caption}")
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
    figures: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Builds an IEEEtran LaTeX document (.tex) with all figures inside figures/
    and returns the .zip containing .tex, references.bib, and figures/.
    """
    tex_path = Path(path).resolve()
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [
        r"\documentclass[conference]{IEEEtran}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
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

    # Figure setup: copy every valid figure cleanly into figures/
    tex_figures_dir = tex_path.parent / "figures"
    if tex_figures_dir.exists():
        for old_f in tex_figures_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
    tex_figures_dir.mkdir(parents=True, exist_ok=True)

    fig_entries = _resolve_figures_list(figure, figures)
    copied_figs: List[Dict[str, Any]] = []
    for fg in fig_entries:
        n = fg["num"]
        ext = fg["image_path"].suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            ext = ".png"
        target_name = f"fig{n}{ext}"
        shutil.copyfile(str(fg["image_path"]), str(tex_figures_dir / target_name))
        copied_figs.append({**fg, "rel_path": f"figures/{target_name}"})

    inserted_nums: set[int] = set()

    def _emit_latex_fig(fg: Dict[str, Any]) -> None:
        n = fg["num"]
        lines.append(r"\begin{figure}[htbp]")
        lines.append(r"\centerline{\includegraphics[width=\columnwidth]{" + fg["rel_path"] + "}}")
        lines.append(r"\caption{" + latex_escape(fg["caption"]) + r"}")
        lines.append(r"\label{fig" + str(n) + r"}")
        lines.append(r"\end{figure}")
        lines.append("")

    for sec in sections:
        if sec.section_name.lower() in ("title", "abstract", "index terms", "references"):
            continue

        sec_title = strip_roman_prefix(sec.section_name)
        lines.append(r"\section{" + latex_escape(sec_title) + "}")

        paragraphs = [p.strip() for p in sec.content.split("\n\n") if p.strip()]
        for para in paragraphs:
            lines.append(_latex_escape_with_citations(para, valid_ref_nums))
            lines.append("")

            for fg in copied_figs:
                n = fg["num"]
                if n not in inserted_nums and re.search(rf"(?:Fig\.|Figure)\s*{n}\b", para, re.IGNORECASE):
                    _emit_latex_fig(fg)
                    inserted_nums.add(n)

        sec_clean = sec_title.lower()
        for fg in copied_figs:
            n = fg["num"]
            target_clean = strip_roman_prefix(fg["section_name"]).lower() if fg["section_name"] else ""
            if n not in inserted_nums and (
                (target_clean and target_clean == sec_clean)
                or (not target_clean and "methodology" in sec_clean)
            ):
                _emit_latex_fig(fg)
                inserted_nums.add(n)

    for fg in copied_figs:
        if fg["num"] not in inserted_nums:
            _emit_latex_fig(fg)
            inserted_nums.add(fg["num"])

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


def export_markdown(
    path: Path | str,
    title: str,
    author_names: Optional[str],
    affiliation: Optional[str],
    abstract: str,
    index_terms: List[str],
    sections: List[DraftSection],
    references: List[PaperReference],
    figure: Optional[Dict[str, Any]] = None,
    figures: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Builds a clean Markdown export (.md) preserving section order, canonical
    Roman headings, multi-figure placements, and ordered IEEE references.
    """
    md_path = Path(path).resolve()
    md_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [f"# {sanitize_export_text(title)}", ""]
    if author_names or affiliation:
        auth = sanitize_export_text(author_names or "")
        aff = sanitize_export_text(affiliation or "")
        meta = " | ".join(part for part in (auth, aff) if part)
        if meta:
            lines.extend([f"*{meta}*", ""])

    lines.extend([f"**Abstract**— {sanitize_export_text(abstract)}", ""])
    if index_terms:
        clean_terms = ", ".join(sanitize_export_text(t) for t in index_terms)
        lines.extend([f"**Index Terms**— {clean_terms}", ""])

    fig_entries = _resolve_figures_list(figure, figures)
    inserted_nums: set[int] = set()

    def _emit_md_fig(fg: Dict[str, Any]) -> None:
        n = fg["num"]
        ext = fg["image_path"].suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            ext = ".png"
        cap = sanitize_export_text(fg["caption"])
        lines.append(f"![Fig. {n}. {cap}](figures/fig{n}{ext})")
        lines.append(f"*Fig. {n}. {cap}*")
        lines.append("")

    sec_idx = 0
    for sec in sections:
        if sec.section_name.lower() in ("title", "abstract", "index terms", "references"):
            continue
        heading = format_ieee_section_heading(sec.section_name, sec_idx)
        sec_idx += 1
        lines.extend([f"## {sanitize_export_text(heading)}", ""])

        paragraphs = [p.strip() for p in sec.content.split("\n\n") if p.strip()]
        for para in paragraphs:
            lines.append(sanitize_export_text(para))
            lines.append("")
            for fg in fig_entries:
                n = fg["num"]
                if n not in inserted_nums and re.search(rf"(?:Fig\.|Figure)\s*{n}\b", para, re.IGNORECASE):
                    _emit_md_fig(fg)
                    inserted_nums.add(n)

        sec_clean = strip_roman_prefix(sec.section_name).lower()
        for fg in fig_entries:
            n = fg["num"]
            target_clean = strip_roman_prefix(fg["section_name"]).lower() if fg["section_name"] else ""
            if n not in inserted_nums and (
                (target_clean and target_clean == sec_clean)
                or (not target_clean and "methodology" in sec_clean)
            ):
                _emit_md_fig(fg)
                inserted_nums.add(n)

    for fg in fig_entries:
        if fg["num"] not in inserted_nums:
            _emit_md_fig(fg)
            inserted_nums.add(fg["num"])

    if references:
        lines.extend(["## References", ""])
        for ref in references:
            lines.append(f"- {sanitize_export_text(format_ieee_reference(ref))}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved Markdown to %s", md_path)
    return str(md_path)
