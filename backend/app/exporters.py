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

import html
import logging
import os
import re
import shutil
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage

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
    raw = text or ""
    if "&" in raw and ";" in raw:
        raw = html.unescape(raw)
    cleaned = raw.translate(_UNICODE_EXPORT_TRANS)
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
            "span_columns": bool(fg.get("span_columns", False)),
        })
    return resolved


# ── Structured Content Parser (Subsections, Equations, Tables, Prose) ─────────

_TABLE_CAPTION_RE = re.compile(
    r"^(?:\*\*)?Table(?:\s+[IVXLCDM\d]+)?\s*[:.\-–]\s*(.+?)(?:\*\*)?$",
    re.IGNORECASE,
)


def _is_md_table_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|[\s:\-|]+\|\s*$", line))


def _is_md_table_row(line: str) -> bool:
    st = line.strip()
    return st.startswith("|") and st.endswith("|") and st.count("|") >= 2


def _parse_md_alignments(sep_line: str, ncols: int) -> List[str]:
    cells = [c.strip() for c in sep_line.strip()[1:-1].split("|")]
    out: List[str] = []
    for idx in range(ncols):
        spec = cells[idx] if idx < len(cells) else "---"
        left = spec.startswith(":")
        right = spec.endswith(":")
        if left and right:
            out.append("c")
        elif right:
            out.append("r")
        else:
            out.append("l")
    return out


def _strip_sub_prefix(title: str, level: int) -> str:
    t = re.sub(r"^\*\*|\*\*$", "", title.strip()).strip()
    if level == 3:
        t = re.sub(r"^[A-Z]\.\s+", "", t)
    else:
        t = re.sub(r"^\d+\)\s+", "", t)
    return t


def _clean_equation_body(raw_eq: str) -> str:
    s = raw_eq.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\begin{equation"):
        s = re.sub(r"^\\begin\{equation\*?\}", "", s)
        s = re.sub(r"\\end\{equation\*?\}$", "", s).strip()
    # Strip redundant manual tags or trailing "(1)" inside equation block
    s = re.sub(r"\\tag\{[^}]*\}", "", s).strip()
    s = re.sub(r"\s+\(\d+\)\s*$", "", s).strip()
    return sanitize_export_text(s)


def parse_structured_section_blocks(content: str) -> List[Dict[str, Any]]:
    """
    Parse section markdown into structured blocks:
      - {'type': 'subsection', 'level': 3|4, 'title': str}
      - {'type': 'equation', 'math': str}
      - {'type': 'table', 'caption': str, 'headers': List[str], 'alignments': List[str], 'rows': List[List[str]]}
      - {'type': 'prose', 'text': str}
    """
    text = (content or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    lines = text.split("\n")
    blocks: List[Dict[str, Any]] = []
    i = 0
    n = len(lines)

    while i < n:
        raw_ln = lines[i]
        st = raw_ln.strip()
        if not st:
            i += 1
            continue

        # Display equation
        if st.startswith("$$"):
            if len(st) > 2 and st.endswith("$$") and st.count("$$") >= 2:
                math_body = _clean_equation_body(st)
                i += 1
            else:
                buf = [raw_ln]
                i += 1
                while i < n:
                    buf.append(lines[i])
                    if "$$" in lines[i]:
                        i += 1
                        break
                    i += 1
                math_body = _clean_equation_body("\n".join(buf))
            if math_body:
                blocks.append({"type": "equation", "math": math_body})
            continue
        if st.startswith(r"\["):
            if st.endswith(r"\]") and len(st) > 4:
                math_body = _clean_equation_body(st)
                i += 1
            else:
                buf = [raw_ln]
                i += 1
                while i < n:
                    buf.append(lines[i])
                    if r"\]" in lines[i]:
                        i += 1
                        break
                    i += 1
                math_body = _clean_equation_body("\n".join(buf))
            if math_body:
                blocks.append({"type": "equation", "math": math_body})
            continue
        if st.startswith(r"\begin{equation"):
            buf = [raw_ln]
            i += 1
            while i < n:
                buf.append(lines[i])
                if r"\end{equation" in lines[i]:
                    i += 1
                    break
                i += 1
            math_body = _clean_equation_body("\n".join(buf))
            if math_body:
                blocks.append({"type": "equation", "math": math_body})
            continue

        # Headings: #### subsubsection / ### or ## subsection
        hm = re.match(r"^\s*(#{2,4})\s+(.+?)\s*$", raw_ln)
        if hm:
            hashes, htitle = hm.group(1), hm.group(2)
            lvl = 4 if len(hashes) >= 4 else 3
            blocks.append({"type": "subsection", "level": lvl, "title": _strip_sub_prefix(htitle, lvl)})
            i += 1
            continue

        # Markdown pipe table
        if _is_md_table_row(raw_ln) and i + 1 < n and _is_md_table_sep(lines[i + 1]):
            caption = ""
            if blocks and blocks[-1]["type"] == "prose":
                cm = _TABLE_CAPTION_RE.match(blocks[-1]["text"].strip())
                if cm:
                    blocks.pop()
                    caption = cm.group(1).strip()
            headers = [re.sub(r"^\*\*|\*\*$", "", c.strip()).strip() for c in st[1:-1].split("|")]
            alignments = _parse_md_alignments(lines[i + 1], len(headers))
            i += 2
            rows: List[List[str]] = []
            while i < n and _is_md_table_row(lines[i]):
                row_cells = [c.strip() for c in lines[i].strip()[1:-1].split("|")]
                while len(row_cells) < len(headers):
                    row_cells.append("")
                rows.append(row_cells[: len(headers)])
                i += 1
            blocks.append({
                "type": "table",
                "caption": caption or "Summary Specification",
                "headers": headers,
                "alignments": alignments,
                "rows": rows,
            })
            continue

        # Standalone Table caption line directly before a table
        if _TABLE_CAPTION_RE.match(st) and i + 1 < n and _is_md_table_row(lines[i + 1]):
            blocks.append({"type": "prose", "text": st})
            i += 1
            continue

        # Prose paragraph
        prose_buf: List[str] = []
        while i < n:
            cur = lines[i]
            cst = cur.strip()
            if not cst:
                i += 1
                break
            if (
                cst.startswith("$$")
                or cst.startswith(r"\[")
                or cst.startswith(r"\begin{equation")
                or re.match(r"^\s*#{2,4}\s+\S", cur)
                or (_is_md_table_row(cur) and i + 1 < n and _is_md_table_sep(lines[i + 1]))
                or (_TABLE_CAPTION_RE.match(cst) and i + 1 < n and _is_md_table_row(lines[i + 1]))
            ):
                break
            prose_buf.append(cst)
            i += 1
        if prose_buf:
            blocks.append({"type": "prose", "text": " ".join(prose_buf)})

    return blocks


def _format_author_display_list(
    authors: Optional[List[Any]],
    author_names: Optional[str],
    affiliation: Optional[str],
) -> List[Dict[str, str]]:
    """Normalize structured authors or legacy strings into uniform dicts."""
    normalized: List[Dict[str, str]] = []
    if authors:
        for a in authors:
            d = a.model_dump() if hasattr(a, "model_dump") else dict(a)
            name = str(d.get("name") or "").strip()
            if not name:
                continue
            normalized.append({
                "name": name,
                "department": str(d.get("department") or "").strip(),
                "institution": str(d.get("institution") or "").strip(),
                "city": str(d.get("city") or "").strip(),
                "country": str(d.get("country") or "").strip(),
                "email": str(d.get("email") or "").strip(),
            })
        if normalized:
            return normalized

    raw_names = [
        p.strip()
        for p in re.split(r"\s*(?:,|;|\band\b)\s*", (author_names or "").strip())
        if p.strip()
    ]
    raw_affs = [p.strip() for p in (affiliation or "").split(";") if p.strip()]
    if not raw_names and raw_affs:
        raw_names = ["Anonymous"]

    for idx, nm in enumerate(raw_names):
        aff_str = raw_affs[idx] if idx < len(raw_affs) else (raw_affs[0] if len(raw_affs) == 1 else "")
        dept, inst, rest, email = "", "", "", ""
        if aff_str:
            parts = [x.strip() for x in aff_str.split(",") if x.strip()]
            email_parts = [x for x in parts if "@" in x]
            non_email = [x for x in parts if "@" not in x]
            if email_parts:
                email = email_parts[0]
            if len(non_email) == 1:
                inst = non_email[0]
            elif len(non_email) == 2:
                dept, inst = non_email[0], non_email[1]
            elif len(non_email) >= 3:
                dept, inst = non_email[0], non_email[1]
                rest = ", ".join(non_email[2:])
        normalized.append({
            "name": nm,
            "department": dept,
            "institution": inst,
            "city": rest,
            "country": "",
            "email": email,
        })
    return normalized


def _build_latex_author_block(
    authors: Optional[List[Any]],
    author_names: Optional[str],
    affiliation: Optional[str],
) -> List[str]:
    """Build balanced multi-row IEEEtran \\author{...} using \\and and \\linebreakand."""
    auth_list = _format_author_display_list(authors, author_names, affiliation)
    if not auth_list:
        return [r"\author{\IEEEauthorblockN{Anonymous}}"]

    blocks: List[str] = []
    for a in auth_list:
        aff_lines: List[str] = []
        if a["department"]:
            aff_lines.append(r"\textit{" + latex_escape(a["department"]) + r"}")
        if a["institution"]:
            aff_lines.append(r"\textit{" + latex_escape(a["institution"]) + r"}")
        loc = ", ".join(p for p in (a["city"], a["country"]) if p)
        if loc:
            aff_lines.append(latex_escape(loc))
        if a["email"]:
            aff_lines.append(latex_escape(a["email"]))

        entry = r"\IEEEauthorblockN{" + latex_escape(a["name"]) + r"}"
        if aff_lines:
            entry += "\n" + r"\IEEEauthorblockA{" + (" \\\\\n").join(aff_lines) + r"}"
        blocks.append(entry)

    n = len(blocks)
    if n <= 3:
        row_sizes = [n]
    elif n == 4:
        row_sizes = [2, 2]
    else:
        row_sizes = []
        rem = n
        while rem > 0:
            take = 3 if rem >= 5 or rem == 3 else (2 if rem in (2, 4) else 1)
            row_sizes.append(take)
            rem -= take

    out: List[str] = [r"\author{"]
    cursor = 0
    for r_idx, r_len in enumerate(row_sizes):
        if r_idx > 0:
            out.append(r"\linebreakand")
        row_items = blocks[cursor : cursor + r_len]
        cursor += r_len
        for c_idx, blk in enumerate(row_items):
            if c_idx > 0:
                out.append(r"\and")
            out.append(blk)
    out.append(r"}")
    return out


def _clean_cell_text_for_non_latex(text: str) -> str:
    s = sanitize_export_text(text)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    return s.strip()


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
    authors: Optional[List[Any]] = None,
    acknowledgment: Optional[str] = None,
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
    auth_list = _format_author_display_list(authors, author_names, affiliation)
    if auth_list:
        display_names = ", ".join(a["name"] for a in auth_list)
        auth_p = doc.add_paragraph()
        auth_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        auth_p.paragraph_format.space_after = Pt(2)
        auth_run = auth_p.add_run(display_names)
        auth_run.font.name = "Times New Roman"
        auth_run.font.size = Pt(11)

        aff_parts: List[str] = []
        seen_aff: set[str] = set()
        for a in auth_list:
            line = ", ".join(
                p for p in (a["department"], a["institution"], a["city"], a["country"]) if p
            )
            if line and line not in seen_aff:
                seen_aff.add(line)
                aff_parts.append(line)
        aff_summary = "; ".join(aff_parts) or (affiliation or "")
        if aff_summary:
            aff_p = doc.add_paragraph()
            aff_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            aff_p.paragraph_format.space_after = Pt(12)
            aff_run = aff_p.add_run(aff_summary)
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
    eq_counter = 0
    table_counter = 0
    sub_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    inline_ack_parts: List[str] = []

    # ── Sections ─────────────────────────────────────────────────────────────
    section_idx = 0
    for sec in sections:
        sec_low = sec.section_name.lower().strip()
        if sec_low in ("title", "abstract", "index terms", "references"):
            continue
        if strip_roman_prefix(sec.section_name).lower() in ("acknowledgment", "acknowledgments"):
            if sec.content and sec.content.strip():
                inline_ack_parts.append(sec.content.strip())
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

        sub_idx = 0
        subsub_idx = 0
        for blk in parse_structured_section_blocks(sec.content):
            btype = blk["type"]
            if btype == "subsection":
                if blk["level"] == 3:
                    letter = sub_letters[sub_idx % len(sub_letters)]
                    sub_idx += 1
                    subsub_idx = 0
                    label = f"{letter}. {blk['title']}"
                else:
                    subsub_idx += 1
                    label = f"{subsub_idx}) {blk['title']}:"
                sp = doc.add_paragraph()
                sp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                sp.paragraph_format.space_before = Pt(6)
                sp.paragraph_format.space_after = Pt(2)
                srun = sp.add_run(label)
                srun.font.name = "Times New Roman"
                srun.font.size = Pt(10)
                srun.font.italic = True
            elif btype == "equation":
                eq_counter += 1
                ep = doc.add_paragraph()
                ep.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ep.paragraph_format.space_before = Pt(4)
                ep.paragraph_format.space_after = Pt(4)
                erun = ep.add_run(f"{blk['math']}    ({eq_counter})")
                erun.font.name = "Times New Roman"
                erun.font.size = Pt(10)
            elif btype == "table":
                table_counter += 1
                roman_tbl = _ROMAN_NUMERALS[table_counter - 1] if table_counter - 1 < len(_ROMAN_NUMERALS) else str(table_counter)
                tcap_p = doc.add_paragraph()
                tcap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                tcap_p.paragraph_format.space_before = Pt(6)
                tcap_p.paragraph_format.space_after = Pt(2)
                tc_run = tcap_p.add_run(f"TABLE {roman_tbl}: {blk['caption'].upper()}")
                tc_run.font.name = "Times New Roman"
                tc_run.font.size = Pt(8)
                tc_run.font.bold = True

                headers = blk["headers"]
                rows = blk["rows"]
                if headers:
                    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
                    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                    # Apply minimal IEEE horizontal borders (top/header-bottom/bottom)
                    tbl_pr = tbl._tbl.tblPr
                    borders = OxmlElement("w:tblBorders")
                    for b_name, b_val in (("top", "single"), ("bottom", "single"), ("insideH", "none"), ("left", "none"), ("right", "none"), ("insideV", "none")):
                        el = OxmlElement(f"w:{b_name}")
                        el.set(qn("w:val"), b_val)
                        el.set(qn("w:sz"), "6" if b_val == "single" else "0")
                        el.set(qn("w:color"), "000000")
                        borders.append(el)
                    tbl_pr.append(borders)
                    for j, htext in enumerate(headers):
                        cell = tbl.cell(0, j)
                        p0 = cell.paragraphs[0]
                        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        r0 = p0.add_run(_clean_cell_text_for_non_latex(htext))
                        r0.font.name = "Times New Roman"
                        r0.font.size = Pt(8)
                        r0.font.bold = True
                    for i_r, rdata in enumerate(rows, start=1):
                        for j, cval in enumerate(rdata):
                            cell = tbl.cell(i_r, j)
                            p1 = cell.paragraphs[0]
                            r1 = p1.add_run(_clean_cell_text_for_non_latex(cval))
                            r1.font.name = "Times New Roman"
                            r1.font.size = Pt(8)
                    sp_after = doc.add_paragraph()
                    sp_after.paragraph_format.space_after = Pt(4)
            else:
                para_text = blk["text"]
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.first_line_indent = Inches(0.2)
                p.paragraph_format.space_after = Pt(4)
                p_run = p.add_run(_clean_cell_text_for_non_latex(para_text))
                p_run.font.name = "Times New Roman"
                p_run.font.size = Pt(10)

                for fg in fig_entries:
                    n = fg["num"]
                    if n not in inserted_nums and re.search(rf"(?:Fig\.|Figure)\s*{n}\b", para_text, re.IGNORECASE):
                        _insert_docx_figure(
                            doc, fg["image_path"], fg["caption"], figure_number=n, span_columns=bool(fg.get("span_columns"))
                        )
                        inserted_nums.add(n)

        sec_clean = strip_roman_prefix(sec.section_name).lower()
        for fg in fig_entries:
            n = fg["num"]
            target_clean = strip_roman_prefix(fg["section_name"]).lower() if fg["section_name"] else ""
            if n not in inserted_nums and (
                (target_clean and target_clean == sec_clean)
                or (not target_clean and "methodology" in sec_clean)
            ):
                _insert_docx_figure(
                    doc, fg["image_path"], fg["caption"], figure_number=n, span_columns=bool(fg.get("span_columns"))
                )
                inserted_nums.add(n)

    for fg in fig_entries:
        if fg["num"] not in inserted_nums:
            _insert_docx_figure(
                doc, fg["image_path"], fg["caption"], figure_number=fg["num"], span_columns=bool(fg.get("span_columns"))
            )
            inserted_nums.add(fg["num"])

    # ── Optional Acknowledgment ──────────────────────────────────────────────
    ack_text = (acknowledgment or "").strip() or " ".join(inline_ack_parts).strip()
    if ack_text:
        ack_h = doc.add_paragraph()
        ack_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ack_h.paragraph_format.space_before = Pt(10)
        ack_h.paragraph_format.space_after = Pt(4)
        ack_hr = ack_h.add_run("ACKNOWLEDGMENT")
        ack_hr.font.name = "Times New Roman"
        ack_hr.font.size = Pt(10)
        ack_hr.font.bold = True
        ack_p = doc.add_paragraph()
        ack_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        ack_p.paragraph_format.first_line_indent = Inches(0.2)
        ack_p.paragraph_format.space_after = Pt(4)
        ack_pr = ack_p.add_run(ack_text)
        ack_pr.font.name = "Times New Roman"
        ack_pr.font.size = Pt(10)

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


def _insert_docx_figure(
    doc: docx.Document,
    img_path: Path,
    caption: str,
    figure_number: int = 1,
    span_columns: bool = False,
) -> None:
    """Inserts a figure image sized generously while preserving natural aspect ratio, plus 8 pt caption."""
    try:
        fig_p = doc.add_paragraph()
        fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fig_p.paragraph_format.space_before = Pt(6)
        fig_p.paragraph_format.space_after = Pt(2)
        fig_run = fig_p.add_run()
        target_w_in = 4.5
        try:
            with PILImage.open(str(img_path)) as im:
                iw, ih = im.size
                if iw > 0 and ih > 0:
                    ratio = iw / ih
                    base_w = 6.5 if (span_columns or ratio >= 2.0) else 4.5
                    target_w_in = min(base_w, 4.5 * ratio)
        except Exception:
            target_w_in = 6.5 if span_columns else 4.5
        fig_run.add_picture(str(img_path), width=Inches(target_w_in))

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
    authors: Optional[List[Any]] = None,
    acknowledgment: Optional[str] = None,
) -> str:
    """
    Builds an IEEEtran LaTeX document (.tex) reproducing the reference IEEE conference
    template (multi-author grid, Abstract, Index Terms, Roman sections, lettered
    subsections, numbered equations, booktabs tables, single/two-column figures,
    optional Acknowledgment, and IEEE BibTeX bibliography), and returns the .zip path.
    """
    tex_path = Path(path).resolve()
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [
        r"\documentclass[conference]{IEEEtran}",
        r"\IEEEoverridecommandlockouts",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{cite}",
        r"\usepackage{amsmath,amssymb,amsfonts}",
        r"\usepackage{algorithmic}",
        r"\usepackage{graphicx}",
        r"\usepackage{textcomp}",
        r"\usepackage{xcolor}",
        r"\usepackage{booktabs}",
        r"\usepackage{tabularx}",
        r"\usepackage{array}",
        r"\usepackage{microtype}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\widowpenalty=10000",
        r"\clubpenalty=10000",
        r"\displaywidowpenalty=10000",
        "",
        r"\makeatletter",
        r"\newcommand{\linebreakand}{%",
        r"  \end{@IEEEauthorhalign}",
        r"  \hfill\mbox{}\par",
        r"  \mbox{}\hfill\begin{@IEEEauthorhalign}",
        r"}",
        r"\makeatother",
        "",
        r"\begin{document}",
        "",
        r"\title{" + latex_escape(title) + r"}",
        "",
    ]

    lines.extend(_build_latex_author_block(authors, author_names, affiliation))
    lines.extend(["", r"\maketitle", ""])

    valid_ref_nums = {ref.ref_number for ref in references}

    lines += [
        r"\begin{abstract}",
        _latex_escape_with_citations(abstract, valid_ref_nums),
        r"\end{abstract}",
        "",
    ]

    if index_terms:
        joined_terms = ", ".join(t.strip() for t in index_terms if t and t.strip()).rstrip(".")
        if joined_terms:
            joined_terms += "."
        lines += [
            r"\begin{IEEEkeywords}",
            latex_escape(joined_terms),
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
        width_px, height_px = 0, 0
        try:
            with PILImage.open(str(fg["image_path"])) as im:
                width_px, height_px = im.size
        except Exception:
            pass
        copied_figs.append({
            **fg,
            "rel_path": f"figures/{target_name}",
            "width_px": width_px,
            "height_px": height_px,
        })

    inserted_nums: set[int] = set()
    eq_counter = 0
    table_counter = 0
    inline_ack_parts: List[str] = []

    def _emit_latex_fig(fg: Dict[str, Any]) -> None:
        n = fg["num"]
        w, h = fg.get("width_px", 0), fg.get("height_px", 0)
        wide = bool(fg.get("span_columns"))
        tall = (w > 0 and h > 0 and (h / w) >= 1.35)
        if wide:
            lines.append(r"\begin{figure*}[t]")
            lines.append(r"\centering")
            lines.append(r"\includegraphics[width=0.98\textwidth,height=0.48\textheight,keepaspectratio]{" + fg["rel_path"] + "}")
            lines.append(r"\caption{" + latex_escape(fg["caption"]) + r"}")
            lines.append(r"\label{fig" + str(n) + r"}")
            lines.append(r"\end{figure*}")
        else:
            lines.append(r"\begin{figure}[htbp]")
            lines.append(r"\centering")
            if tall:
                lines.append(r"\includegraphics[width=\columnwidth,height=0.45\textheight,keepaspectratio]{" + fg["rel_path"] + "}")
            else:
                lines.append(r"\includegraphics[width=\columnwidth]{" + fg["rel_path"] + "}")
            lines.append(r"\caption{" + latex_escape(fg["caption"]) + r"}")
            lines.append(r"\label{fig" + str(n) + r"}")
            lines.append(r"\end{figure}")
        lines.append("")

    def _emit_latex_table(blk: Dict[str, Any], t_num: int) -> None:
        headers: List[str] = blk["headers"]
        rows: List[List[str]] = blk["rows"]
        alignments: List[str] = blk["alignments"]
        caption: str = blk["caption"].rstrip(".")
        if not headers:
            return
        ncols = len(headers)
        max_row_chars = max([sum(len(c) for c in headers)] + [sum(len(c) for c in r) for r in rows] + [0])
        use_wide = ncols >= 5 or (ncols >= 4 and max_row_chars >= 115)
        env = "table*" if use_wide else "table"
        pos = "[t]" if use_wide else "[htbp]"
        tbl_width = r"\textwidth" if use_wide else r"\columnwidth"

        col_max_lens = [
            max([len(headers[j])] + [len(r[j]) for r in rows if j < len(r)])
            for j in range(ncols)
        ]
        col_specs: List[str] = []
        has_x_col = False
        for j in range(ncols):
            col_vals = [r[j].strip() for r in rows if j < len(r) and r[j].strip()]
            is_numeric = bool(col_vals) and all(
                re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?%?", v) for v in col_vals
            ) and len(headers[j]) <= 14
            if is_numeric:
                col_specs.append("r")
            elif col_max_lens[j] <= 12 and ncols >= 3 and any(ml > 14 for ml in col_max_lens):
                al = alignments[j] if j < len(alignments) else "c"
                col_specs.append("c" if al == "c" else "l")
            else:
                col_specs.append(r">{\raggedright\arraybackslash}X")
                has_x_col = True
        if not has_x_col:
            widest = max(range(ncols), key=lambda idx: col_max_lens[idx])
            col_specs[widest] = r">{\raggedright\arraybackslash}X"

        spec_str = "".join(col_specs)
        lines.append(rf"\begin{{{env}}}{pos}")
        lines.append(r"\centering")
        lines.append(r"\caption{" + _latex_escape_with_citations(caption, valid_ref_nums) + r"}")
        lines.append(rf"\label{{tab:{t_num}}}")
        lines.append(r"\renewcommand{\arraystretch}{1.15}")
        lines.append(r"\footnotesize")
        lines.append(rf"\begin{{tabularx}}{{{tbl_width}}}{{{spec_str}}}")
        lines.append(r"\toprule")
        hdr_cells = [r"\textbf{" + _latex_escape_with_citations(h, valid_ref_nums) + r"}" for h in headers]
        lines.append(" & ".join(hdr_cells) + r" \\")
        lines.append(r"\midrule")
        for row in rows:
            cells = [_latex_escape_with_citations(row[j] if j < len(row) else "", valid_ref_nums) for j in range(ncols)]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabularx}")
        lines.append(rf"\end{{{env}}}")
        lines.append("")

    for sec in sections:
        sec_low = sec.section_name.lower().strip()
        if sec_low in ("title", "abstract", "index terms", "references"):
            continue
        sec_title = strip_roman_prefix(sec.section_name)
        if sec_title.lower() in ("acknowledgment", "acknowledgments"):
            if sec.content and sec.content.strip():
                inline_ack_parts.append(sec.content.strip())
            continue

        lines.append(r"\section{" + latex_escape(sec_title) + "}")

        for blk in parse_structured_section_blocks(sec.content):
            btype = blk["type"]
            if btype == "subsection":
                cmd = r"\subsubsection{" if blk["level"] >= 4 else r"\subsection{"
                lines.append(cmd + latex_escape(blk["title"]) + "}")
                lines.append("")
            elif btype == "equation":
                eq_counter += 1
                lines.append(r"\begin{equation}")
                lines.append(blk["math"])
                lines.append(rf"\label{{eq:{eq_counter}}}")
                lines.append(r"\end{equation}")
                lines.append("")
            elif btype == "table":
                table_counter += 1
                _emit_latex_table(blk, table_counter)
            else:
                para = blk["text"]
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

    ack_text = (acknowledgment or "").strip() or " ".join(inline_ack_parts).strip()
    if ack_text:
        lines.append(r"\section*{Acknowledgment}")
        lines.append(_latex_escape_with_citations(ack_text, valid_ref_nums))
        lines.append("")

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


_INLINE_LATEX_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]{1,120}?)(?<!\$)\$(?!\$)|\\\(([^)\n]{1,120}?)\\\)")
_BOLD_MD_RE = re.compile(r"\*\*([^\n*]{1,120}?)\*\*")


def _escape_prose_and_cites(text: str, valid_ref_nums: set[int]) -> str:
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
    joined = "".join(parts)
    # Merge adjacent citations like "\cite{ref1} \cite{ref2}\cite{ref3}" -> "\cite{ref1,ref2,ref3}"
    # so the IEEE cite package compresses ranges cleanly (e.g. [1]-[3]).
    return re.sub(
        r"\\cite\{[^}]+\}(?:\s*\\cite\{[^}]+\})+",
        lambda cm: r"\cite{" + ",".join(re.findall(r"\\cite\{([^}]+)\}", cm.group(0))) + "}",
        joined,
    )


def _escape_bold_and_cites(text: str, valid_ref_nums: set[int]) -> str:
    out: List[str] = []
    cursor = 0
    for bm in _BOLD_MD_RE.finditer(text):
        out.append(_escape_prose_and_cites(text[cursor:bm.start()], valid_ref_nums))
        out.append(r"\textbf{" + _escape_prose_and_cites(bm.group(1), valid_ref_nums) + r"}")
        cursor = bm.end()
    out.append(_escape_prose_and_cites(text[cursor:], valid_ref_nums))
    return "".join(out)


def _is_probable_inline_math(inner: str) -> bool:
    s = inner.strip()
    if not s:
        return False
    # Currency like "$100" or "$5.50" without math operators/LaTeX commands
    if s[0].isdigit() and not re.search(r"[\\^_=<>]|\\[A-Za-z]+", s):
        return False
    return True


def _latex_escape_with_citations(text: str, valid_ref_nums: set[int]) -> str:
    """Escape LaTeX text while converting [n]/[1]-[3] into \\cite{refN} and preserving safe inline math."""
    out: List[str] = []
    cursor = 0
    for mm in _INLINE_LATEX_MATH_RE.finditer(text):
        inner = mm.group(1) if mm.group(1) is not None else mm.group(2)
        if not _is_probable_inline_math(inner or ""):
            continue
        out.append(_escape_bold_and_cites(text[cursor:mm.start()], valid_ref_nums))
        out.append("$" + sanitize_export_text(inner.strip()) + "$")
        cursor = mm.end()
    out.append(_escape_bold_and_cites(text[cursor:], valid_ref_nums))
    return "".join(out)


_CONFERENCE_VENUE_RE = re.compile(
    r"\b(?:conference|conf\.?|proc\.?|proceedings|symposium|workshop|congress|"
    r"cvpr|iccv|eccv|neurips|nips|icml|iclr|aaai|ijcai|acl|emnlp|naacl|"
    r"icassp|globecom|icc|infocom|iros|icra|kdd|sigir|sigmod|chi)\b",
    re.IGNORECASE,
)


def _format_bibtex_entry(ref: PaperReference) -> str:
    """Format a PaperReference as a BibTeX @article / @inproceedings / @book / @misc entry."""
    cite_key = f"ref{ref.ref_number}"
    authors = " and ".join(ref.authors) if ref.authors else "Unknown Author"
    year = str(ref.year) if ref.year else "n.d."
    venue = ref.venue or ref.source_api or "Preprint"
    venue_low = (ref.venue or "").lower()
    src_low = (ref.source_api or "").lower()
    url_low = (ref.url or "").lower()

    is_arxiv = src_low == "arxiv" or "arxiv" in venue_low or "arxiv.org" in url_low
    is_conf = (not is_arxiv) and bool(_CONFERENCE_VENUE_RE.search(venue_low))
    is_book = (not is_arxiv) and (not is_conf) and bool(
        re.search(r"\b(?:press|handbook|textbook|monograph|springer\s+book)\b", venue_low)
    )

    if is_arxiv:
        arxiv_m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", f"{ref.doi or ''} {ref.url or ''}")
        howpub = f"arXiv preprint arXiv:{arxiv_m.group(1)}" if arxiv_m else "arXiv preprint"
        lines = [
            f"@misc{{{cite_key},",
            f"  author = {{{latex_escape(authors)}}},",
            f"  title = {{{{{latex_escape(ref.title)}}}}},",
            f"  howpublished = {{{latex_escape(howpub)}}},",
            f"  year = {{{latex_escape(year)}}},",
        ]
    elif is_conf:
        lines = [
            f"@inproceedings{{{cite_key},",
            f"  author = {{{latex_escape(authors)}}},",
            f"  title = {{{{{latex_escape(ref.title)}}}}},",
            f"  booktitle = {{{latex_escape(venue)}}},",
            f"  year = {{{latex_escape(year)}}},",
        ]
    elif is_book:
        lines = [
            f"@book{{{cite_key},",
            f"  author = {{{latex_escape(authors)}}},",
            f"  title = {{{{{latex_escape(ref.title)}}}}},",
            f"  publisher = {{{latex_escape(venue)}}},",
            f"  year = {{{latex_escape(year)}}},",
        ]
    else:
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
    authors: Optional[List[Any]] = None,
    acknowledgment: Optional[str] = None,
) -> str:
    """
    Builds a clean Markdown export (.md) preserving section order, canonical
    Roman headings, multi-figure placements, optional Acknowledgment, and ordered IEEE references.
    """
    md_path = Path(path).resolve()
    md_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [f"# {sanitize_export_text(title)}", ""]
    auth_list = _format_author_display_list(authors, author_names, affiliation)
    if auth_list:
        names_str = ", ".join(sanitize_export_text(a["name"]) for a in auth_list)
        affs = list(dict.fromkeys(
            ", ".join(p for p in (a["department"], a["institution"], a["city"], a["country"]) if p)
            for a in auth_list
            if any(a[k] for k in ("department", "institution", "city", "country"))
        ))
        aff_str = sanitize_export_text("; ".join(affs) or (affiliation or ""))
        meta = " | ".join(part for part in (names_str, aff_str) if part)
        if meta:
            lines.extend([f"*{meta}*", ""])

    lines.extend([f"**Abstract**— {sanitize_export_text(abstract)}", ""])
    if index_terms:
        clean_terms = ", ".join(sanitize_export_text(t) for t in index_terms)
        lines.extend([f"**Index Terms**— {clean_terms}", ""])

    fig_entries = _resolve_figures_list(figure, figures)
    inserted_nums: set[int] = set()
    inline_ack_parts: List[str] = []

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
        if strip_roman_prefix(sec.section_name).lower() in ("acknowledgment", "acknowledgments"):
            if sec.content and sec.content.strip():
                inline_ack_parts.append(sec.content.strip())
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

    ack_text = (acknowledgment or "").strip() or " ".join(inline_ack_parts).strip()
    if ack_text:
        lines.extend(["## Acknowledgment", "", sanitize_export_text(ack_text), ""])

    if references:
        lines.extend(["## References", ""])
        for ref in references:
            lines.append(f"- {sanitize_export_text(format_ieee_reference(ref))}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved Markdown to %s", md_path)
    return str(md_path)
