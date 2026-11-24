"""
Formatter Agent
───────────────
Converts the drafted sections + references into:
  • An IEEE-style DOCX file  (via python-docx)
  • A LaTeX source file      (IEEEtran class)

Output files are written to backend/outputs/<paper_id>/.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, List, Dict, Any

from app.agents.base import BaseAgent
from app.schemas.paper import WriterOutput, LiteratureOutput, PaperReference, DraftSection
from app.exporters import export_docx, export_latex

# Output directory (relative to repo root at runtime)
_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs"


class FormatterAgent(BaseAgent):
    name = "FormatterAgent"

    async def run(
        self,
        paper_id: str,
        title: str,
        writer_output: WriterOutput,
        literature: LiteratureOutput,
        author_names: Optional[str] = None,
        affiliation: Optional[str] = None,
        figure: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Returns dict with keys: docx_path, latex_path, zip_path, pdf_path.
        """
        out_dir = _OUTPUT_DIR / paper_id
        out_dir.mkdir(parents=True, exist_ok=True)

        docx_path  = out_dir / f"{paper_id}.docx"
        latex_path = out_dir / f"{paper_id}.tex"
        pdf_path   = out_dir / f"{paper_id}.pdf"
        zip_path   = out_dir / f"{paper_id}.zip"

        with self._timed("DOCX generation"):
            export_docx(
                path=docx_path,
                title=title,
                author_names=author_names,
                affiliation=affiliation,
                abstract=writer_output.abstract,
                index_terms=writer_output.index_terms,
                sections=writer_output.sections,
                references=literature.papers,
                figure=figure,
            )

        with self._timed("LaTeX generation"):
            zip_res = export_latex(
                path=latex_path,
                title=title,
                author_names=author_names,
                affiliation=affiliation,
                abstract=writer_output.abstract,
                index_terms=writer_output.index_terms,
                sections=writer_output.sections,
                references=literature.papers,
                figure=figure,
            )
            zip_path = Path(zip_res)

        with self._timed("PDF generation"):
            try:
                self._write_pdf(
                    path=pdf_path,
                    title=title,
                    author_names=author_names,
                    affiliation=affiliation,
                    abstract=writer_output.abstract,
                    index_terms=writer_output.index_terms,
                    sections=writer_output.sections,
                    references=literature.papers,
                    figure=figure,
                )
            except Exception as exc:
                self.logger.warning("PDF generation failed: %s", exc)

        self.log(f"Files written to {out_dir}")
        return {
            "docx_path": str(docx_path),
            "latex_path": str(latex_path),
            "zip_path": str(zip_path),
            "pdf_path":  str(pdf_path),
        }

    # ── DOCX ──────────────────────────────────────────────────────────────────

    def _write_docx(
        self,
        path: Path,
        title: str,
        author_names: Optional[str],
        affiliation: Optional[str],
        abstract: str,
        index_terms: List[str],
        sections: List[DraftSection],
        references: List[PaperReference],
    ) -> None:
        from docx import Document
        from docx.shared import Pt, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        doc = Document()

        # ── Page margins ──
        for section in doc.sections:
            section.top_margin = Inches(1)
            section.bottom_margin = Inches(1)
            section.left_margin = Inches(0.75)
            section.right_margin = Inches(0.75)

        # ── Title ──
        title_para = doc.add_paragraph()
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title_para.add_run(title)
        title_run.bold = True
        title_run.font.size = Pt(18)

        # ── Author & affiliation ──
        if author_names:
            auth_para = doc.add_paragraph()
            auth_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            auth_run = auth_para.add_run(author_names)
            auth_run.font.size = Pt(11)
        if affiliation:
            aff_para = doc.add_paragraph()
            aff_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            aff_run = aff_para.add_run(affiliation)
            aff_run.italic = True
            aff_run.font.size = Pt(10)

        doc.add_paragraph()  # spacer

        # ── Abstract ──
        self._add_section_heading(doc, "Abstract")
        abs_para = doc.add_paragraph(abstract)
        abs_para.style.font.size = Pt(10)

        # ── Index Terms ──
        if index_terms:
            it_para = doc.add_paragraph()
            it_run = it_para.add_run("Index Terms — ")
            it_run.bold = True
            it_para.add_run(", ".join(index_terms) + ".")
            it_para.style.font.size = Pt(10)

        doc.add_paragraph()

        # ── Body Sections ──
        for sec in sections:
            if sec.section_name.lower() in ("title", "abstract", "index terms"):
                continue
            self._add_section_heading(doc, sec.section_name)
            for para_text in sec.content.split("\n\n"):
                para_text = para_text.strip()
                if para_text:
                    p = doc.add_paragraph()
                    self._add_inline_citations(p, para_text)

        # ── References ──
        self._add_section_heading(doc, "References")
        for ref in references:
            ref_text = self._format_ieee_ref(ref)
            p = doc.add_paragraph(ref_text)
            p.style.font.size = Pt(9)

        doc.save(str(path))

    def _add_section_heading(self, doc, text: str) -> None:
        from docx.shared import Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        h = doc.add_paragraph()
        h.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = h.add_run(text)
        run.bold = True
        run.font.size = Pt(11)

    def _add_inline_citations(self, para, text: str) -> None:
        """Split text on [n] citations and add bold runs for citations."""
        from docx.shared import Pt

        parts = re.split(r"(\[\d+(?:,\s*\d+)*\])", text)
        for part in parts:
            run = para.add_run(part)
            run.font.size = Pt(10)
            if re.match(r"^\[\d+(?:,\s*\d+)*\]$", part):
                run.bold = True

    def _format_ieee_ref(self, ref: PaperReference) -> str:
        """Format a single reference in IEEE style."""
        authors = ", ".join(ref.authors[:6])
        if len(ref.authors) > 6:
            authors += " et al."
        year = ref.year or "n.d."
        venue = f" {ref.venue}," if ref.venue else ""
        doi = f" doi: {ref.doi}." if ref.doi else (f" {ref.url}." if ref.url else "")
        return f"[{ref.ref_number}] {authors}, \"{ref.title}\",{venue} {year}.{doi}"

    # ── PDF ──────────────────────────────────────────────────────────────────

    def _write_pdf(
        self,
        path: Path,
        title: str,
        author_names: Optional[str],
        affiliation: Optional[str],
        abstract: str,
        index_terms: List[str],
        sections: List[DraftSection],
        references: List[PaperReference],
        figure: Optional[Dict[str, Any]] = None,
    ) -> None:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib.colors import HexColor
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Image
        )
        from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

        doc = SimpleDocTemplate(
            str(path),
            pagesize=letter,
            topMargin=0.8 * inch,
            bottomMargin=0.8 * inch,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            title=title,
            author=author_names or "",
        )

        styles = getSampleStyleSheet()

        # Custom styles
        style_title = ParagraphStyle(
            "IEEETitle",
            parent=styles["Title"],
            fontSize=18,
            leading=22,
            alignment=TA_CENTER,
            spaceAfter=4,
            textColor=HexColor("#111111"),
        )
        style_author = ParagraphStyle(
            "IEEEAuthor",
            parent=styles["Normal"],
            fontSize=11,
            alignment=TA_CENTER,
            spaceAfter=2,
        )
        style_affiliation = ParagraphStyle(
            "IEEEAffiliation",
            parent=styles["Normal"],
            fontSize=10,
            alignment=TA_CENTER,
            textColor=HexColor("#444444"),
            spaceAfter=8,
        )
        style_section_heading = ParagraphStyle(
            "IEEESectionHeading",
            parent=styles["Heading2"],
            fontSize=11,
            leading=14,
            spaceBefore=14,
            spaceAfter=4,
            textColor=HexColor("#111111"),
        )
        style_body = ParagraphStyle(
            "IEEEBody",
            parent=styles["Normal"],
            fontSize=10,
            leading=13,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        )
        style_abstract_label = ParagraphStyle(
            "IEEEAbstractLabel",
            parent=styles["Heading3"],
            fontSize=11,
            leading=14,
            spaceBefore=10,
            spaceAfter=4,
            alignment=TA_LEFT,
        )
        style_ref = ParagraphStyle(
            "IEEERef",
            parent=styles["Normal"],
            fontSize=9,
            leading=11,
            spaceAfter=3,
        )
        style_index = ParagraphStyle(
            "IEEEIndex",
            parent=styles["Normal"],
            fontSize=10,
            leading=12,
            spaceAfter=8,
        )
        style_caption = ParagraphStyle(
            "IEEECaption",
            parent=styles["Normal"],
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=8,
        )

        # Figure setup
        fig_inserted = False
        fig_img_path: Optional[Path] = None
        fig_caption = "System Architecture Overview"
        if figure and isinstance(figure, dict):
            raw_img = figure.get("image_path")
            if raw_img and Path(raw_img).exists():
                fig_img_path = Path(raw_img)
            fig_caption = figure.get("caption", fig_caption)

        def _append_pdf_figure() -> None:
            if not fig_img_path:
                return
            img = Image(str(fig_img_path))
            target_w = 3.4 * inch
            if img.imageWidth > 0:
                scale = target_w / img.imageWidth
                img.drawWidth = target_w
                img.drawHeight = img.imageHeight * scale
            img.hAlign = "CENTER"
            elements.append(Spacer(1, 6))
            elements.append(img)
            elements.append(Paragraph(f"Fig. 1. {self._pdf_escape(fig_caption)}", style_caption))

        elements = []

        # ── Title ──
        elements.append(Paragraph(self._pdf_escape(title), style_title))

        # ── Author + Affiliation ──
        if author_names:
            elements.append(Paragraph(self._pdf_escape(author_names), style_author))
        if affiliation:
            elements.append(Paragraph(
                f"<i>{self._pdf_escape(affiliation)}</i>", style_affiliation
            ))

        elements.append(Spacer(1, 8))
        elements.append(HRFlowable(
            width="100%", thickness=0.5, color=HexColor("#cccccc"),
            spaceAfter=8, spaceBefore=4,
        ))

        # ── Abstract ──
        elements.append(Paragraph("<b>Abstract</b>", style_abstract_label))
        elements.append(Paragraph(self._pdf_escape(abstract), style_body))

        # ── Index Terms ──
        if index_terms:
            terms_str = ", ".join(index_terms)
            elements.append(Paragraph(
                f"<b>Index Terms — </b>{self._pdf_escape(terms_str)}", style_index
            ))

        elements.append(HRFlowable(
            width="100%", thickness=0.5, color=HexColor("#cccccc"),
            spaceAfter=10, spaceBefore=6,
        ))

        # ── Body Sections ──
        section_idx = 0
        roman_nums = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
        for sec in sections:
            if sec.section_name.lower() in ("title", "abstract", "index terms"):
                continue
            roman = roman_nums[section_idx] if section_idx < len(roman_nums) else str(section_idx + 1)
            section_idx += 1
            heading_text = f"{roman}. {sec.section_name.upper()}"
            elements.append(Paragraph(
                f"<b>{self._pdf_escape(heading_text)}</b>", style_section_heading
            ))
            # Split content into paragraphs
            for para_text in sec.content.split("\n\n"):
                para_text = para_text.strip()
                if para_text:
                    # Bold inline citation markers [n]
                    escaped = self._pdf_escape(para_text)
                    escaped = re.sub(
                        r"\[(\d+(?:,\s*\d+)*)\]",
                        r"<b>[\1]</b>",
                        escaped,
                    )
                    elements.append(Paragraph(escaped, style_body))

                    # Insert Fig. 1 after the first paragraph that cites it
                    if fig_img_path and not fig_inserted and re.search(r"(?:Fig\.|Figure)\s*1\b", para_text, re.IGNORECASE):
                        _append_pdf_figure()
                        fig_inserted = True

            # Fallback: if in Methodology and figure not yet inserted
            if fig_img_path and not fig_inserted and "methodology" in sec.section_name.lower():
                _append_pdf_figure()
                fig_inserted = True

        # ── References ──
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("<b>References</b>", style_section_heading))
        for ref in references:
            ref_text = self._format_ieee_ref(ref)
            elements.append(Paragraph(self._pdf_escape(ref_text), style_ref))

        doc.build(elements)

    def _pdf_escape(self, text: str) -> str:
        """Escape XML-special characters for reportlab Paragraph markup."""
        text = text.replace("&", "&amp;")
        text = text.replace("<", "&lt;")
        text = text.replace(">", "&gt;")
        return text

    # ── LaTeX ─────────────────────────────────────────────────────────────────

    def _write_latex(
        self,
        path: Path,
        title: str,
        author_names: Optional[str],
        affiliation: Optional[str],
        abstract: str,
        index_terms: List[str],
        sections: List[DraftSection],
        references: List[PaperReference],
    ) -> None:
        lines: List[str] = []

        lines += [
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
            r"\title{" + self._latex_escape(title) + r"}",
        ]

        # Author block
        if author_names or affiliation:
            auth_str = self._latex_escape(author_names or "Anonymous")
            aff_str  = self._latex_escape(affiliation or "")
            lines.append(
                r"\author{\IEEEauthorblockN{" + auth_str + r"}"
                + (r"\IEEEauthorblockA{" + aff_str + r"}" if aff_str else "")
                + r"}"
            )

        lines += [r"\maketitle", ""]

        # Abstract
        lines += [
            r"\begin{abstract}",
            self._latex_escape(abstract),
            r"\end{abstract}",
            "",
        ]

        # Index Terms
        if index_terms:
            it_str = ", ".join(index_terms)
            lines += [
                r"\begin{IEEEkeywords}",
                self._latex_escape(it_str),
                r"\end{IEEEkeywords}",
                "",
            ]

        # Sections
        for sec in sections:
            if sec.section_name.lower() in ("title", "abstract", "index terms"):
                continue
            # Strip Roman numeral prefix for \section{}
            sec_title = re.sub(r"^[IVXLCDM]+\.\s+", "", sec.section_name)
            lines.append(r"\section{" + self._latex_escape(sec_title) + "}")
            lines.append(self._latex_escape(sec.content))
            lines.append("")

        # References
        lines.append(r"\begin{thebibliography}{99}")
        for ref in references:
            cite_key = f"ref{ref.ref_number}"
            lines.append(r"\bibitem{" + cite_key + "}")
            lines.append(self._latex_escape(self._format_ieee_ref(ref)))
            lines.append("")
        lines.append(r"\end{thebibliography}")
        lines.append("")
        lines.append(r"\end{document}")

        path.write_text("\n".join(lines), encoding="utf-8")

    def _latex_escape(self, text: str) -> str:
        """
        Escape special LaTeX characters using a single-pass regex to avoid
        double-escaping (e.g. braces inside \\textbackslash{} being re-escaped).
        """
        # Map each special char to its LaTeX escape
        _CHAR_MAP = {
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
        # Single-pass: replace each character individually in one scan
        result = []
        for ch in text:
            result.append(_CHAR_MAP.get(ch, ch))
        return "".join(result)
