"""
Formatter Agent
───────────────
Converts the drafted sections + references into:
  • An IEEE-style DOCX file  (via python-docx)
  • A LaTeX source file      (IEEEtran class)

Output files are written to backend/outputs/<paper_id>/.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Optional, List, Dict, Any

from app.agents.base import BaseAgent
from app.schemas.paper import WriterOutput, LiteratureOutput, PaperReference, DraftSection
from app.exporters import (
    _resolve_figures_list,
    export_docx,
    export_latex,
    format_ieee_section_heading,
    strip_roman_prefix,
)

_PDF_CHAR_TRANS = str.maketrans({
    "\u2010": "-",     # hyphen
    "\u2011": "-",     # non-breaking hyphen (e.g. Real‑time)
    "\u2012": "-",     # figure dash
    "\u2013": "-",     # en-dash
    "\u2212": "-",     # minus sign
    "\u2014": " -- ",  # em-dash
    "\u00a0": " ",     # non-breaking space
    "\u2009": " ",     # thin space
    "\u200a": " ",     # hair space
    "\u202f": " ",     # narrow non-breaking space (e.g. sub‑100 ms)
    "\u200b": "",      # zero-width space
    "\u200c": "",      # zero-width non-joiner
    "\u200d": "",      # zero-width joiner
    "\ufeff": "",      # BOM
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


def sanitize_pdf_text(text: str) -> str:
    """
    Normalize Unicode punctuation/whitespace unsupported by ReportLab Type1 fonts
    while preserving cp1252/Latin-1 accents (such as 'Ramírez-Pereda').
    """
    cleaned = text.translate(_PDF_CHAR_TRANS)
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
        figures: Optional[List[Dict[str, Any]]] = None,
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
                figures=figures,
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
                figures=figures,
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
                    figures=figures,
                )
            except Exception as exc:
                self.logger.warning("PDF generation failed: %s", exc)

        self.log(f"Files written to {out_dir}")
        return {
            "docx_path": str(docx_path),
            "latex_path": str(latex_path),
            "zip_path": str(zip_path),
            "pdf_path":  str(pdf_path),
            "pdf_method": "reportlab",
        }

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
        figures: Optional[List[Dict[str, Any]]] = None,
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
        fig_entries = _resolve_figures_list(figure, figures)
        inserted_nums: set[int] = set()

        def _append_pdf_figure(fg: Dict[str, Any]) -> None:
            img_p = fg["image_path"]
            img = Image(str(img_p))
            target_w = 3.4 * inch
            if img.imageWidth > 0:
                scale = target_w / img.imageWidth
                img.drawWidth = target_w
                img.drawHeight = img.imageHeight * scale
            img.hAlign = "CENTER"
            elements.append(Spacer(1, 6))
            elements.append(img)
            elements.append(Paragraph(f"Fig. {fg['num']}. {self._pdf_escape(fg['caption'])}", style_caption))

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
        for sec in sections:
            if sec.section_name.lower() in ("title", "abstract", "index terms", "references"):
                continue
            heading_text = format_ieee_section_heading(sec.section_name, section_idx)
            section_idx += 1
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

                    for fg in fig_entries:
                        n = fg["num"]
                        if n not in inserted_nums and re.search(rf"(?:Fig\.|Figure)\s*{n}\b", para_text, re.IGNORECASE):
                            _append_pdf_figure(fg)
                            inserted_nums.add(n)

            sec_clean = strip_roman_prefix(sec.section_name).lower()
            for fg in fig_entries:
                n = fg["num"]
                target_clean = strip_roman_prefix(fg["section_name"]).lower() if fg["section_name"] else ""
                if n not in inserted_nums and (
                    (target_clean and target_clean == sec_clean)
                    or (not target_clean and "methodology" in sec_clean)
                ):
                    _append_pdf_figure(fg)
                    inserted_nums.add(n)

        for fg in fig_entries:
            if fg["num"] not in inserted_nums:
                _append_pdf_figure(fg)
                inserted_nums.add(fg["num"])

        # ── References ──
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("<b>References</b>", style_section_heading))
        for ref in references:
            ref_text = self._format_ieee_ref(ref)
            elements.append(Paragraph(self._pdf_escape(ref_text), style_ref))

        doc.build(elements)

    def _pdf_escape(self, text: str) -> str:
        """Sanitize unsupported PDF glyphs and escape XML-special characters for reportlab."""
        text = sanitize_pdf_text(text)
        text = text.replace("&", "&amp;")
        text = text.replace("<", "&lt;")
        text = text.replace(">", "&gt;")
        return text
