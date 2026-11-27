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
import shutil
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

from app.agents.base import BaseAgent
from app.schemas.paper import WriterOutput, LiteratureOutput, PaperReference, DraftSection
from app.exporters import (
    _resolve_figures_list,
    export_docx,
    export_latex,
    export_markdown,
    format_ieee_section_heading,
    sanitize_export_text,
    strip_roman_prefix,
)


def sanitize_pdf_text(text: str) -> str:
    """
    Normalize Unicode punctuation/whitespace unsupported by ReportLab Type1 fonts
    while preserving cp1252/Latin-1 accents (such as 'Ramírez-Pereda').
    """
    return sanitize_export_text(text)


def find_pdflatex() -> Tuple[Optional[str], Optional[str]]:
    """Locate pdflatex and bibtex executables on PATH or standard MiKTeX Windows paths."""
    pdflatex_bin = shutil.which("pdflatex")
    if not pdflatex_bin:
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            Path(local_app) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdflatex.exe" if local_app else None,
            Path(r"C:\Program Files\MiKTeX\miktex\bin\x64\pdflatex.exe"),
            Path(r"C:\Program Files (x86)\MiKTeX\miktex\bin\x64\pdflatex.exe"),
        ]
        for cand in candidates:
            if cand and cand.is_file():
                pdflatex_bin = str(cand)
                break

    if not pdflatex_bin:
        return None, None

    bibtex_bin = shutil.which("bibtex")
    if not bibtex_bin:
        sibling = Path(pdflatex_bin).with_name("bibtex.exe" if pdflatex_bin.lower().endswith(".exe") else "bibtex")
        if sibling.is_file():
            bibtex_bin = str(sibling)

    return pdflatex_bin, bibtex_bin


def _extract_latex_error(stdout: str, stderr: str, rc: int) -> str:
    """Extract a concise user-facing reason when pdflatex compilation fails."""
    for line in (stdout or "").splitlines():
        s = line.strip()
        if s.startswith("!"):
            return re.sub(r"\s+", " ", s)[:200]
    err_lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    if err_lines:
        return re.sub(r"\s+", " ", err_lines[-1])[:200]
    return f"pdflatex exited with status {rc}"


def _compile_pdf_with_pdflatex_detailed(tex_path: Path, pdf_path: Path) -> Tuple[bool, Optional[str]]:
    """
    Compile LaTeX source + BibTeX into PDF via pdflatex -> bibtex -> pdflatex x2.
    Returns (True, None) when pdflatex produces a non-empty PDF; otherwise (False, reason_or_none).
    reason_or_none is None only when pdflatex is not installed on the system.
    """
    pdflatex_bin, bibtex_bin = find_pdflatex()
    if not pdflatex_bin:
        return False, None

    work_dir = tex_path.parent
    stem = tex_path.stem
    flags = ["-interaction=nonstopmode", "-halt-on-error", tex_path.name]
    if "miktex" in pdflatex_bin.lower():
        flags.insert(0, "--enable-installer")
    try:
        r1 = subprocess.run(
            [pdflatex_bin, *flags],
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r1.returncode != 0:
            return False, _extract_latex_error(r1.stdout, r1.stderr, r1.returncode)

        aux_path = work_dir / f"{stem}.aux"
        if bibtex_bin and aux_path.exists() and "\\citation" in aux_path.read_text(encoding="utf-8", errors="ignore"):
            subprocess.run(
                [bibtex_bin, stem],
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )

        r2 = subprocess.run(
            [pdflatex_bin, *flags],
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r2.returncode != 0:
            return False, _extract_latex_error(r2.stdout, r2.stderr, r2.returncode)

        r3 = subprocess.run(
            [pdflatex_bin, *flags],
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r3.returncode != 0:
            return False, _extract_latex_error(r3.stdout, r3.stderr, r3.returncode)

        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            return True, None
        return False, "pdflatex completed without producing a PDF file"
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"pdflatex error: {type(exc).__name__}"


def _compile_pdf_with_pdflatex(tex_path: Path, pdf_path: Path) -> bool:
    ok, _ = _compile_pdf_with_pdflatex_detailed(tex_path, pdf_path)
    return ok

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
        md_path    = out_dir / f"{paper_id}.md"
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

        with self._timed("Markdown generation"):
            export_markdown(
                path=md_path,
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

        pdf_method = "reportlab"
        pdf_fallback_reason: Optional[str] = None
        with self._timed("PDF generation"):
            compiled = False
            try:
                compiled, pdf_fallback_reason = _compile_pdf_with_pdflatex_detailed(latex_path, pdf_path)
            except Exception as exc:
                self.logger.warning("pdflatex compile attempt failed: %s", exc)
                compiled = False
                pdf_fallback_reason = f"pdflatex error: {type(exc).__name__}"

            if compiled:
                pdf_method = "pdflatex"
                pdf_fallback_reason = None
            else:
                if pdf_fallback_reason:
                    self.logger.warning("Falling back to ReportLab PDF: %s", pdf_fallback_reason)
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

        self.log(f"Files written to {out_dir} (pdf_method={pdf_method})")
        return {
            "docx_path": str(docx_path),
            "latex_path": str(latex_path),
            "zip_path": str(zip_path),
            "pdf_path":  str(pdf_path),
            "markdown_path": str(md_path),
            "pdf_method": pdf_method,
            "pdf_fallback_reason": pdf_fallback_reason,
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
