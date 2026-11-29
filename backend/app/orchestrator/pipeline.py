"""
Orchestrator / Pipeline Controller
────────────────────────────────────
Runs the 5 agents in order, logs every stage, and yields SSE-friendly
progress events so the frontend can display a live status bar.

Usage (async generator):
    async for event in run_pipeline(paper_input):
        # event is a dict: {"stage": str, "status": str, "data": ...}
"""

from __future__ import annotations

import uuid
import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, Any, Dict, Optional

from app.schemas.paper import (
    ResearchPaperInput,
    GeneratedPaperResponse,
)
from app.agents.planner_agent import PlannerAgent
from app.agents.literature_agent import LiteratureAgent
from app.agents.writer_agent import WriterAgent, align_citations_and_references
from app.agents.diagram_agent import DiagramAgent
from app.agents.formatter_agent import FormatterAgent
from app.agents.reviewer_agent import ReviewerAgent
from app.diagrams import render
from app.core.logging_config import redact_secrets
from app.schemas.paper import FigureItem
from app.services.paper_store import save_paper_record
from app.services.similarity import compute_similarity_report

logger = logging.getLogger(__name__)

# Stage names
STAGE_PLANNING    = "planning"
STAGE_LITERATURE  = "literature"
STAGE_WRITING     = "writing"
STAGE_DIAGRAM     = "diagram"
STAGE_FORMATTING  = "formatting"
STAGE_REVIEWING   = "reviewing"
STAGE_DONE        = "done"
STAGE_ERROR       = "error"

# Ordered pipeline steps
STEPS = [
    STAGE_PLANNING,
    STAGE_LITERATURE,
    STAGE_WRITING,
    STAGE_DIAGRAM,
    STAGE_FORMATTING,
    STAGE_REVIEWING,
]

# Per-stage timeouts (seconds) — generous for free-tier LLM APIs
_TIMEOUT = {
    STAGE_PLANNING:   300,   # LLM call
    STAGE_LITERATURE: 90,    # 4 API calls in parallel
    STAGE_WRITING:    600,   # large LLM call — 6000 tokens on free tier
    STAGE_DIAGRAM:    60,    # diagram LLM & render
    STAGE_FORMATTING: 30,    # file I/O only
    STAGE_REVIEWING:  15,    # pure logic
}


async def run_pipeline(
    paper_input: ResearchPaperInput,
    user_id: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Async generator that yields progress dicts and finally the full result.

    Each yielded dict:
      { "stage": str, "status": "started"|"completed"|"error", "data": any }

    The final event has stage="done" and data = GeneratedPaperResponse dict.
    """
    paper_id = str(uuid.uuid4())
    logger.info("Pipeline started | paper_id=%s", paper_id)

    planner   = PlannerAgent()
    lit_agent = LiteratureAgent()
    writer    = WriterAgent()
    diagram_agent = DiagramAgent()
    formatter = FormatterAgent()
    reviewer  = ReviewerAgent()

    try:
        # ── 1. Planner ────────────────────────────────────────────────────────
        yield _event(STAGE_PLANNING, "started")
        plan = await _timed(
            planner.run(paper_input),
            STAGE_PLANNING,
        )
        yield _event(STAGE_PLANNING, "completed", {
            "sections":            [s.section_name for s in plan.sections],
            "search_queries":      plan.search_queries,
            "missing_info_flags":  plan.missing_info_flags,
            "index_terms":         plan.index_terms,
        })

        # ── 2. Literature ─────────────────────────────────────────────────────
        yield _event(STAGE_LITERATURE, "started")
        raw_literature = await _timed(
            lit_agent.run(plan.search_queries),
            STAGE_LITERATURE,
        )
        yield _event(STAGE_LITERATURE, "completed", {
            "paper_count": len(raw_literature.papers),
            "references": [
                {"ref_number": p.ref_number, "title": p.title, "year": p.year, "source": p.source_api}
                for p in raw_literature.papers
            ],
        })

        # ── 3. Writer ─────────────────────────────────────────────────────────
        yield _event(STAGE_WRITING, "started")
        draft = await _timed(
            writer.run(paper_input, plan, raw_literature),
            STAGE_WRITING,
        )
        draft, literature = align_citations_and_references(draft, raw_literature)
        yield _event(STAGE_WRITING, "completed", {
            "sections_drafted":    len(draft.sections),
            "abstract_word_count": len(draft.abstract.split()),
        })

        # ── 3b. Diagram ────────────────────────────────────────────────────────
        yield _event(STAGE_DIAGRAM, "started")
        selected_diagram_types = paper_input.resolved_diagram_types()
        generated_figures: list[Dict[str, Any]] = []
        generated_specs: list[Dict[str, Any]] = []
        figure_info: Optional[Dict[str, Any]] = None
        diag_spec: Optional[Dict[str, Any]] = None
        if not selected_diagram_types:
            yield _event(STAGE_DIAGRAM, "completed", {"skipped": True, "diagram_count": 0})
        else:
            project_root = Path(__file__).resolve().parents[3]
            data_fig_dir = project_root / "data" / "figures"
            data_fig_dir.mkdir(parents=True, exist_ok=True)
            for fig_idx, dtype in enumerate(selected_diagram_types, start=1):
                try:
                    spec = await _timed(
                        diagram_agent.run(paper_input, diagram_type=dtype),
                        STAGE_DIAGRAM,
                    )
                    if spec:
                        fig_filename = f"{paper_id}_fig{fig_idx}.png"
                        data_fig_path = data_fig_dir / fig_filename
                        rendered_png = render(spec, data_fig_path)
                        if rendered_png and Path(rendered_png).exists():
                            span_cols = False
                            try:
                                from PIL import Image as PILImage
                                with PILImage.open(str(data_fig_path)) as im:
                                    w_px, h_px = im.size
                                    if w_px > 0 and h_px > 0 and (w_px / h_px) >= 2.0:
                                        span_cols = True
                            except Exception:
                                pass
                            fig_entry = {
                                "id": f"fig{fig_idx}",
                                "caption": spec.get("caption", "System Architecture Overview"),
                                "image_path": str(data_fig_path),
                                "url": f"/figures/{fig_filename}",
                                "section_name": "III. Methodology",
                                "figure_number": fig_idx,
                                "is_diagram": True,
                                "span_columns": span_cols,
                            }
                            generated_figures.append(fig_entry)
                            generated_specs.append({**spec, "id": f"fig{fig_idx}"})
                            logger.info(
                                "Diagram (%s) generated and saved to data/figures/%s | caption: %s",
                                dtype,
                                fig_filename,
                                fig_entry["caption"],
                            )
                        else:
                            logger.warning("Diagram render did not output file for %s: skipping.", dtype)
                    else:
                        logger.warning("Diagram specification generation returned None for %s.", dtype)
                except Exception as exc:
                    logger.warning("Diagram generation failed for %s: %s", dtype, exc)

            figure_info = generated_figures[0] if generated_figures else None
            diag_spec = generated_specs[0] if generated_specs else None
            yield _event(
                STAGE_DIAGRAM,
                "completed",
                figure_info if len(generated_figures) == 1 else (
                    {"diagram_count": len(generated_figures), "figures": generated_figures}
                    if generated_figures
                    else {"skipped": True, "diagram_count": 0}
                ),
            )

        # ── 4. Formatter ──────────────────────────────────────────────────────
        yield _event(STAGE_FORMATTING, "started")
        figures_list = [FigureItem(**fg) for fg in generated_figures]
        file_paths = await _timed(
            formatter.run(
                paper_id=paper_id,
                title=paper_input.title,
                writer_output=draft,
                literature=literature,
                author_names=paper_input.author_names,
                affiliation=paper_input.affiliation,
                figure=figure_info,
                figures=[fg.model_dump() for fg in figures_list],
                authors=[a.model_dump() for a in paper_input.authors] if paper_input.authors else None,
                acknowledgment=paper_input.acknowledgment,
            ),
            STAGE_FORMATTING,
        )
        yield _event(STAGE_FORMATTING, "completed", {"files": list(file_paths.keys())})

        # ── 5. Reviewer ───────────────────────────────────────────────────────
        yield _event(STAGE_REVIEWING, "started")
        review = await _timed(
            reviewer.run(
                draft,
                literature,
                figure=figure_info,
                input_data=paper_input,
                figures=[fg.model_dump() for fg in figures_list],
            ),
            STAGE_REVIEWING,
        )
        yield _event(STAGE_REVIEWING, "completed", {
            "passed":        review.passed,
            "warning_count": len(review.warnings),
            "warnings":      [{"severity": w.severity, "message": w.message, "section": w.section} for w in review.warnings],
        })

        similarity_report = await compute_similarity_report(
            draft.abstract,
            draft.sections,
            literature.papers,
        )

        # ── Build final response ──────────────────────────────────────────────
        docx_url  = f"/papers/download/{paper_id}/docx"
        latex_url = f"/papers/download/{paper_id}/latex"
        pdf_url   = f"/papers/download/{paper_id}/pdf"
        markdown_url = f"/papers/download/{paper_id}/markdown"

        response = GeneratedPaperResponse(
            paper_id=paper_id,
            title=paper_input.title,
            abstract=draft.abstract,
            index_terms=draft.index_terms,
            sections=draft.sections,
            references=literature.papers,
            reviewer_report=review,
            similarity_report=similarity_report,
            docx_url=docx_url,
            latex_url=latex_url,
            pdf_url=pdf_url,
            markdown_url=markdown_url,
            figure=figures_list[0] if figures_list else None,
            figures=figures_list,
            diagram_spec=diag_spec,
            pdf_method=file_paths.get("pdf_method", "reportlab"),
            pdf_fallback_reason=file_paths.get("pdf_fallback_reason"),
            original_abstract=draft.abstract,
            original_sections=[s.model_copy(deep=True) for s in draft.sections],
        )

        # Merge unused retrieved references at tail so regeneration keeps full pool
        used_keys = {(r.title.lower(), r.year) for r in literature.papers}
        extra_refs = [
            p.model_copy(update={"ref_number": len(literature.papers) + idx + 1})
            for idx, p in enumerate(
                r for r in raw_literature.papers if (r.title.lower(), r.year) not in used_keys
            )
        ]

        storage_mode = await save_paper_record(
            paper_id,
            {
                "paper_id": paper_id,
                "user_id": user_id,
                "title": paper_input.title,
                "input_data": paper_input.model_dump(),
                "paper": response.model_dump(),
                "original_abstract": draft.abstract,
                "original_sections": [s.model_dump() for s in draft.sections],
                "original_references": [r.model_dump() for r in literature.papers],
                "all_references": [r.model_dump() for r in (literature.papers + extra_refs)],
                "reference_abstracts": {
                    r.title.strip().lower(): (r.abstract or "")
                    for r in (literature.papers + extra_refs)
                    if (r.title or "").strip() and (r.abstract or "").strip()
                },
                "diagram_spec": diag_spec,
            },
        )
        response.storage_mode = storage_mode

        logger.info("Pipeline completed | paper_id=%s | storage=%s", paper_id, storage_mode)
        yield _event(STAGE_DONE, "completed", response.model_dump())

    except asyncio.TimeoutError as exc:
        msg = redact_secrets(str(exc) or type(exc).__name__)
        logger.error("Pipeline timeout | paper_id=%s | %s", paper_id, msg)
        yield _event(STAGE_ERROR, "error", {"message": f"Stage timed out: {msg}"})
    except Exception as exc:
        msg = redact_secrets(str(exc) or type(exc).__name__)
        logger.error("Pipeline error | paper_id=%s | %s", paper_id, msg)
        yield _event(STAGE_ERROR, "error", {"message": msg})


# ── helpers ───────────────────────────────────────────────────────────────────

def _event(stage: str, status: str, data: Any = None) -> Dict[str, Any]:
    return {"stage": stage, "status": status, "data": data}


async def _timed(coro, stage: str):
    """Run coro with per-stage timeout. Raises asyncio.TimeoutError on breach."""
    timeout = _TIMEOUT.get(stage, 120)
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        raise asyncio.TimeoutError(f"'{stage}' exceeded {timeout}s timeout")


async def _save_to_db(paper_id: str, title: str, response: GeneratedPaperResponse) -> None:
    await save_paper_record(
        paper_id,
        {
            "paper_id": paper_id,
            "title": title,
            "paper": response.model_dump(),
        },
    )
