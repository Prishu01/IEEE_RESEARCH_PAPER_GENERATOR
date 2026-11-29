"""
Papers API
──────────
Endpoints:
  POST /papers/generate        – stream pipeline progress via SSE
  POST /papers/validate        – validate input only (no generation)
  GET  /papers/history         – list previously generated papers
  GET  /papers/download/{id}/docx   – download DOCX
  GET  /papers/download/{id}/latex  – download LaTeX
  GET  /papers/{paper_id}      – fetch a single paper record
  DELETE /papers/{paper_id}    – delete a history record
"""

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.api.auth import resolve_caller_identity

from app.agents.diagram_agent import normalize_diagram_type, validate_diagram_spec
from app.agents.formatter_agent import FormatterAgent
from app.agents.reviewer_agent import ReviewerAgent
from app.agents.writer_agent import WriterAgent, align_citations_and_references
from app.core.logging_config import redact_secrets
from app.diagrams import render as render_diagram
from app.orchestrator.pipeline import run_pipeline
from app.schemas.paper import (
    DiagramSpecUpdate,
    DraftSection,
    FigureItem,
    FiguresReorderRequest,
    GeneratedPaperResponse,
    LiteratureOutput,
    PaperReference,
    PaperUpdateRequest,
    ParaphraseSentenceRequest,
    RegenerateSectionRequest,
    ResearchPaperInput,
    WriterOutput,
)
from app.services.figures import (
    MAX_FIGURES_PER_PAPER,
    renumber_figures_and_text,
    resolve_figure_path,
    validate_and_store_image,
)
from app.services.history_service import list_papers, get_paper, delete_paper
from app.services.paper_store import get_paper_record, save_paper_record
from app.services.similarity import compute_similarity_report

router = APIRouter(prefix="/papers", tags=["Research Papers"])

# Where Formatter Agent writes files
_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs"


def _enforce_paper_ownership(record: Dict[str, Any], owner_id: Optional[str]) -> None:
    """Enforce strict per-user / per-guest-session paper ownership."""
    rec_owner = record.get("user_id")
    if rec_owner:
        if not owner_id:
            raise HTTPException(status_code=401, detail="Authentication required to access this paper.")
        if owner_id != rec_owner:
            raise HTTPException(status_code=403, detail="You do not have permission to access this paper.")
    elif owner_id is not None:
        raise HTTPException(status_code=403, detail="You do not have permission to access this paper.")


async def _authorize_download(paper_id: str, owner_id: Optional[str]) -> None:
    """Verify caller owns the target paper before reading or regenerating export files."""
    record = await get_paper_record(paper_id)
    if record is not None:
        _enforce_paper_ownership(record, owner_id)
    elif owner_id is not None:
        raise HTTPException(status_code=404, detail="Paper not found")


# ── Generate (SSE stream) ─────────────────────────────────────────────────────

@router.post("/generate")
async def generate_paper(
    paper_input: ResearchPaperInput,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """
    Streams pipeline progress as Server-Sent Events (SSE).

    Each event is a JSON-encoded dict:
      { "stage": str, "status": str, "data": any }

    The final event has stage="done" and data=GeneratedPaperResponse.
    """
    owner_id, _is_auth = caller

    async def event_generator():
        async for event in run_pipeline(paper_input, user_id=owner_id):
            payload = json.dumps(event)
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Validate only ─────────────────────────────────────────────────────────────

@router.post("/validate")
def validate_paper_input(paper: ResearchPaperInput):
    return {
        "message": "Research paper input validated successfully",
        "paper": paper.model_dump(),
    }


# ── History ───────────────────────────────────────────────────────────────────

@router.get("/history")
async def get_history(
    limit: int = 20,
    skip: int = 0,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    owner_id, is_authenticated = caller
    if not is_authenticated or not owner_id:
        return {"papers": [], "count": 0}
    papers = await list_papers(user_id=owner_id, limit=limit, skip=skip)
    return {"papers": papers, "count": len(papers)}


# ── Download ──────────────────────────────────────────────────────────────────
# NOTE: These routes MUST come before /{paper_id} to avoid the wildcard
# capturing "download" as a paper_id.

async def _ensure_export_file(paper_id: str, expected_path: Path) -> None:
    """
    On ephemeral cloud hosts (e.g., Render free tier), /app/outputs may be wiped
    on spin-down or redeploy while MongoDB retains the paper record.
    Rebuild the export bundle from MongoDB / memory store when missing on disk.
    """
    if expected_path.exists():
        return

    record = await get_paper_record(paper_id)
    if not record:
        return

    paper_dict = record.get("paper") if isinstance(record.get("paper"), dict) else record
    if not isinstance(paper_dict, dict) or not paper_dict.get("sections"):
        return

    raw_sections = paper_dict.get("sections") or []
    sections = [s if isinstance(s, DraftSection) else DraftSection(**s) for s in raw_sections]
    writer_out = WriterOutput(
        abstract=paper_dict.get("abstract", ""),
        index_terms=paper_dict.get("index_terms", []),
        sections=sections,
    )
    raw_refs = paper_dict.get("references") or []
    refs = [
        r if isinstance(r, PaperReference) else PaperReference(**{"source_api": "saved", **r})
        for r in raw_refs
    ]
    literature = LiteratureOutput(papers=refs, query_used=[])

    raw_figs = paper_dict.get("figures") or (
        [paper_dict["figure"]] if paper_dict.get("figure") else []
    )
    valid_figs: List[Dict[str, Any]] = []
    for fg in raw_figs:
        if not isinstance(fg, dict):
            continue
        img_p = fg.get("image_path")
        if img_p and Path(img_p).is_file():
            valid_figs.append(fg)
        elif fg.get("is_diagram") and isinstance(fg.get("diagram_spec"), dict):
            try:
                spec = fg["diagram_spec"]
                d_type = normalize_diagram_type(spec.get("diagram_type") or fg.get("diagram_type"))
                res = render_diagram(spec, paper_id=f"{paper_id}_{fg.get('id', 'fig')}", diagram_type=d_type)
                fg_copy = dict(fg)
                fg_copy["image_path"] = res["image_path"]
                valid_figs.append(fg_copy)
            except Exception:
                continue

    inp_raw = record.get("input_data") if isinstance(record.get("input_data"), dict) else {}
    primary_fig = valid_figs[0] if valid_figs else None
    authors_raw = paper_dict.get("authors") or inp_raw.get("authors")

    await FormatterAgent().run(
        paper_id=paper_id,
        title=paper_dict.get("title", "Research Paper"),
        writer_output=writer_out,
        literature=literature,
        author_names=inp_raw.get("author_names") or paper_dict.get("author_names"),
        affiliation=inp_raw.get("affiliation") or paper_dict.get("affiliation"),
        figure=primary_fig,
        figures=valid_figs,
        authors=authors_raw,
        acknowledgment=inp_raw.get("acknowledgment"),
    )


@router.get("/download/{paper_id}/docx")
async def download_docx(
    paper_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    await _authorize_download(paper_id, caller[0])
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.docx"
    await _ensure_export_file(paper_id, path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="DOCX file not found")
    return FileResponse(
        path=str(path),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"paper_{paper_id[:8]}.docx",
    )


@router.get("/download/{paper_id}/latex")
async def download_latex(
    paper_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    await _authorize_download(paper_id, caller[0])
    zip_path = _OUTPUT_DIR / paper_id / f"{paper_id}.zip"
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.tex"
    if not zip_path.exists() and not path.exists():
        await _ensure_export_file(paper_id, zip_path)
    if zip_path.exists():
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename=f"paper_{paper_id[:8]}_latex.zip",
        )
    if not path.exists():
        raise HTTPException(status_code=404, detail="LaTeX file not found")
    return FileResponse(
        path=str(path),
        media_type="application/x-tex",
        filename=f"paper_{paper_id[:8]}.tex",
    )


@router.get("/download/{paper_id}/pdf")
async def download_pdf(
    paper_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    await _authorize_download(paper_id, caller[0])
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.pdf"
    await _ensure_export_file(paper_id, path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="PDF file not found")
    return FileResponse(
        path=str(path),
        media_type="application/pdf",
        filename=f"paper_{paper_id[:8]}.pdf",
    )


@router.get("/download/{paper_id}/markdown")
async def download_markdown(
    paper_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    await _authorize_download(paper_id, caller[0])
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.md"
    await _ensure_export_file(paper_id, path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Markdown file not found")
    return FileResponse(
        path=str(path),
        media_type="text/markdown; charset=utf-8",
        filename=f"paper_{paper_id[:8]}.md",
    )


# ── Edit & Regenerate (Single Source of Truth) ───────────────────────────────


async def _rebuild_exports_and_review(
    record: Dict[str, Any],
    writer_out: WriterOutput,
    literature: LiteratureOutput,
) -> Dict[str, Any]:
    """Re-export all document formats and re-run Reviewer without rewriting user text."""
    paper_id = record["paper_id"]
    paper_dict = record["paper"]
    inp_raw = record.get("input_data")
    input_data = ResearchPaperInput(**inp_raw) if isinstance(inp_raw, dict) else None

    figures_raw = paper_dict.get("figures") or (
        [paper_dict["figure"]] if paper_dict.get("figure") else []
    )
    primary_fig = figures_raw[0] if figures_raw else paper_dict.get("figure")

    formatter = FormatterAgent()
    file_paths = await formatter.run(
        paper_id=paper_id,
        title=paper_dict["title"],
        writer_output=writer_out,
        literature=literature,
        author_names=inp_raw.get("author_names") if isinstance(inp_raw, dict) else None,
        affiliation=inp_raw.get("affiliation") if isinstance(inp_raw, dict) else None,
        figure=primary_fig,
        figures=figures_raw,
        authors=inp_raw.get("authors") if isinstance(inp_raw, dict) else None,
        acknowledgment=inp_raw.get("acknowledgment") if isinstance(inp_raw, dict) else None,
    )

    edited_names = {s.section_name for s in writer_out.sections if s.user_edited}
    reviewer = ReviewerAgent()
    review = await reviewer.run(
        writer_out,
        literature,
        figure=primary_fig,
        input_data=input_data,
        edited_sections=edited_names,
        figures=figures_raw,
    )

    paper_dict["abstract"] = writer_out.abstract
    paper_dict["index_terms"] = writer_out.index_terms
    paper_dict["sections"] = [s.model_dump() for s in writer_out.sections]
    hydrated_refs = _hydrate_reference_abstracts(list(literature.papers), record)
    literature = LiteratureOutput(papers=hydrated_refs, query_used=literature.query_used)
    abs_map = dict(record.get("reference_abstracts") or {})
    for r in hydrated_refs:
        if (r.title or "").strip() and (r.abstract or "").strip():
            abs_map.setdefault(r.title.strip().lower(), r.abstract or "")
    record["reference_abstracts"] = abs_map
    paper_dict["references"] = [r.model_dump() for r in literature.papers]
    paper_dict["reviewer_report"] = review.model_dump()
    sim_report = await compute_similarity_report(
        writer_out.abstract,
        writer_out.sections,
        literature.papers,
    )
    paper_dict["similarity_report"] = sim_report.model_dump()
    paper_dict["pdf_method"] = file_paths.get("pdf_method", paper_dict.get("pdf_method", "reportlab"))
    paper_dict["pdf_fallback_reason"] = file_paths.get("pdf_fallback_reason")
    paper_dict["docx_url"] = f"/papers/download/{paper_id}/docx"
    paper_dict["latex_url"] = f"/papers/download/{paper_id}/latex"
    paper_dict["pdf_url"] = f"/papers/download/{paper_id}/pdf"
    paper_dict["markdown_url"] = f"/papers/download/{paper_id}/markdown"

    storage_mode = await save_paper_record(paper_id, record)
    paper_dict["storage_mode"] = storage_mode
    return paper_dict


@router.put("/{paper_id}", response_model=GeneratedPaperResponse)
async def update_paper_sections(
    paper_id: str,
    req: PaperUpdateRequest,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """
    Save user edits as the single source of truth for every export.
    NEVER runs grounding rewrites on user-typed text; renumbers citations, drops
    uncited references, re-runs Reviewer (marking user edits as info notes), and
    regenerates all export files.
    """
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])

    paper_dict = record["paper"]
    old_sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    edited_marker_set = {n.strip().lower() for n in (req.edited_sections or []) if n}

    new_abstract = req.abstract if req.abstract is not None else paper_dict.get("abstract", "")
    new_index_terms = req.index_terms if req.index_terms is not None else paper_dict.get("index_terms", [])

    if req.sections is not None:
        old_by_name = {s.section_name.lower(): s for s in old_sections}
        new_sections: List[DraftSection] = []
        for s in req.sections:
            prev = old_by_name.get(s.section_name.lower())
            content_changed = prev is None or prev.content != s.content
            marked = s.user_edited or content_changed or (s.section_name.lower() in edited_marker_set)
            is_ph = "[TO BE FILLED:" in s.content or "[Insert" in s.content
            new_sections.append(
                DraftSection(
                    section_name=s.section_name,
                    content=s.content,
                    is_placeholder=is_ph if content_changed else s.is_placeholder,
                    user_edited=marked,
                )
            )
    else:
        new_sections = old_sections

    # Align citations using current active references (append unused pool refs cleanly after)
    merged_pool = _merge_reference_pool(paper_dict, record)

    writer_out = WriterOutput(abstract=new_abstract, index_terms=new_index_terms, sections=new_sections)
    aligned_writer, aligned_lit = align_citations_and_references(
        writer_out, LiteratureOutput(papers=merged_pool, query_used=[])
    )
    # Restore user_edited flags preserved identically by align_citations_and_references
    for s_orig, s_aligned in zip(new_sections, aligned_writer.sections):
        s_aligned.user_edited = s_orig.user_edited

    updated_paper = await _rebuild_exports_and_review(record, aligned_writer, aligned_lit)
    return GeneratedPaperResponse(**updated_paper)


def _hydrate_reference_abstracts(refs: List[PaperReference], record: Dict[str, Any]) -> List[PaperReference]:
    """Restore stored abstracts onto PaperReference entries if missing."""
    abs_map: Dict[str, str] = {}
    for k, v in (record.get("reference_abstracts") or {}).items():
        if isinstance(k, str) and isinstance(v, str) and v.strip():
            abs_map[k.strip().lower()] = v.strip()
    for raw_ref in (record.get("all_references") or []) + (record.get("original_references") or []):
        if isinstance(raw_ref, dict):
            t = str(raw_ref.get("title") or "").strip().lower()
            a = str(raw_ref.get("abstract") or "").strip()
            if t and a:
                abs_map.setdefault(t, a)
    out: List[PaperReference] = []
    for r in refs:
        if not (r.abstract or "").strip():
            stored = abs_map.get((r.title or "").strip().lower())
            if stored:
                r = r.model_copy(update={"abstract": stored})
        out.append(r)
    return out


def _merge_reference_pool(paper_dict: Dict[str, Any], record: Dict[str, Any]) -> List[PaperReference]:
    """Combine active references with stored extra pool references while preserving active ref numbers and abstracts."""
    active_refs = _hydrate_reference_abstracts([PaperReference(**r) for r in paper_dict.get("references", [])], record)
    all_refs = _hydrate_reference_abstracts(
        [PaperReference(**r) for r in (record.get("all_references") or paper_dict.get("references", []))],
        record,
    )
    active_keys = {(r.title.lower(), r.year) for r in active_refs}
    max_num = max((r.ref_number for r in active_refs), default=0)
    merged_pool = list(active_refs)
    for r in all_refs:
        if (r.title.lower(), r.year) not in active_keys:
            max_num += 1
            merged_pool.append(r.model_copy(update={"ref_number": max_num}))
    return merged_pool


@router.post("/{paper_id}/regenerate-section", response_model=GeneratedPaperResponse)
async def regenerate_paper_section(
    paper_id: str,
    req: RegenerateSectionRequest,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """
    Re-run WriterAgent for one section only using the stored Fact Sheet and verified
    citation pool, applying strict grounding to the newly generated text while keeping
    all other user-edited sections untouched.
    """
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])
    if not record.get("input_data"):
        raise HTTPException(status_code=400, detail="Original input facts unavailable for regeneration")

    input_data = ResearchPaperInput(**record["input_data"])
    paper_dict = record["paper"]
    cur_sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    cur_abstract = paper_dict.get("abstract", "")

    merged_pool = _merge_reference_pool(paper_dict, record)

    writer = WriterAgent()
    try:
        regen_abs, regen_sec = await writer.regenerate_section(
            req.section_name,
            input_data,
            LiteratureOutput(papers=merged_pool, query_used=[]),
            cur_sections,
            current_abstract=cur_abstract,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc)) or type(exc).__name__)

    if regen_abs is not None:
        cur_abstract = regen_abs
        paper_dict["original_abstract"] = regen_abs
        record["original_abstract"] = regen_abs
    elif regen_sec is not None:
        replaced = False
        updated_secs: List[DraftSection] = []
        orig_secs = [DraftSection(**s) for s in (record.get("original_sections") or paper_dict.get("sections", []))]
        for idx, s in enumerate(cur_sections):
            if s.section_name.lower() == req.section_name.lower():
                updated_secs.append(regen_sec)
                if idx < len(orig_secs):
                    orig_secs[idx] = regen_sec.model_copy(deep=True)
                replaced = True
            else:
                updated_secs.append(s)
        if not replaced:
            updated_secs.append(regen_sec)
            orig_secs.append(regen_sec.model_copy(deep=True))
        cur_sections = updated_secs
        paper_dict["original_sections"] = [s.model_dump() for s in orig_secs]
        record["original_sections"] = [s.model_dump() for s in orig_secs]

    writer_out = WriterOutput(
        abstract=cur_abstract,
        index_terms=paper_dict.get("index_terms", []),
        sections=cur_sections,
    )
    aligned_writer, aligned_lit = align_citations_and_references(
        writer_out, LiteratureOutput(papers=merged_pool, query_used=[])
    )
    for s_orig, s_aligned in zip(cur_sections, aligned_writer.sections):
        s_aligned.user_edited = s_orig.user_edited

    updated_paper = await _rebuild_exports_and_review(record, aligned_writer, aligned_lit)
    return GeneratedPaperResponse(**updated_paper)


@router.post("/{paper_id}/paraphrase-sentence", response_model=GeneratedPaperResponse)
async def paraphrase_paper_sentence(
    paper_id: str,
    req: ParaphraseSentenceRequest,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """
    Paraphrase a single flagged sentence in the specified section (or Abstract)
    while keeping all other text and user edits untouched, then recompute
    similarity, reviewer checks, and exports.
    """
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])
    if not record.get("input_data"):
        raise HTTPException(status_code=400, detail="Original input facts unavailable for paraphrasing")

    input_data = ResearchPaperInput(**record["input_data"])
    paper_dict = record["paper"]
    cur_sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    cur_abstract = paper_dict.get("abstract", "")

    merged_pool = _merge_reference_pool(paper_dict, record)

    def _replace_sentence_in_text(text: str, old_sent: str, new_sent: str) -> Optional[str]:
        if old_sent in text:
            return text.replace(old_sent, new_sent, 1)
        old_compact = " ".join(old_sent.split())
        if not old_compact:
            return None
        pattern = r"\s+".join(re.escape(part) for part in old_compact.split())
        m = re.search(pattern, text)
        if m:
            return text[:m.start()] + new_sent + text[m.end():]
        return None

    target = req.sentence.strip()
    is_abs = req.section_name.strip().lower() == "abstract"

    # Verify target sentence exists before calling LLM
    if is_abs:
        if _replace_sentence_in_text(cur_abstract, target, target) is None:
            raise HTTPException(status_code=404, detail="Target sentence not found in Abstract")
    else:
        found_idx: Optional[int] = None
        for idx, s in enumerate(cur_sections):
            if s.section_name.lower() == req.section_name.strip().lower():
                if _replace_sentence_in_text(s.content, target, target) is not None:
                    found_idx = idx
                    break
        if found_idx is None:
            raise HTTPException(status_code=404, detail=f"Target sentence not found in '{req.section_name}'")

    writer = WriterAgent()
    try:
        paraphrased = await writer.paraphrase_sentence(
            target,
            input_data,
            LiteratureOutput(papers=merged_pool, query_used=[]),
            section_name=req.section_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=redact_secrets(str(exc)) or type(exc).__name__)

    if is_abs:
        updated_abs = _replace_sentence_in_text(cur_abstract, target, paraphrased)
        if updated_abs is not None:
            cur_abstract = updated_abs
    else:
        cur_sections[found_idx] = DraftSection(
            section_name=cur_sections[found_idx].section_name,
            content=_replace_sentence_in_text(cur_sections[found_idx].content, target, paraphrased) or cur_sections[found_idx].content,
            is_placeholder=cur_sections[found_idx].is_placeholder,
            user_edited=cur_sections[found_idx].user_edited,
        )

    writer_out = WriterOutput(
        abstract=cur_abstract,
        index_terms=paper_dict.get("index_terms", []),
        sections=cur_sections,
    )
    aligned_writer, aligned_lit = align_citations_and_references(
        writer_out, LiteratureOutput(papers=merged_pool, query_used=[])
    )
    for s_orig, s_aligned in zip(cur_sections, aligned_writer.sections):
        s_aligned.user_edited = s_orig.user_edited

    updated_paper = await _rebuild_exports_and_review(record, aligned_writer, aligned_lit)
    return GeneratedPaperResponse(**updated_paper)


# ── Multi-Figure Upload, Reorder & Delete ────────────────────────────────────


@router.post("/{paper_id}/figures", response_model=GeneratedPaperResponse)
async def upload_paper_figure(
    paper_id: str,
    file: UploadFile = File(...),
    caption: str = Form("Uploaded figure"),
    section_name: str = Form("V. Results and Discussion"),
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """Upload PNG/JPG image (max 5 MB, max 10 per paper), strip metadata, auto-number."""
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])

    paper_dict = record["paper"]
    cur_figs = list(
        paper_dict.get("figures")
        or ([paper_dict["figure"]] if paper_dict.get("figure") else [])
    )
    if len(cur_figs) >= MAX_FIGURES_PER_PAPER:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_FIGURES_PER_PAPER} figures allowed per paper.",
        )

    raw_bytes = await file.read()
    try:
        saved_path, fname = validate_and_store_image(raw_bytes, file.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    cur_figs.append(
        FigureItem(
            id=f"fig_{uuid.uuid4().hex[:8]}",
            caption=caption.strip() or "Uploaded Figure",
            image_path=str(saved_path),
            url=f"/figures/{fname}",
            section_name=section_name.strip() or "V. Results and Discussion",
            figure_number=len(cur_figs) + 1,
            is_diagram=False,
        ).model_dump()
    )

    sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    new_abs, new_secs, numbered_figs = renumber_figures_and_text(
        paper_dict.get("abstract", ""), sections, cur_figs
    )
    paper_dict["figures"] = numbered_figs
    paper_dict["figure"] = numbered_figs[0] if numbered_figs else None

    refs = [PaperReference(**r) for r in paper_dict.get("references", [])]
    writer_out = WriterOutput(abstract=new_abs, index_terms=paper_dict.get("index_terms", []), sections=new_secs)
    updated_paper = await _rebuild_exports_and_review(
        record, writer_out, LiteratureOutput(papers=refs, query_used=[])
    )
    return GeneratedPaperResponse(**updated_paper)


@router.put("/{paper_id}/figures/reorder", response_model=GeneratedPaperResponse)
async def reorder_paper_figures(
    paper_id: str,
    req: FiguresReorderRequest,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """Reorder figures, update captions/sections, renumber Fig. 1..N & in-text refs."""
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])

    paper_dict = record["paper"]
    cur_figs = list(
        paper_dict.get("figures")
        or ([paper_dict["figure"]] if paper_dict.get("figure") else [])
    )
    by_id = {f["id"]: dict(f) for f in cur_figs if isinstance(f, dict) and f.get("id")}

    ordered: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in req.figures:
        fg = by_id.get(item.id)
        if fg is None or item.id in seen_ids:
            continue
        seen_ids.add(item.id)
        if item.caption is not None:
            fg["caption"] = item.caption.strip() or fg.get("caption", "Figure")
        if item.section_name is not None:
            fg["section_name"] = item.section_name.strip() or fg.get("section_name", "")
        ordered.append(fg)
    for fg in cur_figs:
        if fg.get("id") not in seen_ids:
            ordered.append(fg)

    sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    new_abs, new_secs, numbered_figs = renumber_figures_and_text(
        paper_dict.get("abstract", ""), sections, ordered
    )
    paper_dict["figures"] = numbered_figs
    paper_dict["figure"] = numbered_figs[0] if numbered_figs else None

    refs = [PaperReference(**r) for r in paper_dict.get("references", [])]
    writer_out = WriterOutput(abstract=new_abs, index_terms=paper_dict.get("index_terms", []), sections=new_secs)
    updated_paper = await _rebuild_exports_and_review(
        record, writer_out, LiteratureOutput(papers=refs, query_used=[])
    )
    return GeneratedPaperResponse(**updated_paper)


@router.delete("/{paper_id}/figures/{figure_id}", response_model=GeneratedPaperResponse)
async def remove_paper_figure(
    paper_id: str,
    figure_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """Delete a figure, update Fig. N numbering and text references, and refresh exports."""
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])

    paper_dict = record["paper"]
    cur_figs = list(
        paper_dict.get("figures")
        or ([paper_dict["figure"]] if paper_dict.get("figure") else [])
    )
    remaining: List[Dict[str, Any]] = []
    removed: Optional[Dict[str, Any]] = None
    for fg in cur_figs:
        if fg.get("id") == figure_id and removed is None:
            removed = fg
        else:
            remaining.append(fg)

    if removed is None:
        raise HTTPException(status_code=404, detail="Figure not found")

    # Delete image safely ONLY if inside data/figures
    if removed.get("image_path"):
        try:
            safe_p = resolve_figure_path(Path(removed["image_path"]).name)
            if safe_p.exists() and str(safe_p) == str(Path(removed["image_path"]).resolve()):
                safe_p.unlink(missing_ok=True)
        except Exception:
            pass

    sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    new_abs, new_secs, numbered_figs = renumber_figures_and_text(
        paper_dict.get("abstract", ""), sections, remaining
    )
    paper_dict["figures"] = numbered_figs
    paper_dict["figure"] = numbered_figs[0] if numbered_figs else None

    refs = [PaperReference(**r) for r in paper_dict.get("references", [])]
    writer_out = WriterOutput(abstract=new_abs, index_terms=paper_dict.get("index_terms", []), sections=new_secs)
    updated_paper = await _rebuild_exports_and_review(
        record, writer_out, LiteratureOutput(papers=refs, query_used=[])
    )
    return GeneratedPaperResponse(**updated_paper)


# ── Editable Diagram Spec & Custom Diagram Upload ────────────────────────────


@router.put("/{paper_id}/diagram", response_model=GeneratedPaperResponse)
async def update_paper_diagram(
    paper_id: str,
    req: DiagramSpecUpdate,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """Validate an edited diagram node/edge spec, re-render PNG, update figure & exports."""
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])

    raw_spec = {
        "diagram_type": normalize_diagram_type(req.diagram_type),
        "caption": req.caption,
        "nodes": req.nodes,
        "edges": req.edges,
    }
    valid_spec, err = validate_diagram_spec(raw_spec)
    if err or valid_spec is None:
        raise HTTPException(status_code=400, detail=err or "Invalid diagram specification")

    fname = f"{paper_id}_fig1_{uuid.uuid4().hex[:6]}.png"
    target_path = resolve_figure_path(fname)
    rendered = render_diagram(valid_spec, target_path)
    if not rendered or not Path(rendered).exists():
        raise HTTPException(status_code=500, detail="Diagram rendering failed")

    paper_dict = record["paper"]
    paper_dict["diagram_spec"] = valid_spec
    record["diagram_spec"] = valid_spec

    cur_figs = list(
        paper_dict.get("figures")
        or ([paper_dict["figure"]] if paper_dict.get("figure") else [])
    )
    replaced = False
    new_figs: List[Dict[str, Any]] = []
    for fg in cur_figs:
        if fg.get("is_diagram") and not replaced:
            fg_copy = dict(fg)
            fg_copy["caption"] = valid_spec["caption"]
            fg_copy["image_path"] = str(target_path)
            fg_copy["url"] = f"/figures/{fname}"
            new_figs.append(fg_copy)
            replaced = True
        else:
            new_figs.append(fg)

    if not replaced:
        new_figs.insert(
            0,
            FigureItem(
                id="fig1",
                caption=valid_spec["caption"],
                image_path=str(target_path),
                url=f"/figures/{fname}",
                section_name="III. Methodology",
                figure_number=1,
                is_diagram=True,
            ).model_dump(),
        )

    sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    new_abs, new_secs, numbered_figs = renumber_figures_and_text(
        paper_dict.get("abstract", ""), sections, new_figs
    )
    paper_dict["figures"] = numbered_figs
    paper_dict["figure"] = numbered_figs[0] if numbered_figs else None

    refs = [PaperReference(**r) for r in paper_dict.get("references", [])]
    writer_out = WriterOutput(abstract=new_abs, index_terms=paper_dict.get("index_terms", []), sections=new_secs)
    updated_paper = await _rebuild_exports_and_review(
        record, writer_out, LiteratureOutput(papers=refs, query_used=[])
    )
    return GeneratedPaperResponse(**updated_paper)


@router.post("/{paper_id}/diagram/upload", response_model=GeneratedPaperResponse)
async def upload_custom_diagram(
    paper_id: str,
    file: UploadFile = File(...),
    caption: str = Form("System architecture diagram"),
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    """Replace the generated system diagram with a user-uploaded PNG/JPG image."""
    record = await get_paper_record(paper_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(record, caller[0])

    raw_bytes = await file.read()
    try:
        saved_path, fname = validate_and_store_image(raw_bytes, file.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    paper_dict = record["paper"]
    cur_figs = list(
        paper_dict.get("figures")
        or ([paper_dict["figure"]] if paper_dict.get("figure") else [])
    )
    clean_cap = caption.strip() or "System architecture diagram"
    replaced = False
    new_figs: List[Dict[str, Any]] = []
    for fg in cur_figs:
        if fg.get("is_diagram") and not replaced:
            fg_copy = dict(fg)
            fg_copy["caption"] = clean_cap
            fg_copy["image_path"] = str(saved_path)
            fg_copy["url"] = f"/figures/{fname}"
            new_figs.append(fg_copy)
            replaced = True
        else:
            new_figs.append(fg)

    if not replaced:
        new_figs.insert(
            0,
            FigureItem(
                id="fig1",
                caption=clean_cap,
                image_path=str(saved_path),
                url=f"/figures/{fname}",
                section_name="III. Methodology",
                figure_number=1,
                is_diagram=True,
            ).model_dump(),
        )

    sections = [DraftSection(**s) for s in paper_dict.get("sections", [])]
    new_abs, new_secs, numbered_figs = renumber_figures_and_text(
        paper_dict.get("abstract", ""), sections, new_figs
    )
    paper_dict["figures"] = numbered_figs
    paper_dict["figure"] = numbered_figs[0] if numbered_figs else None

    refs = [PaperReference(**r) for r in paper_dict.get("references", [])]
    writer_out = WriterOutput(abstract=new_abs, index_terms=paper_dict.get("index_terms", []), sections=new_secs)
    updated_paper = await _rebuild_exports_and_review(
        record, writer_out, LiteratureOutput(papers=refs, query_used=[])
    )
    return GeneratedPaperResponse(**updated_paper)


# ── Single paper & Delete ─────────────────────────────────────────────────────
# NOTE: Wildcard routes /{paper_id} come LAST so they don't shadow /download/...

@router.get("/{paper_id}")
async def get_single_paper(
    paper_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    doc = await get_paper(paper_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    _enforce_paper_ownership(doc, caller[0])
    return doc


@router.delete("/{paper_id}")
async def delete_paper_record(
    paper_id: str,
    caller: Tuple[Optional[str], bool] = Depends(resolve_caller_identity),
):
    doc = await get_paper(paper_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Paper not found or DB unavailable")
    _enforce_paper_ownership(doc, caller[0])
    ok = await delete_paper(paper_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Paper not found or DB unavailable")
    return {"message": "Deleted", "paper_id": paper_id}
