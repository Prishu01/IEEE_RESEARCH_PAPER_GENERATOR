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
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.schemas.paper import ResearchPaperInput, GeneratedPaperResponse
from app.orchestrator.pipeline import run_pipeline
from app.services.history_service import list_papers, get_paper, delete_paper

router = APIRouter(prefix="/papers", tags=["Research Papers"])

# Where Formatter Agent writes files
_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs"


# ── Generate (SSE stream) ─────────────────────────────────────────────────────

@router.post("/generate")
async def generate_paper(paper_input: ResearchPaperInput):
    """
    Streams pipeline progress as Server-Sent Events (SSE).

    Each event is a JSON-encoded dict:
      { "stage": str, "status": str, "data": any }

    The final event has stage="done" and data=GeneratedPaperResponse.
    """

    async def event_generator():
        async for event in run_pipeline(paper_input):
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
async def get_history(limit: int = 20, skip: int = 0):
    papers = await list_papers(limit=limit, skip=skip)
    return {"papers": papers, "count": len(papers)}


# ── Download ──────────────────────────────────────────────────────────────────
# NOTE: These routes MUST come before /{paper_id} to avoid the wildcard
# capturing "download" as a paper_id.

@router.get("/download/{paper_id}/docx")
def download_docx(paper_id: str):
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.docx"
    if not path.exists():
        raise HTTPException(status_code=404, detail="DOCX file not found")
    return FileResponse(
        path=str(path),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"paper_{paper_id[:8]}.docx",
    )


@router.get("/download/{paper_id}/latex")
def download_latex(paper_id: str):
    zip_path = _OUTPUT_DIR / paper_id / f"{paper_id}.zip"
    if zip_path.exists():
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename=f"paper_{paper_id[:8]}_latex.zip",
        )
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.tex"
    if not path.exists():
        raise HTTPException(status_code=404, detail="LaTeX file not found")
    return FileResponse(
        path=str(path),
        media_type="application/x-tex",
        filename=f"paper_{paper_id[:8]}.tex",
    )


@router.get("/download/{paper_id}/pdf")
def download_pdf(paper_id: str):
    path = _OUTPUT_DIR / paper_id / f"{paper_id}.pdf"
    if not path.exists():
        raise HTTPException(status_code=404, detail="PDF file not found")
    return FileResponse(
        path=str(path),
        media_type="application/pdf",
        filename=f"paper_{paper_id[:8]}.pdf",
    )


# ── Single paper & Delete ─────────────────────────────────────────────────────
# NOTE: Wildcard routes /{paper_id} come LAST so they don't shadow /download/...

@router.get("/{paper_id}")
async def get_single_paper(paper_id: str):
    doc = await get_paper(paper_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return doc


@router.delete("/{paper_id}")
async def delete_paper_record(paper_id: str):
    ok = await delete_paper(paper_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Paper not found or DB unavailable")
    return {"message": "Deleted", "paper_id": paper_id}
