"""
Sequential Live End-to-End Pipeline Evaluation Script
──────────────────────────────────────────────────────
Runs domain fixtures sequentially with configurable pauses, capturing:
  - completed vs clear STAGE_ERROR (classified as quota/rate limit vs code error)
  - LLM provider serving each stage (planning, writing, diagram)
  - Abstract word count (150-250 target), Reviewer result & grouped warnings
  - Every high_overlap similarity flag + matched reference abstract snippet
  - Exported pdf_method / pdf_fallback_reason and zero 'Generation Error' check
  - Real unzipped `pdflatex -> bibtex -> pdflatex -> pdflatex` compile test

Writes gitignored `live_eval_results.json` at repository root.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import docx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.agents.diagram_agent import DiagramAgent
from app.agents.formatter_agent import find_pdflatex
from app.agents.llm_client import get_last_served_provider
from app.agents.planner_agent import PlannerAgent
from app.agents.writer_agent import WriterAgent
from app.orchestrator.pipeline import run_pipeline
from app.schemas.paper import ResearchPaperInput

SAMPLES_DIR = ROOT / "tests" / "domain_samples"
OUT_JSON = ROOT / "live_eval_results.json"

DEFAULT_RUN_PLAN = [
    ("03_iot", 1),
    ("03_iot", 2),
    ("05_power_systems", 1),
    ("05_power_systems", 2),
    ("10_education", 1),
    ("10_education", 2),
    ("09_cybersecurity", 1),
    ("09_cybersecurity", 2),
    ("09_cybersecurity", 3),
    ("08_robotics", 1),
    ("08_robotics", 2),
    ("11_embedded_systems", 1),
    ("11_embedded_systems", 2),
]

PLACEHOLDER_RE = re.compile(r"\[TO BE FILLED:[^\]]*\]")


def _classify_error(msg: str) -> str:
    low = (msg or "").lower()
    if any(tok in low for tok in ("429", "rate limit", "quota", "resource_exhausted", "413", "payload too large", "timeout")):
        return "quota/rate limit"
    return "code error"


def _compile_exported_zip(zip_path: Path) -> Dict[str, Any]:
    pdflatex_bin, bibtex_bin = find_pdflatex()
    if not pdflatex_bin or not zip_path.exists():
        return {"attempted": False, "pdflatex_bin": pdflatex_bin}
    work = zip_path.parent / "_zip_compile_verify"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        tex = next(work.glob("*.tex"))
        flags = ["--enable-installer", "-interaction=nonstopmode", "-halt-on-error", tex.name] if "miktex" in pdflatex_bin.lower() else ["-interaction=nonstopmode", "-halt-on-error", tex.name]
        steps: List[Dict[str, Any]] = []
        last_warns: List[str] = []
        last_errs: List[str] = []
        for name, cmd in [
            ("pdflatex_1", [pdflatex_bin, *flags]),
            ("bibtex", [bibtex_bin or "bibtex", tex.stem]),
            ("pdflatex_2", [pdflatex_bin, *flags]),
            ("pdflatex_3", [pdflatex_bin, *flags]),
        ]:
            proc = subprocess.run(cmd, cwd=str(work), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
            steps.append({"step": name, "returncode": proc.returncode})
            if name == "pdflatex_3":
                last_warns = [ln.strip() for ln in proc.stdout.splitlines() if "Warning" in ln][:15]
                last_errs = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("!")][:10]
        pdf_out = work / f"{tex.stem}.pdf"
        return {
            "attempted": True,
            "pdflatex_bin": pdflatex_bin,
            "steps": steps,
            "pdf_created": pdf_out.exists() and pdf_out.stat().st_size > 0,
            "pdf_size_bytes": pdf_out.stat().st_size if pdf_out.exists() else 0,
            "latex_errors": last_errs,
            "latex_warnings": last_warns,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


async def run_one(domain_name: str, run_index: int, timeout_sec: int = 300) -> Dict[str, Any]:
    sample = json.loads((SAMPLES_DIR / f"{domain_name}.json").read_text(encoding="utf-8"))
    inp = ResearchPaperInput(**sample["input"])
    assert inp.results is None

    stage_providers: Dict[str, str] = {}
    writer_parse_flags: List[bool] = []
    orig_plan_run = PlannerAgent.run
    orig_writer_run = WriterAgent.run
    orig_diag_run = DiagramAgent.run

    async def tracked_plan(self, *a, **kw):
        try:
            return await orig_plan_run(self, *a, **kw)
        finally:
            stage_providers["planning"] = get_last_served_provider() or "unknown"

    async def tracked_writer(self, *a, **kw):
        try:
            return await orig_writer_run(self, *a, **kw)
        finally:
            writer_parse_flags.append(bool(getattr(self, "initial_json_parse_failed", False)))
            stage_providers["writing"] = get_last_served_provider() or "unknown"

    async def tracked_diag(self, *a, **kw):
        try:
            return await orig_diag_run(self, *a, **kw)
        finally:
            stage_providers["diagram"] = get_last_served_provider() or "unknown"

    t0 = time.perf_counter()
    done_payload: Dict[str, Any] = {}
    err_msg = None

    print(f"\n=== [{domain_name} #{run_index}] Starting ===", flush=True)
    PlannerAgent.run = tracked_plan  # type: ignore[method-assign]
    WriterAgent.run = tracked_writer  # type: ignore[method-assign]
    DiagramAgent.run = tracked_diag  # type: ignore[method-assign]
    try:
        async def _drive() -> None:
            nonlocal done_payload, err_msg
            async for ev in run_pipeline(inp):
                st = ev.get("stage", "?")
                status = ev.get("status", "?")
                elapsed = round(time.perf_counter() - t0, 2)
                if status == "completed" and st == "done" and isinstance(ev.get("data"), dict):
                    done_payload = ev["data"]
                elif status == "error":
                    err_msg = str((ev.get("data") or {}).get("message") or "unknown error")
                    print(f"  [{elapsed:6.2f}s] ERROR -> {err_msg}", flush=True)

        try:
            await asyncio.wait_for(_drive(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            err_msg = f"Timed out after {timeout_sec}s"
    finally:
        PlannerAgent.run = orig_plan_run  # type: ignore[method-assign]
        WriterAgent.run = orig_writer_run  # type: ignore[method-assign]
        DiagramAgent.run = orig_diag_run  # type: ignore[method-assign]

    total_s = round(time.perf_counter() - t0, 2)
    if err_msg or not done_payload:
        return {
            "sample": domain_name,
            "run_index": run_index,
            "domain": sample["domain"],
            "status": "error",
            "error": err_msg or "No final done payload",
            "error_classification": _classify_error(err_msg or ""),
            "total_seconds": total_s,
            "stage_providers": stage_providers,
            "writer_initial_json_parse_failed": bool(writer_parse_flags and any(writer_parse_flags)),
            "has_generation_error_section": False,
        }

    paper_id = done_payload.get("paper_id")
    sections = done_payload.get("sections", [])
    abstract_text = done_payload.get("abstract", "") or ""
    gen_err_in_sections = any("generation error" in s["section_name"].lower() for s in sections)
    gen_err_in_exports = False
    out_dir = ROOT / "outputs" / str(paper_id)
    if paper_id and out_dir.exists():
        for ext in (".tex", ".md"):
            p = out_dir / f"{paper_id}{ext}"
            if p.exists() and "Generation Error" in p.read_text(encoding="utf-8", errors="ignore"):
                gen_err_in_exports = True
        dp = out_dir / f"{paper_id}.docx"
        if dp.exists() and any("Generation Error" in p.text for p in docx.Document(str(dp)).paragraphs):
            gen_err_in_exports = True

    refs_by_num = {r["ref_number"]: r for r in done_payload.get("references", [])}
    sim = done_payload.get("similarity_report") or {}
    flagged_details = []
    for f in sim.get("flagged_sentences", []):
        r_obj = refs_by_num.get(f.get("matched_ref_number") or -1, {})
        flagged_details.append({
            "section_name": f.get("section_name"),
            "sentence": f.get("sentence"),
            "matched_ngrams": f.get("matched_ngrams"),
            "ngram_overlap": f.get("ngram_overlap"),
            "semantic_score": f.get("semantic_score"),
            "reason": f.get("reason"),
            "matched_ref_number": f.get("matched_ref_number"),
            "matched_ref_title": f.get("matched_ref_title"),
            "matched_ref_abstract": (r_obj.get("abstract") or "")[:240],
        })

    rev = done_payload.get("reviewer_report") or {}
    print(
        f"  [{total_s:6.2f}s] COMPLETED | abs={len(abstract_text.split())}w | "
        f"rev_passed={rev.get('passed')} | pdf={done_payload.get('pdf_method')} | "
        f"sim_flagged={sim.get('total_flagged')} | providers={stage_providers}",
        flush=True,
    )
    return {
        "sample": domain_name,
        "run_index": run_index,
        "domain": sample["domain"],
        "status": "completed",
        "paper_id": paper_id,
        "total_seconds": total_s,
        "stage_providers": stage_providers,
        "writer_initial_json_parse_failed": bool(writer_parse_flags and any(writer_parse_flags)),
        "has_generation_error_section": gen_err_in_sections or gen_err_in_exports,
        "sections_produced": [s["section_name"] for s in sections],
        "abstract_word_count": len(abstract_text.split()),
        "placeholders_count": len(PLACEHOLDER_RE.findall(abstract_text + " " + " ".join(s["content"] for s in sections))),
        "pdf_method": done_payload.get("pdf_method"),
        "pdf_fallback_reason": done_payload.get("pdf_fallback_reason"),
        "reviewer": {
            "passed": rev.get("passed"),
            "warnings": rev.get("warnings", []),
        },
        "similarity": {
            "method_used": sim.get("method_used"),
            "total_flagged": sim.get("total_flagged"),
            "total_similar_topic": sim.get("total_similar_topic"),
            "flagged_details": flagged_details,
        },
    }


async def main() -> None:
    runs: List[Dict[str, Any]] = []
    zip_compile_result: Dict[str, Any] = {}
    for idx, (domain_name, run_idx) in enumerate(DEFAULT_RUN_PLAN):
        if idx > 0:
            await asyncio.sleep(10.0)
        res = await run_one(domain_name, run_idx, timeout_sec=300)
        if res["status"] == "completed" and not zip_compile_result:
            pid = res["paper_id"]
            zip_compile_result = _compile_exported_zip(ROOT / "outputs" / pid / f"{pid}.zip")
            zip_compile_result["source_paper_id"] = pid
            zip_compile_result["source_sample"] = f"{domain_name} #{run_idx}"
        runs.append(res)
        summary = {
            "total_runs": len(runs),
            "completed_count": sum(1 for r in runs if r["status"] == "completed"),
            "error_count": sum(1 for r in runs if r["status"] == "error"),
            "any_generation_error_exported": any(r.get("has_generation_error_section") for r in runs),
            "zip_compile_verification": zip_compile_result,
            "runs": runs,
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LIVE EVAL COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
