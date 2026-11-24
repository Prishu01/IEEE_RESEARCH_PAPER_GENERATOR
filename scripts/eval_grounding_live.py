"""
Live Multi-Domain Pipeline Grounding Evaluator
──────────────────────────────────────────────
Runs the live pipeline (with real Literature APIs and real LLM calls) across a
selected list of domains under a strict per-domain wall-clock timeout, logging
per-stage timestamps, Reviewer results, surviving concrete specifics, and real
before/after grounding rewrites from WriterAgent.

Usage:
  .\.venv\Scripts\python.exe scripts/eval_grounding_live.py --domains 03_iot,05_power_systems,06_biomedical,07_finance --timeout 300
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.grounding import (
    build_sentence_citation_allowlist,
    build_user_allowlist,
    extract_concrete_specifics,
    is_token_grounded,
    split_sentences,
)
from app.agents.writer_agent import WriterAgent
from app.orchestrator.pipeline import run_pipeline
from app.schemas.paper import LiteratureOutput, PaperReference, ResearchPaperInput, WriterOutput

SAMPLES_DIR = ROOT / "tests" / "domain_samples"

# Per-run collector populated by temporary WriterAgent instrumentation
_CAPTURED_CHANGES: List[Tuple[str, str]] = []
_ORIGINAL_ENFORCE = WriterAgent._enforce_grounding


def _instrumented_enforce(self, writer_output, input_data, literature=None):
    result = _ORIGINAL_ENFORCE(self, writer_output, input_data, literature=literature)
    _CAPTURED_CHANGES.extend(getattr(self, "last_grounding_changes", []))
    return result


def _find_sample_file(domain_arg: str) -> Path:
    exact = SAMPLES_DIR / f"{domain_arg}.json"
    if exact.exists():
        return exact
    matches = sorted(SAMPLES_DIR.glob(f"*{domain_arg}*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No sample JSON matching '{domain_arg}' in {SAMPLES_DIR}")


def _extract_surviving_non_user_specifics(
    draft_dict: Dict[str, Any],
    input_data: ResearchPaperInput,
    refs: List[PaperReference],
) -> List[Dict[str, str]]:
    """
    Scan final Abstract and sections for all concrete specifics that are NOT in
    the user's input allow-list, recording whether backed by a [n] citation.
    """
    allowed_norm, allowed_compact = build_user_allowlist(input_data)
    lit = LiteratureOutput(papers=refs, query_used=[])
    findings: List[Dict[str, str]] = []

    blocks = [("Abstract", draft_dict.get("abstract", ""))] + [
        (s["section_name"], s["content"]) for s in draft_dict.get("sections", [])
    ]
    for sec_name, text in blocks:
        for sent in split_sentences(text):
            cited_norm, cited_compact = build_sentence_citation_allowlist(sent, lit)
            for item in extract_concrete_specifics(sent):
                in_user = is_token_grounded(item.text, allowed_norm, allowed_compact)
                if in_user:
                    continue
                in_citation = bool(cited_norm) and is_token_grounded(item.text, cited_norm, cited_compact)
                findings.append({
                    "token": item.text,
                    "category": item.category,
                    "section": sec_name,
                    "backed_by_citation": "yes" if in_citation else "no",
                    "sentence": sent,
                })
    return findings


async def run_one_domain(sample_path: Path, timeout_sec: int) -> Dict[str, Any]:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    domain = sample["domain"]
    inp = ResearchPaperInput(**sample["input"])

    _CAPTURED_CHANGES.clear()
    WriterAgent._enforce_grounding = _instrumented_enforce  # type: ignore[method-assign]

    stage_times: Dict[str, float] = {}
    stage_starts: Dict[str, float] = {}
    done_payload: Dict[str, Any] = {}
    error_msg: str | None = None
    t0 = time.perf_counter()

    print(f"\n=== [{sample_path.stem}] Starting live run (timeout={timeout_sec}s) ===", flush=True)

    async def _drive() -> None:
        nonlocal done_payload, error_msg
        async for ev in run_pipeline(inp):
            st = ev.get("stage", "?")
            status = ev.get("status", "?")
            now = time.perf_counter()
            if status == "started":
                stage_starts[st] = now
                print(f"  [{now - t0:6.1f}s] {st}: started", flush=True)
            elif status == "completed":
                dt = now - stage_starts.get(st, now)
                if st != "done":
                    stage_times[st] = round(dt, 2)
                print(f"  [{now - t0:6.1f}s] {st}: completed ({dt:.1f}s)", flush=True)
                if st == "done" and isinstance(ev.get("data"), dict):
                    done_payload = ev["data"]
            elif status == "error":
                error_msg = str((ev.get("data") or {}).get("message") or "unknown pipeline error")
                print(f"  [{now - t0:6.1f}s] {st}: ERROR -> {error_msg}", flush=True)

    try:
        await asyncio.wait_for(_drive(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        error_msg = f"Timed out after {timeout_sec}s"
        print(f"  [{time.perf_counter() - t0:6.1f}s] TIMEOUT after {timeout_sec}s", flush=True)
    finally:
        WriterAgent._enforce_grounding = _ORIGINAL_ENFORCE  # type: ignore[method-assign]

    total_sec = round(time.perf_counter() - t0, 2)

    if error_msg or not done_payload:
        return {
            "sample": sample_path.stem,
            "domain": domain,
            "status": "error",
            "error": error_msg or "No final response payload",
            "total_seconds": total_sec,
            "stage_times": stage_times,
            "before_after_examples": list(_CAPTURED_CHANGES[:6]),
        }

    refs = [PaperReference(**r) for r in done_payload.get("references", [])]
    surviving = _extract_surviving_non_user_specifics(done_payload, inp, refs)
    combined_text = (done_payload.get("abstract", "") + " " + " ".join(s["content"] for s in done_payload.get("sections", [])))
    preserved_ok = [tok for tok in sample.get("must_preserve", []) if tok in combined_text]

    rev = done_payload.get("reviewer_report", {})
    warnings = rev.get("warnings", [])

    return {
        "sample": sample_path.stem,
        "domain": domain,
        "status": "completed",
        "paper_id": done_payload.get("paper_id"),
        "total_seconds": total_sec,
        "stage_times": stage_times,
        "sections_count": len(done_payload.get("sections", [])),
        "references_count": len(refs),
        "reviewer_passed": rev.get("passed"),
        "reviewer_errors": [w["message"] for w in warnings if w.get("severity") == "error"],
        "reviewer_warnings": [w["message"] for w in warnings if w.get("severity") == "warning"],
        "must_preserve": f"{len(preserved_ok)}/{len(sample.get('must_preserve', []))}",
        "missing_preserve": [t for t in sample.get("must_preserve", []) if t not in combined_text],
        "non_user_specifics": surviving,
        "before_after_examples": list(_CAPTURED_CHANGES),
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run live grounding evaluation on selected domains.")
    parser.add_argument(
        "--domains",
        default="03_iot,05_power_systems,06_biomedical,07_finance",
        help="Comma-separated domain sample names or prefixes.",
    )
    parser.add_argument("--timeout", type=int, default=300, help="Per-domain timeout in seconds (default: 300).")
    parser.add_argument("--out", default="", help="Optional path to save full JSON report.")
    args = parser.parse_args()

    domain_args = [d.strip() for d in args.domains.split(",") if d.strip()]
    sample_paths = [_find_sample_file(d) for d in domain_args]

    reports = []
    for sp in sample_paths:
        rep = await run_one_domain(sp, args.timeout)
        reports.append(rep)

    print("\n================ LIVE GROUNDING SUMMARY ================")
    for rep in reports:
        print(
            f"- {rep['sample']} ({rep['domain']}): status={rep['status']} | total={rep['total_seconds']}s | "
            f"stages={rep['stage_times']}"
        )
        if rep["status"] == "completed":
            non_cited = [f for f in rep["non_user_specifics"] if f["backed_by_citation"] == "no"]
            cited = [f for f in rep["non_user_specifics"] if f["backed_by_citation"] == "yes"]
            print(
                f"  paper_id={rep['paper_id']} | sections={rep['sections_count']} | refs={rep['references_count']} | "
                f"reviewer_passed={rep['reviewer_passed']} | preserved={rep['must_preserve']} | "
                f"non_user_specifics={len(rep['non_user_specifics'])} (cited={len(cited)}, uncited={len(non_cited)})"
            )
            if rep["reviewer_errors"]:
                print(f"  reviewer_errors={rep['reviewer_errors']}")
            for item in rep["non_user_specifics"]:
                print(
                    f"    * [{item['category']}] '{item['token']}' (cited={item['backed_by_citation']}) in {item['section']}: {item['sentence']}"
                )
            for idx, (bef, aft) in enumerate(rep["before_after_examples"][:4], 1):
                print(f"  rewrite[{idx}] BEFORE: {bef}")
                print(f"  rewrite[{idx}] AFTER : {aft}")
        else:
            print(f"  ERROR: {rep.get('error')}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
