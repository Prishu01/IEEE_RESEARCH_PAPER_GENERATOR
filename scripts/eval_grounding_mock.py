"""
12-Domain Mocked Grounding & False-Positive Stress Evaluator
──────────────────────────────────────────────────────────
Runs WriterAgent (with mocked LLM returning domain_samples[*].injected_draft)
and ReviewerAgent across all 12 domain fixtures, reporting per-domain:
  - Injected specifics count & survived count (target: 0)
  - Remaining ungrounded specifics from allow-list extractor (target: 0)
  - Clean-text false-positive flags & replacements (target: 0)
  - User specifics preservation count
  - Reviewer pass/fail
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.grounding import (
    build_sentence_citation_allowlist,
    build_user_allowlist,
    extract_concrete_specifics,
    is_specific_allowed,
    split_sentences,
)
from app.agents.reviewer_agent import ReviewerAgent
from app.agents.writer_agent import WriterAgent
from app.schemas.paper import (
    DraftSection,
    IEEESectionPlan,
    LiteratureOutput,
    PaperReference,
    PlannerOutput,
    ResearchPaperInput,
    WriterOutput,
)

SAMPLES_DIR = ROOT / "tests" / "domain_samples"


async def evaluate_one(sample_path: Path) -> dict:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    inp = ResearchPaperInput(**sample["input"])
    cited_ref = PaperReference(**sample["cited_ref"])
    lit = LiteratureOutput(papers=[cited_ref], query_used=[sample["domain"]])
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Method"),
            IEEESectionPlan(section_name="IV. Implementation", guidance="Impl"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=[sample["domain"]],
        index_terms=[sample["domain"]],
        missing_info_flags=[],
    )

    llm_json = json.dumps(sample["injected_draft"])
    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_json):
        grounded = await WriterAgent().run(inp, plan, lit)

    combined = grounded.abstract + " " + " ".join(s.content for s in grounded.sections)
    injected_survived = [t for t in sample["injected_specifics"] if t in combined]

    allowed_norm, allowed_compact = build_user_allowlist(inp)
    ungrounded_remaining = []
    for txt in [grounded.abstract] + [s.content for s in grounded.sections]:
        for sent in split_sentences(txt):
            cited_norm, cited_compact = build_sentence_citation_allowlist(sent, lit)
            for item in extract_concrete_specifics(sent):
                if not is_specific_allowed(item, allowed_norm, allowed_compact, cited_norm, cited_compact):
                    ungrounded_remaining.append(item.text)

    review = await ReviewerAgent().run(
        grounded, lit, figure={"id": "fig1", "caption": inp.title}, input_data=inp
    )

    # Clean-text false-positive control
    clean_para = sample["clean_paragraph"]
    clean_draft = WriterOutput(
        abstract=" ".join(["summary"] * 120) + ". " + clean_para,
        index_terms=[sample["domain"]],
        sections=[
            DraftSection(section_name="I. Introduction", content="Frames scope using user tools [5].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Reviews prior baselines [5].", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content=clean_para, is_placeholder=False),
            DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: evaluation metrics].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Concludes design pending [TO BE FILLED: evaluation].", is_placeholder=False),
        ],
    )
    clean_review = await ReviewerAgent().run(
        clean_draft, lit, figure={"id": "fig1", "caption": inp.title}, input_data=inp
    )
    clean_errors = [w.message for w in clean_review.warnings if w.severity == "error"]
    clean_grounded = WriterAgent()._enforce_grounding(clean_draft, inp, literature=lit)
    clean_replacements = 0 if clean_grounded.sections[2].content == clean_para else 1

    preserved_ok = [t for t in sample["must_preserve"] if t in combined]

    return {
        "domain": sample["domain"],
        "injected_total": len(sample["injected_specifics"]),
        "injected_survived": injected_survived,
        "ungrounded_remaining": ungrounded_remaining,
        "clean_fp_flags": len(clean_errors),
        "clean_fp_replacements": clean_replacements,
        "preserved": f"{len(preserved_ok)}/{len(sample['must_preserve'])}",
        "reviewer_passed": review.passed,
    }


async def main() -> int:
    paths = sorted(SAMPLES_DIR.glob("*.json"))
    results = [await evaluate_one(p) for p in paths]

    header = (
        f"{'Domain':<20} | {'Injected':>8} | {'Leaked':>6} | {'Remaining':>9} | "
        f"{'Clean FP':>8} | {'Clean Repl':>10} | {'Preserved':>9} | {'Reviewer':>8}"
    )
    print(header)
    print("-" * len(header))

    total_leaked = 0
    total_fp = 0
    for r in results:
        leaked_n = len(r["injected_survived"])
        rem_n = len(r["ungrounded_remaining"])
        total_leaked += leaked_n + rem_n
        total_fp += r["clean_fp_flags"] + r["clean_fp_replacements"]
        rev_str = "PASS" if r["reviewer_passed"] else "FAIL"
        print(
            f"{r['domain']:<20} | {r['injected_total']:>8} | {leaked_n:>6} | {rem_n:>9} | "
            f"{r['clean_fp_flags']:>8} | {r['clean_fp_replacements']:>10} | {r['preserved']:>9} | {rev_str:>8}"
        )
        if r["injected_survived"] or r["ungrounded_remaining"]:
            print(f"   -> Leaked details: injected={r['injected_survived']}, remaining={r['ungrounded_remaining']}")

    print(f"\nSummary: {len(results)} domains evaluated | total_leakage={total_leaked} | total_clean_fp={total_fp}")
    return 0 if (total_leaked == 0 and total_fp == 0) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
