"""
Domain-Independent Grounding Test Suite (12 Domains)
────────────────────────────────────────────────────
Parameterized over tests/domain_samples/*.json to verify:
  1. FactSheet extraction captures user technologies, dataset, and metrics.
  2. Mocked adversarial LLM specifics are stripped across all 12 domains (target: 0 leakage).
  3. Clean hand-written paragraphs trigger ZERO Reviewer errors and ZERO replacements.
  4. Rich user specifics (3-5 technologies, dataset name, stated metric) survive untouched.
  5. Grounded output remains grammatical with no empty or conjunction-dangling sentences.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

from app.agents.grounding import (
    build_sentence_citation_allowlist,
    build_user_allowlist,
    extract_concrete_specifics,
    extract_fact_sheet,
    format_fact_sheet_for_prompt,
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

SAMPLES_DIR = Path(__file__).resolve().parent / "domain_samples"
SAMPLE_PATHS = sorted(SAMPLES_DIR.glob("*.json"))


def _load_sample(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_models(sample: Dict[str, Any]):
    inp = ResearchPaperInput(**sample["input"])
    cited_ref = PaperReference(**sample["cited_ref"])
    lit = LiteratureOutput(
        papers=[cited_ref],
        query_used=[sample["domain"]],
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Problem and scope"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Literature review"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Method and Fig. 1"),
            IEEESectionPlan(section_name="IV. Implementation", guidance="Tools from user input"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Placeholders when blank", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Summary and pending evaluation"),
        ],
        search_queries=[sample["domain"]],
        index_terms=[sample["domain"], "IEEE"],
        missing_info_flags=[],
    )
    return inp, lit, plan


def _find_remaining_ungrounded(
    draft: WriterOutput,
    inp: ResearchPaperInput,
    lit: LiteratureOutput,
) -> List[str]:
    allowed_norm, allowed_compact = build_user_allowlist(inp)
    leaks: List[str] = []
    for text in [draft.abstract] + [s.content for s in draft.sections]:
        for sent in split_sentences(text):
            cited_norm, cited_compact = build_sentence_citation_allowlist(sent, lit)
            for item in extract_concrete_specifics(sent):
                if not is_specific_allowed(item, allowed_norm, allowed_compact, cited_norm, cited_compact):
                    leaks.append(item.text)
    return leaks


@pytest.mark.parametrize("sample_path", SAMPLE_PATHS, ids=[p.stem for p in SAMPLE_PATHS])
def test_domain_fact_sheet_captures_user_facts(sample_path: Path):
    """FactSheet accurately inventories technologies, dataset, blank Results, and prompt boundary."""
    sample = _load_sample(sample_path)
    inp, lit, plan = _build_models(sample)
    writer = WriterAgent()

    fs = extract_fact_sheet(inp)
    assert fs.technologies == sample["input"]["technologies"]
    assert fs.dataset == sample["input"]["dataset"]
    assert fs.has_results is False

    prompt = writer._build_prompt(inp, plan, lit)
    formatted = format_fact_sheet_for_prompt(fs)
    assert "=== APPROVED FACT SHEET" in prompt
    for tech in inp.technologies:
        assert tech in formatted
    if inp.dataset:
        assert inp.dataset in formatted


@pytest.mark.parametrize("sample_path", SAMPLE_PATHS, ids=[p.stem for p in SAMPLE_PATHS])
def test_domain_mocked_grounding_zero_leakage(sample_path: Path):
    """Injected domain specifics are stripped to 0 leakage, Reviewer passes, and text stays readable."""
    sample = _load_sample(sample_path)
    inp, lit, plan = _build_models(sample)
    injected_payload = dict(sample["injected_draft"])
    injected_payload["abstract"] = (" ".join(["context"] * 135) + ". " + injected_payload.get("abstract", "")).strip()
    llm_json = json.dumps(injected_payload)

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_json):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)

    # 1. None of the explicitly injected fake specifics may survive
    survived_injected = [tok for tok in sample["injected_specifics"] if tok in combined]
    assert not survived_injected, f"{sample['domain']} leaked injected specifics: {survived_injected}"

    # 2. Primary allow-list extractor must find ZERO remaining ungrounded specifics
    remaining = _find_remaining_ungrounded(out, inp, lit)
    assert not remaining, f"{sample['domain']} remaining ungrounded specifics: {remaining}"

    # 3. ReviewerAgent must pass on the grounded output
    review = asyncio.run(
        ReviewerAgent().run(out, lit, figure={"id": "fig1", "caption": inp.title}, input_data=inp)
    )
    errors = [w.message for w in review.warnings if w.severity == "error"]
    assert review.passed is True, f"{sample['domain']} Reviewer failed: {errors}"

    # 4. Readability: no empty section and no dangling conjunction or comma-led sentence
    for sec in out.sections:
        assert sec.content.strip(), f"{sample['domain']} empty section: {sec.section_name}"
        for sent in split_sentences(sec.content):
            assert not re.match(r"^(?:,|And,|But,|Or,|Yet,|So,)\s*", sent), (
                f"{sample['domain']} dangling sentence start: {sent}"
            )


@pytest.mark.parametrize("sample_path", SAMPLE_PATHS, ids=[p.stem for p in SAMPLE_PATHS])
def test_domain_clean_text_zero_false_positives(sample_path: Path):
    """Hand-written clean paragraph using user facts + generic terms + [5] citation produces 0 flags and 0 replacements."""
    sample = _load_sample(sample_path)
    inp, lit, _plan = _build_models(sample)
    clean_para = sample["clean_paragraph"]

    draft = WriterOutput(
        abstract=" ".join(["summary"] * 120) + ". " + clean_para,
        index_terms=[sample["domain"]],
        sections=[
            DraftSection(section_name="I. Introduction", content="Addresses core workflow gaps using user methods [5].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Related methods were examined in prior literature [5].", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content=clean_para, is_placeholder=False),
            DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: evaluation metrics].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Concludes architectural design pending [TO BE FILLED: evaluation].", is_placeholder=False),
        ],
    )

    # 1. Zero ungrounded specifics extracted from clean_para
    allowed_norm, allowed_compact = build_user_allowlist(inp)
    fp_tokens: List[str] = []
    for sent in split_sentences(clean_para):
        cited_norm, cited_compact = build_sentence_citation_allowlist(sent, lit)
        for item in extract_concrete_specifics(sent):
            if not is_specific_allowed(item, allowed_norm, allowed_compact, cited_norm, cited_compact):
                fp_tokens.append(item.text)
    assert not fp_tokens, f"{sample['domain']} clean_paragraph extractor false positives: {fp_tokens}"

    # 2. Zero Reviewer errors
    review = asyncio.run(
        ReviewerAgent().run(draft, lit, figure={"id": "fig1", "caption": inp.title}, input_data=inp)
    )
    errors = [w.message for w in review.warnings if w.severity == "error"]
    assert not errors, f"{sample['domain']} clean_paragraph Reviewer false positives: {errors}"

    # 3. Zero Writer replacements on clean_para
    writer = WriterAgent()
    grounded = writer._enforce_grounding(draft, inp, literature=lit)
    assert grounded.sections[2].content == clean_para, (
        f"{sample['domain']} clean_paragraph modified:\nBEFORE: {clean_para}\nAFTER:  {grounded.sections[2].content}"
    )


@pytest.mark.parametrize("sample_path", SAMPLE_PATHS, ids=[p.stem for p in SAMPLE_PATHS])
def test_domain_user_must_preserve_untouched(sample_path: Path):
    """All user-specified technologies, dataset names, and stated metrics survive Writer grounding untouched."""
    sample = _load_sample(sample_path)
    inp, lit, plan = _build_models(sample)
    injected_payload = dict(sample["injected_draft"])
    injected_payload["abstract"] = (" ".join(["context"] * 135) + ". " + injected_payload.get("abstract", "")).strip()
    llm_json = json.dumps(injected_payload)

    with patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value=llm_json):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    combined = out.abstract + " " + " ".join(s.content for s in out.sections)
    missing = [tok for tok in sample["must_preserve"] if tok not in combined]
    assert not missing, f"{sample['domain']} dropped user specifics: {missing}"
