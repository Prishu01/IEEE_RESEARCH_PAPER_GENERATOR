"""
Phase I Regression Tests — Writer JSON Mode / Plain-Text Per-Section Retries,
Time & Retry Caps, UI Retry Button, Reviewer Error Rules, and Nested Placeholder Fix
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from app.agents import llm_client
from app.agents.reviewer_agent import ReviewerAgent
from app.agents.writer_agent import WriterAgent
from app.orchestrator.pipeline import STAGE_DONE, STAGE_ERROR, run_pipeline
from app.schemas.paper import (
    DraftSection,
    IEEESectionPlan,
    LiteratureOutput,
    PaperReference,
    PlannerOutput,
    ResearchPaperInput,
    WriterOutput,
)


def _sample_input_plan_lit():
    inp = ResearchPaperInput(
        title="Smart Irrigation Field Telemetry",
        problem_statement="Smallholder farms lack automated field telemetry to schedule irrigation cycles.",
        description="A wireless soil sensing workflow integrating Arduino nodes and C++ firmware.",
        technologies=["C++", "Arduino"],
        methodology="Field nodes sample capacitive moisture sensors and alert the aggregator as shown in Fig. 1.",
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=["smart irrigation arduino"],
        index_terms=["IoT", "Arduino", "Irrigation"],
        missing_info_flags=[],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Agricultural Telemetry Systems", authors=["A. Roy"], year=2023, source_api="openalex")],
        query_used=["smart irrigation arduino"],
    )
    return inp, plan, lit


def test_commit1_broken_json_recovers_via_plaintext_retries_without_generation_error():
    """When initial JSON and first plain-text call fail, Writer retries in plain text and succeeds with no Generation Error."""
    inp, plan, lit = _sample_input_plan_lit()
    long_abs = " ".join(["irrigation"] * 165) + " [TO BE FILLED: evaluation metrics]."

    responses = [
        "<<< not valid json at all (truncated stream",          # 1. initial json_mode draft fails
        "{broken json echoed unexpectedly",                     # 2. intro attempt 1 fails
        "Farms require automated telemetry with C++ and Arduino [1].",  # 3. intro attempt 2 succeeds
        "Prior telemetry platforms examined wireless nodes [1].",       # 4. related work succeeds
        "Arduino firmware samples sensors as shown in Fig. 1.",         # 5. methodology succeeds
        "Quantitative results are [TO BE FILLED: field metrics].",      # 6. results succeeds
        "Concludes the grounded C++ and Arduino design cleanly.",       # 7. conclusion succeeds
        long_abs,                                                       # 8. abstract plain-text retry succeeds
    ]
    observed_json_modes = []

    async def fake_chat(**kwargs):
        observed_json_modes.append(kwargs.get("json_mode"))
        return responses.pop(0)

    agent = WriterAgent()
    with patch("app.agents.writer_agent.chat_complete", side_effect=fake_chat):
        out = asyncio.run(agent.run(inp, plan, lit))

    assert agent.initial_json_parse_failed is True
    assert observed_json_modes[0] is True  # initial full draft uses JSON mode
    assert all(m is False for m in observed_json_modes[1:])  # per-section retries request plain text
    assert not any("generation error" in s.section_name.lower() for s in out.sections)
    assert len(out.abstract.split()) >= 150
    sec_names = " | ".join(s.section_name.lower() for s in out.sections)
    for req in ("introduction", "related work", "methodology", "results", "conclusion"):
        assert req in sec_names


def test_commit1_caps_and_stage_error_prevent_exporting_generation_error(tmp_path):
    """If broken JSON exceeds MAX_SECTION_RETRIES or 180s budget, pipeline emits STAGE_ERROR and exports nothing."""
    inp, plan, lit = _sample_input_plan_lit()

    calls = 0

    async def always_broken(**kwargs):
        nonlocal calls
        calls += 1
        return "Unterminated {broken json output"

    async def _drive():
        return [ev async for ev in run_pipeline(inp)]

    with patch("app.orchestrator.pipeline.PlannerAgent.run", new_callable=AsyncMock, return_value=plan), \
         patch("app.orchestrator.pipeline.LiteratureAgent.run", new_callable=AsyncMock, return_value=lit), \
         patch("app.agents.writer_agent.chat_complete", side_effect=always_broken):
        events = asyncio.run(_drive())

    err_evs = [e for e in events if e.get("stage") == STAGE_ERROR]
    done_evs = [e for e in events if e.get("stage") == STAGE_DONE]
    assert len(err_evs) == 1
    assert len(done_evs) == 0
    assert "incomplete" in err_evs[0]["data"]["message"].lower() or "retry" in err_evs[0]["data"]["message"].lower()
    # Cap check: 1 initial call + MAX_SECTION_RETRIES (2) for first missing section -> fails cleanly without runaway calls
    assert calls <= 1 + (len(plan.sections) + 1) * WriterAgent.MAX_SECTION_RETRIES

    # Also verify time cap enforcement
    with patch("app.agents.writer_agent.WriterAgent.MAX_WRITER_TOTAL_SECONDS", 0.0), \
         patch("app.agents.writer_agent.chat_complete", new_callable=AsyncMock, return_value="broken json"):
        try:
            asyncio.run(WriterAgent().run(inp, plan, lit))
            assert False, "Expected RuntimeError when writer time budget exceeded"
        except RuntimeError as exc:
            assert "time cap" in str(exc).lower() or "retry" in str(exc).lower()


def test_commit1_groq_json_mode_fallback_and_react_retry_button():
    """Groq sends response_format in json_mode, falls back if rejected with 400, and App.jsx shows Retry button."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    bad_resp = httpx.Response(400, json={"error": {"message": "response_format json_object unsupported"}}, request=req)
    ok_resp = httpx.Response(200, json={"choices": [{"message": {"content": '{"abstract":"ok"}'}}]}, request=req)

    seen_payloads = []

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def post(self, url, headers=None, json=None):
            seen_payloads.append(dict(json))
            if "response_format" in json:
                raise httpx.HTTPStatusError("400", request=req, response=bad_resp)
            return ok_resp

    with patch("app.agents.llm_client.settings.groq_api_key", "gsk_dummy_key_for_test"), \
         patch("httpx.AsyncClient", FakeClient):
        res = asyncio.run(llm_client._groq_complete("sys", "usr", None, 0.3, 1024, json_mode=True))

    assert res == '{"abstract":"ok"}'
    assert seen_payloads[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in seen_payloads[1]

    app_jsx = (Path(__file__).resolve().parents[1] / "frontend-react" / "src" / "App.jsx").read_text(encoding="utf-8")
    assert "lastPayloadRef" in app_jsx
    assert "pipelineError" in app_jsx
    assert "Retry" in app_jsx


def test_commit2_reviewer_fails_on_live_regression_fixtures_and_warns_long_abstract():
    """Reviewer reports ERROR (passed=False) on 03_iot Generation Error + short abstract, 05_power_systems nested placeholder, 07_finance '[TO BE FILLED:.]', and WARNING for Abstract > 250 words."""
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Telemetry Reference", authors=["A. Roy"], year=2023, source_api="openalex")],
        query_used=[],
    )
    good_sections = [
        DraftSection(section_name="I. Introduction", content="Motivation using C++ and Arduino [1].", is_placeholder=False),
        DraftSection(section_name="II. Related Work", content="Prior studies examined telemetry [1].", is_placeholder=False),
        DraftSection(section_name="III. Methodology", content="Workflow is shown in Fig. 1.", is_placeholder=False),
        DraftSection(section_name="IV. Results and Discussion", content="Metrics remain [TO BE FILLED: evaluation metrics].", is_placeholder=True),
        DraftSection(section_name="V. Conclusion", content="Summarizes C++ and Arduino system.", is_placeholder=False),
    ]
    good_abs = " ".join(["summary"] * 165) + " [1]."

    # 1. Live 03_iot failing fixture: 14-word abstract + Generation Error section -> ERROR (passed=False)
    iot_failing_draft = WriterOutput(
        abstract="Fallback short abstract covering C++ and Arduino sensor nodes in only fourteen words.",
        index_terms=["IoT"],
        sections=[
            DraftSection(section_name="Generation Error", content="The Writer Agent output was truncated. Please try generating again.", is_placeholder=True),
            *good_sections,
        ],
    )
    rev_iot = asyncio.run(ReviewerAgent().run(iot_failing_draft, lit, figure={"id": "fig1", "caption": "Arch"}))
    assert rev_iot.passed is False
    iot_errors = [w.message for w in rev_iot.warnings if w.severity == "error"]
    assert any("Generation Error" in m for m in iot_errors)
    assert any("too short" in m.lower() and "150" in m for m in iot_errors)

    # 2. Live 05_power_systems failing fixture: nested placeholder -> ERROR (passed=False)
    power_nested = (
        "[TO BE FILLED: Detailed discussion of the transient fault screening performance, "
        "evaluation metrics, and spectral energy feature classification results obtained across "
        "TO BE FILLED: test scenarios using MATLAB and Python.]"
    )
    power_failing_draft = WriterOutput(
        abstract=good_abs,
        index_terms=["Power"],
        sections=[
            *good_sections[:3],
            DraftSection(section_name="V. Results and Discussion", content=power_nested, is_placeholder=True),
            good_sections[4],
        ],
    )
    rev_power = asyncio.run(ReviewerAgent().run(power_failing_draft, lit, figure={"id": "fig1", "caption": "Arch"}))
    assert rev_power.passed is False
    assert any("Nested placeholder" in w.message for w in rev_power.warnings if w.severity == "error")

    # 3. Live 07_finance failing fixture: malformed '[TO BE FILLED:.]' -> ERROR (passed=False)
    fin_failing_draft = WriterOutput(
        abstract=good_abs,
        index_terms=["Finance"],
        sections=[
            *good_sections[:3],
            DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED:.]", is_placeholder=True),
            good_sections[4],
        ],
    )
    rev_fin = asyncio.run(ReviewerAgent().run(fin_failing_draft, lit, figure={"id": "fig1", "caption": "Arch"}))
    assert rev_fin.passed is False
    assert any("Malformed or empty placeholder" in w.message for w in rev_fin.warnings if w.severity == "error")

    # 4. Abstract > 250 words emits WARNING while passed remains True (no errors)
    over_250_abs = " ".join(["context"] * 265) + " [1]."
    long_draft = WriterOutput(abstract=over_250_abs, index_terms=["IoT"], sections=good_sections)
    rev_long = asyncio.run(ReviewerAgent().run(long_draft, lit, figure={"id": "fig1", "caption": "Arch"}))
    assert rev_long.passed is True
    assert any(w.severity == "warning" and "Abstract is long" in w.message for w in rev_long.warnings)


def test_commit2_writer_grounding_prevents_and_cleans_nested_and_empty_placeholders():
    """Writer grounding masks existing [TO BE FILLED: ...] spans so replacements never nest, and cleans live broken strings."""
    inp = ResearchPaperInput(
        title="Transient Fault Screening in Distribution Grids",
        problem_statement="Detect transient faults cleanly.",
        description="Spectral energy feature classification using MATLAB and Python.",
        technologies=["MATLAB", "Python"],
        methodology="Waveforms are processed as shown in Fig. 1.",
        results=None,
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Grid Fault Screening", authors=["B. Rao"], year=2023, source_api="openalex")],
        query_used=[],
    )
    draft = WriterOutput(
        abstract=" ".join(["grid"] * 165) + " [1] [TO BE FILLED:.]",
        index_terms=["MATLAB", "Python"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Power grid reliability matters [1].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Prior screening methods used signal features [1].", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content="MATLAB and Python execute Fig. 1.", is_placeholder=False),
            DraftSection(
                section_name="V. Results and Discussion",
                content=(
                    "[TO BE FILLED: Detailed discussion of performance across 5 test scenarios using Docker and PyTorch.] "
                    "Extra metrics remain [TO BE FILLED: Detailed across TO BE FILLED: test scenarios] and [TO BE FILLED:.]"
                ),
                is_placeholder=True,
            ),
            DraftSection(section_name="VI. Conclusion", content="Concludes MATLAB and Python workflow.", is_placeholder=False),
        ],
    )
    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    res_content = grounded.sections[3].content
    assert "[TO BE FILLED:.]" not in grounded.abstract
    assert "[TO BE FILLED:.]" not in res_content
    assert "TO BE FILLED: test scenarios" not in res_content
    # Outer placeholder from '5 test scenarios using Docker' must NOT contain an inner [TO BE FILLED: ...]
    for span in res_content.split("[TO BE FILLED:")[1:]:
        assert "TO BE FILLED:" not in span
    rev = asyncio.run(ReviewerAgent().run(grounded, lit, figure={"id": "fig1", "caption": inp.title}, input_data=inp))
    assert rev.passed is True, [w for w in rev.warnings if w.severity == "error"]


def test_commit1_abstract_generated_last_retries_short_with_feedback_and_fails_loudly():
    """Abstract runs LAST after body sections, retries on 80-word output with 'too short: 80 words', and fails loudly if still <150w."""
    inp, plan, lit = _sample_input_plan_lit()
    body_json = json.dumps({
        "index_terms": ["IoT", "Arduino"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Smart irrigation uses C++ and Arduino telemetry [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "Prior telemetry designs were studied [1].", "is_placeholder": False},
            {"section_name": "III. Methodology", "content": "Sensors report readings in Fig. 1.", "is_placeholder": False},
            {"section_name": "V. Results and Discussion", "content": "Results remain [TO BE FILLED: evaluation metrics].", "is_placeholder": True},
            {"section_name": "VI. Conclusion", "content": "Summarizes grounded C++ and Arduino architecture.", "is_placeholder": False},
        ],
    })
    short_80w = " ".join(["irrigation"] * 75) + " [TO BE FILLED: evaluation metrics]."
    good_185w = (
        "This paper investigates automated smart irrigation field telemetry using Arduino and C++ "
        + " ".join(["telemetry"] * 165)
        + " [TO BE FILLED: evaluation metrics] [1]."
    )

    # Case A: 80-word draft first -> feedback "too short: 80 words" -> 185-word draft succeeds
    prompts_seen = []
    seq_a = [body_json, short_80w, good_185w]

    async def fake_chat_a(**kwargs):
        prompts_seen.append(kwargs["user_prompt"])
        return seq_a.pop(0)

    with patch("app.agents.writer_agent.chat_complete", side_effect=fake_chat_a):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    assert len(prompts_seen) == 3
    assert "FINISHED BODY SECTIONS" in prompts_seen[1]
    assert "Smart irrigation uses C++ and Arduino telemetry" in prompts_seen[1]
    assert "too short: 80 words" in prompts_seen[2].lower()
    wc = len(out.abstract.split())
    assert 150 <= wc <= 250

    # Case B: stays 80 words across all retries -> fails loudly
    seq_b = [body_json, short_80w, short_80w, short_80w]

    async def fake_chat_b(**kwargs):
        return seq_b.pop(0)

    with patch("app.agents.writer_agent.chat_complete", side_effect=fake_chat_b):
        try:
            asyncio.run(WriterAgent().run(inp, plan, lit))
            assert False, "Expected RuntimeError when Abstract stays below 150 words after retries"
        except RuntimeError as exc:
            assert "abstract" in str(exc).lower() and "80 words" in str(exc).lower()


def test_commit1_sparse_abstract_170_220_words_grounded_no_invented_numbers():
    """Sparse input (Results=None) yields 150-250w grounded Abstract with zero invented numbers and explicit placeholders."""
    from app.agents.grounding import extract_concrete_specifics, extract_fact_sheet, build_user_allowlist, build_sentence_citation_allowlist, is_specific_allowed, split_sentences

    inp = ResearchPaperInput(
        title="Lightweight Document Query Helper",
        problem_statement="Users struggle to search local manuals efficiently.",
        description="A minimal retrieval helper built with Python and FastAPI.",
        technologies=["Python", "FastAPI"],
        methodology="Incoming queries are matched against indexed passages as shown in Fig. 1.",
        results=None,
    )
    plan = PlannerOutput(
        sections=[
            IEEESectionPlan(section_name="I. Introduction", guidance="Intro"),
            IEEESectionPlan(section_name="II. Related Work", guidance="Related"),
            IEEESectionPlan(section_name="III. Methodology", guidance="Methods"),
            IEEESectionPlan(section_name="V. Results and Discussion", guidance="Results", placeholder=True),
            IEEESectionPlan(section_name="VI. Conclusion", guidance="Conclusion"),
        ],
        search_queries=["document query fastapi"],
        index_terms=["Python", "FastAPI"],
        missing_info_flags=["Results not provided"],
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Document Retrieval Pipelines", authors=["K. Sen"], year=2023, source_api="openalex")],
        query_used=["document query fastapi"],
    )
    body_json = json.dumps({
        "index_terms": ["Python", "FastAPI"],
        "sections": [
            {"section_name": "I. Introduction", "content": "FastAPI serves lightweight query routing in Python [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "Prior retrieval pipelines were reviewed [1].", "is_placeholder": False},
            {"section_name": "III. Methodology", "content": "The Python service executes matching in Fig. 1.", "is_placeholder": False},
            {"section_name": "V. Results and Discussion", "content": "Evaluation metrics remain [TO BE FILLED: evaluation metrics].", "is_placeholder": True},
            {"section_name": "VI. Conclusion", "content": "Summarizes the Python and FastAPI prototype.", "is_placeholder": False},
        ],
    })
    raw_abs = (
        "Organizations increasingly need fast document retrieval interfaces because manual browsing slows workflows. "
        "This paper presents a lightweight document query helper developed in Python using FastAPI to connect incoming "
        "user queries against indexed passages cleanly. "
        + " ".join(["passage retrieval design focuses strictly on user inputs"] * 18)
        + " In preliminary runs using PyTorch 2.4 on an RTX 4090, the service reached 97.4% precision [1]. "
        "Quantitative deployment validation remains [TO BE FILLED: evaluation metrics]."
    )

    seq = [body_json, raw_abs]
    with patch("app.agents.writer_agent.chat_complete", side_effect=lambda **kw: seq.pop(0)):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    wc = len(out.abstract.split())
    assert 150 <= wc <= 250, f"Expected 150-250 words, got {wc}: {out.abstract}"
    for banned in ("97.4", "PyTorch", "2.4", "RTX 4090"):
        assert banned not in out.abstract, f"Invented token survived grounding: {banned}"
    assert "Python" in out.abstract and "FastAPI" in out.abstract
    assert "[TO BE FILLED:" in out.abstract

    # Confirm extract_concrete_specifics finds zero remaining ungrounded specifics in the Abstract
    allowed_norm, allowed_compact = build_user_allowlist(inp)
    leaks = []
    for sent in split_sentences(out.abstract):
        cn, cc = build_sentence_citation_allowlist(sent, lit)
        for item in extract_concrete_specifics(sent):
            if not is_specific_allowed(item, allowed_norm, allowed_compact, cn, cc):
                leaks.append(item.text)
    assert leaks == [], f"Unexpected ungrounded specifics in sparse Abstract: {leaks}"


def test_commit3_truncated_finish_reason_length_triggers_retry():
    """finish_reason='length' raises TruncatedResponseError and WriterAgent retries missing sections cleanly."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    trunc_resp = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"index_terms":["IoT"],"sections":['
                            '{"section_name":"I. Introduction","content":"Truncated valid intro [1].","is_placeholder":false},'
                            '{"section_name":"II. Related Work","content":"cut off mid json'
                        )
                    },
                    "finish_reason": "length",
                }
            ]
        },
        request=req,
    )

    class TruncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            return trunc_resp

    with patch("app.agents.llm_client.settings.groq_api_key", "gsk_dummy_key_for_test"), \
         patch("httpx.AsyncClient", TruncClient):
        try:
            asyncio.run(llm_client.chat_complete("sys", "usr", raise_on_truncation=True))
            assert False, "Expected TruncatedResponseError when finish_reason == 'length'"
        except llm_client.TruncatedResponseError as exc:
            assert exc.finish_reason == "length"
            assert "Truncated valid intro" in exc.partial_content

    inp, plan, lit = _sample_input_plan_lit()
    good_abs = " ".join(["irrigation"] * 175) + " [TO BE FILLED: evaluation metrics] [1]."
    call_seq = [
        llm_client.TruncatedResponseError(
            "length",
            partial_content='{"sections":[{"section_name":"I. Introduction","content":"Automated telemetry uses Arduino [1].","is_placeholder":false},{"section_name":"II. Related Work","content":"broken',
            finish_reason="length",
        ),
        "Prior field telemetry nodes used Arduino [1].",
        "Sensors report readings cleanly in Fig. 1.",
        "Results remain [TO BE FILLED: evaluation metrics].",
        "Concludes the grounded Arduino telemetry design.",
        good_abs,
    ]

    async def fake_chat(**kwargs):
        item = call_seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    with patch("app.agents.writer_agent.chat_complete", side_effect=fake_chat):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    assert len(out.sections) >= 5
    assert 150 <= len(out.abstract.split()) <= 250


def test_commit3_groq_413_and_400_fallback_to_gemini_logs_reason(caplog):
    """Groq 400 falls back to Gemini and logs status+providers; 413->400 inside _groq_complete retries without json_mode."""
    import logging

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_413 = httpx.Response(413, text="Payload Too Large", request=req)
    resp_400 = httpx.Response(400, json={"error": {"message": "response_format invalid"}}, request=req)
    resp_200 = httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]}, request=req)

    calls = []

    class SequenceClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            calls.append((json["max_tokens"], "response_format" in json))
            if len(calls) == 1:
                raise httpx.HTTPStatusError("413", request=req, response=resp_413)
            if len(calls) == 2:
                raise httpx.HTTPStatusError("400", request=req, response=resp_400)
            return resp_200

    with patch("app.agents.llm_client.settings.groq_api_key", "gsk_dummy_key_for_test"), \
         patch("httpx.AsyncClient", SequenceClient):
        inner = asyncio.run(llm_client._groq_complete("sys", "usr", None, 0.3, 8192, json_mode=True))

    assert inner == '{"ok":true}'
    assert calls == [(8192, True), (4096, True), (4096, False)]

    # End-to-end chat_complete fallback from Groq 400 -> Gemini with structured log
    async def fail_groq(*a, **kw):
        raise httpx.HTTPStatusError("400 Bad Request", request=req, response=resp_400)

    async def ok_gemini(*a, **kw):
        return "Served from Gemini"

    with caplog.at_level(logging.WARNING), \
         patch("app.agents.llm_client.settings.groq_api_key", "gsk_dummy_key_for_test"), \
         patch("app.agents.llm_client.settings.gemini_api_key", "AIzaTestKey123456789"), \
         patch("app.agents.llm_client.settings.openai_api_key", ""), \
         patch("app.agents.llm_client._groq_complete", side_effect=fail_groq), \
         patch("app.agents.llm_client._gemini_complete", side_effect=ok_gemini):
        res = asyncio.run(llm_client.chat_complete("sys", "usr"))

    assert res == "Served from Gemini"
    assert llm_client.get_last_served_provider() == "Gemini"
    assert "Backend fallback: Groq -> Gemini (status=400" in caplog.text


def test_commit3_writer_prompt_token_reduction():
    """Batched prompt formatting caps refs at 8 and abstract snippets at 80 chars, shrinking prompt size."""
    inp, plan, _ = _sample_input_plan_lit()
    many_refs = LiteratureOutput(
        papers=[
            PaperReference(
                ref_number=i,
                title=f"Long Academic Reference Title {i} Describing Telemetry Systems in Precision Agriculture",
                abstract="word " * 40,
                authors=["A. Author"],
                year=2024,
                source_api="openalex",
            )
            for i in range(1, 13)
        ],
        query_used=["iot"],
    )
    compact_pool = WriterAgent._format_pool_text(many_refs)
    assert "[8]" in compact_pool
    assert "[9]" not in compact_pool

    batch_prompt = WriterAgent()._build_batch_prompt(inp, plan.sections[:3], many_refs)
    assert len(batch_prompt) < 3500


def test_commit4_reviewer_groups_placeholder_warnings_keeping_errors_separate():
    """Multiple placeholders across sections collapse into ONE grouped warning while errors stay separate."""
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Telemetry Survey", authors=["A. Roy"], year=2023, source_api="openalex")],
        query_used=[],
    )
    draft = WriterOutput(
        abstract=" ".join(["summary"] * 165) + " [TO BE FILLED: evaluation metrics] [1].",
        index_terms=["IoT"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Uses [TO BE FILLED: microcontroller board] sensors [1].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Prior studies exist [1].", is_placeholder=False),
            DraftSection(section_name="III. Methodology", content="Architecture shown in Fig. 1.", is_placeholder=False),
            DraftSection(
                section_name="V. Results and Discussion",
                content="Latency was [TO BE FILLED: latency ms] and F1 was [TO BE FILLED: F1 score].",
                is_placeholder=True,
            ),
            DraftSection(section_name="VI. Conclusion", content="Concludes design [TO BE FILLED:.].", is_placeholder=False),
        ],
    )
    rev = asyncio.run(ReviewerAgent().run(draft, lit, figure={"id": "fig1", "caption": "Arch"}))
    assert rev.passed is False  # malformed '[TO BE FILLED:.]' keeps severity="error"
    errs = [w for w in rev.warnings if w.severity == "error"]
    assert any("Malformed or empty placeholder" in w.message for w in errs)

    ph_warnings = [w for w in rev.warnings if w.severity == "warning" and "your data" in w.message]
    assert len(ph_warnings) == 1
    msg = ph_warnings[0].message
    assert msg.startswith("4 placeholders need your data:")
    for expected in (
        "Abstract (evaluation metrics)",
        "I. Introduction (microcontroller board)",
        "V. Results and Discussion (latency ms, F1 score)",
    ):
        assert expected in msg
    assert not any("contains a placeholder" in w.message for w in rev.warnings)


def test_groq_gpt_oss_sets_low_reasoning_effort_and_abstract_uses_2048_tokens():
    """Groq sends reasoning_effort='low' for gpt-oss models, omits for llama models, and Abstract uses max_tokens >= 2048."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    ok_resp = httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}, request=req)

    seen_payloads = []

    class InspectClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            seen_payloads.append(dict(json))
            return ok_resp

    with patch("app.agents.llm_client.settings.groq_api_key", "gsk_dummy_key_for_test"), \
         patch("httpx.AsyncClient", InspectClient):
        asyncio.run(llm_client._groq_complete("sys", "usr", "openai/gpt-oss-20b", 0.3, 2048))
        asyncio.run(llm_client._groq_complete("sys", "usr", "llama-3.3-70b-versatile", 0.3, 2048))

    assert seen_payloads[0].get("reasoning_effort") == "low"
    assert "reasoning_effort" not in seen_payloads[1]

    inp, plan, lit = _sample_input_plan_lit()
    body_json = json.dumps({
        "index_terms": ["IoT"],
        "sections": [
            {"section_name": "I. Introduction", "content": "Uses Arduino [1].", "is_placeholder": False},
            {"section_name": "II. Related Work", "content": "Surveyed [1].", "is_placeholder": False},
            {"section_name": "III. Methodology", "content": "Flow shown in Fig. 1.", "is_placeholder": False},
            {"section_name": "V. Results and Discussion", "content": "Metrics remain [TO BE FILLED: accuracy].", "is_placeholder": True},
            {"section_name": "VI. Conclusion", "content": "Concludes cleanly.", "is_placeholder": False},
        ],
    })
    good_abs = " ".join(["irrigation"] * 175) + " [TO BE FILLED: evaluation metrics] [1]."
    observed_abs_max_tokens = []
    seq = [body_json, good_abs]

    async def capture_chat(**kwargs):
        if kwargs.get("json_mode") is False:
            observed_abs_max_tokens.append(kwargs.get("max_tokens"))
        return seq.pop(0)

    with patch("app.agents.writer_agent.chat_complete", side_effect=capture_chat):
        out = asyncio.run(WriterAgent().run(inp, plan, lit))

    assert 150 <= len(out.abstract.split()) <= 250
    assert observed_abs_max_tokens and observed_abs_max_tokens[0] >= 2048





