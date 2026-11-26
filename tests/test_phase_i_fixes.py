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
