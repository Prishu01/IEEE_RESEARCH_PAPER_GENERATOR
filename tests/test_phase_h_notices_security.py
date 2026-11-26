"""
Phase H Tests — AI-Assisted Disclosure Notices, Honesty Wording Audit,
and Server-Side API Key / Secret Redaction Across Logs & Responses
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from app.core.logging_config import SecretRedactingFilter, redact_secrets
from app.orchestrator.pipeline import STAGE_ERROR, run_pipeline
from app.schemas.paper import ResearchPaperInput


def test_disclosure_banner_and_frontend_honesty_audit():
    """React UI discloses AI draft, [TO BE FILLED], user responsibility, third-party providers, and avoids plagiarism-proof claims."""
    src_dir = Path(__file__).resolve().parents[1] / "frontend-react" / "src"
    banner_path = src_dir / "components" / "DisclosureBanner.jsx"
    assert banner_path.exists()
    banner_text = banner_path.read_text(encoding="utf-8")

    assert "AI-Assisted Draft" in banner_text
    assert "[TO BE FILLED:" in banner_text
    assert "responsible" in banner_text.lower()
    assert "disclosing AI assistance" in banner_text or "disclose" in banner_text.lower()
    assert "third-party" in banner_text.lower()
    assert "App.jsx" and "DisclosureBanner" in (src_dir / "App.jsx").read_text(encoding="utf-8")

    # Never claim output is "plagiarism-proof" or "100% original" anywhere in frontend
    for jsx in src_dir.rglob("*.jsx"):
        content = jsx.read_text(encoding="utf-8").lower()
        assert "plagiarism-proof" not in content
        assert "plagiarism proof" not in content
        assert "100% original" not in content

    sim_text = (src_dir / "components" / "SimilarityReport.jsx").read_text(encoding="utf-8")
    assert "does not replace a dedicated plagiarism checker" in sim_text


def test_secret_redaction_in_logs_errors_and_public_endpoints():
    """Configured API keys and common token shapes are masked in logs, SSE errors, and never exposed in health/history."""
    fake_groq = "gsk_LiveSecretExampleToken12345678"
    fake_gemini = "AIzaSyExampleSecretKeyValue987654"
    fake_openai = "sk-proj-ExampleSecretTokenValue99999"

    with patch("app.core.logging_config.settings.groq_api_key", fake_groq), \
         patch("app.core.logging_config.settings.gemini_api_key", fake_gemini), \
         patch("app.core.logging_config.settings.openai_api_key", fake_openai):
        sample = (
            f"Upstream failed with Authorization: Bearer {fake_groq}, "
            f"url=https://generativelanguage.googleapis.com?key={fake_gemini} and {fake_openai}"
        )
        redacted = redact_secrets(sample)
        assert fake_groq not in redacted
        assert fake_gemini not in redacted
        assert fake_openai not in redacted
        assert "[REDACTED]" in redacted

        # Verify SecretRedactingFilter strips secrets from formatted log records and args
        rec = logging.LogRecord(
            name="test.logger",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Call failed using %s and header Bearer %s",
            args=(fake_gemini, fake_groq),
            exc_info=None,
        )
        SecretRedactingFilter().filter(rec)
        formatted = rec.getMessage()
        assert fake_gemini not in formatted
        assert fake_groq not in formatted
        assert "[REDACTED]" in formatted

        # Verify run_pipeline redacts leaked secret in SSE error event
        async def _drive_error():
            inp = ResearchPaperInput(
                title="Secret Redaction Verification Paper",
                problem_statement="Prevent API key exposure in SSE errors.",
                description="Minimal pipeline run failing with secret in exception.",
                technologies=["Python"],
                methodology="Runs planning then fails.",
            )
            events = []
            with patch(
                "app.agents.planner_agent.PlannerAgent.run",
                side_effect=RuntimeError(f"HTTP 401 invalid key {fake_groq} / {fake_gemini}"),
            ):
                async for ev in run_pipeline(inp):
                    events.append(ev)
            return events

        evs = asyncio.run(_drive_error())
        err_evs = [e for e in evs if e.get("stage") == STAGE_ERROR]
        assert len(err_evs) == 1
        err_msg = err_evs[0]["data"]["message"]
        assert fake_groq not in err_msg
        assert fake_gemini not in err_msg
        assert "[REDACTED]" in err_msg

    # Verify health & history endpoints never return any configured key value
    client = TestClient(main.app)
    for ep in ("/api/health", "/health", "/papers/history"):
        res = client.get(ep)
        assert res.status_code == 200
        body = res.text
        from app.core.config import settings
        for attr in ("groq_api_key", "gemini_api_key", "openai_api_key", "semantic_scholar_api_key"):
            val = getattr(settings, attr, "") or ""
            if len(val) >= 6:
                assert val not in body
