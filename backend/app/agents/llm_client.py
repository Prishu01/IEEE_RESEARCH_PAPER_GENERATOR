"""
LLM Client — Multi-backend support
─────────────────────────────────────
Priority order (first key found wins):
  1. Groq           — GROQ_API_KEY     (free tier, ultra-fast — RECOMMENDED)
  2. Google Gemini  — GEMINI_API_KEY   (free tier, fallback)
  3. OpenAI         — OPENAI_API_KEY   (paid)

Set the matching key in .env to switch backends automatically.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

# Valid real-key prefixes (not placeholder values)
_PLACEHOLDER_PATTERNS = re.compile(r"^(your[-_]|sk-your|AIzaSyYOUR|gsk_your)", re.IGNORECASE)

def _is_real_key(key: str) -> bool:
    return bool(key) and not _PLACEHOLDER_PATTERNS.match(key)


# ── Public interface ──────────────────────────────────────────────────────────

async def chat_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> str:
    """
    Single-turn chat completion.
    Priority: Groq → Gemini → OpenAI (first key set wins).
    Retries up to 3 times on rate-limit (429) errors with exponential backoff.
    """
    if _is_real_key(settings.groq_api_key):
        logger.debug("Using backend: Groq")
        return await _with_retry(_groq_complete, system_prompt, user_prompt, model, temperature, max_tokens)

    if _is_real_key(settings.gemini_api_key):
        logger.debug("Using backend: Gemini")
        return await _with_retry(_gemini_complete, system_prompt, user_prompt, model, temperature, max_tokens)

    if _is_real_key(settings.openai_api_key):
        logger.debug("Using backend: OpenAI")
        return await _with_retry(_openai_complete, system_prompt, user_prompt, model, temperature, max_tokens)

    raise ValueError(
        "No LLM API key configured!\n"
        "Set one of these in your .env file:\n"
        "  GROQ_API_KEY=gsk_...     (free  — https://console.groq.com)\n"
        "  GEMINI_API_KEY=AIza...   (free  — https://aistudio.google.com/app/apikey)\n"
        "  GROQ_API_KEY=gsk_...     (free — https://console.groq.com)\n"
        "  OPENAI_API_KEY=sk-...    (paid  — https://platform.openai.com)"
    )


async def _with_retry(fn, *args, retries: int = 3, base_delay: float = 5.0):
    """Call fn(*args). On 429, back off and retry up to `retries` times."""
    import httpx
    last_exc: Exception = RuntimeError("No attempts made")
    for attempt in range(1, retries + 1):
        try:
            return await fn(*args)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429 and attempt < retries:
                wait = base_delay * (2 ** (attempt - 1))
                logger.warning("Rate limited (429). Retry %d/%d after %.0fs…", attempt, retries, wait)
                await asyncio.sleep(wait)
                last_exc = exc
            else:
                raise
        except Exception as exc:
            raise
    raise last_exc


# ── Google Gemini ─────────────────────────────────────────────────────────────

# Correct, current free-tier model names (gemini-3.8-flash does NOT exist)
# Fastest available model confirmed from ListModels API
_GEMINI_DEFAULT = "gemini-2.5-flash-lite"

async def _gemini_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    max_tokens: int,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)

    # Use configured model if it looks like a gemini name, otherwise use default
    configured = settings.llm_model or ""
    used_model = model or (configured if configured.startswith("gemini") else _GEMINI_DEFAULT)

    logger.debug("Gemini call: model=%s, prompt_len=%d", used_model, len(user_prompt))

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    response = await client.aio.models.generate_content(
        model=used_model,
        contents=user_prompt,
        config=config,
    )

    # Safely extract text
    try:
        content = response.text or ""
    except Exception:
        content = ""
        for part in getattr(response, "parts", []):
            content += getattr(part, "text", "")

    logger.debug("Gemini response: ~%d chars", len(content))
    return content


# ── Groq ──────────────────────────────────────────────────────────────────────

_GROQ_DEFAULT = "openai/gpt-oss-20b"

async def _groq_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    max_tokens: int,
) -> str:
    """Groq OpenAI-compatible API via httpx."""
    import httpx

    configured = settings.llm_model or ""
    # Don't send an OpenAI model name to Groq
    used_model = model or (
        configured if not configured.startswith("gpt") else _GROQ_DEFAULT
    )
    logger.debug("Groq call: model=%s, prompt_len=%d", used_model, len(user_prompt))

    payload = {
        "model": used_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    content = data["choices"][0]["message"]["content"] or ""
    logger.debug("Groq response: ~%d chars", len(content))
    return content


# ── OpenAI ────────────────────────────────────────────────────────────────────

async def _openai_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    max_tokens: int,
) -> str:
    """OpenAI chat completions via httpx."""
    import httpx

    used_model = model or settings.llm_model or "gpt-4o-mini"
    logger.debug("OpenAI call: model=%s, prompt_len=%d", used_model, len(user_prompt))

    payload = {
        "model": used_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    content = data["choices"][0]["message"]["content"] or ""
    logger.debug("OpenAI response: ~%d chars", len(content))
    return content
