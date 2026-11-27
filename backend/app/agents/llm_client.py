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
from contextvars import ContextVar
import logging
import re
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

# Valid real-key prefixes (not placeholder values)
_PLACEHOLDER_PATTERNS = re.compile(r"^(your[-_]|sk-your|AIzaSyYOUR|gsk_your)", re.IGNORECASE)
_GROQ_MAX_TOKENS_CAP = 4096

_LAST_SERVED_PROVIDER: ContextVar[Optional[str]] = ContextVar("_last_served_provider", default=None)
_LAST_SERVED_STATE: dict[str, Optional[str]] = {"provider": None}


class TruncatedResponseError(RuntimeError):
    """Raised when an LLM stops early with finish_reason='length' / 'MAX_TOKENS'."""

    def __init__(
        self,
        message: str,
        *,
        partial_content: str = "",
        finish_reason: str = "length",
    ) -> None:
        super().__init__(message)
        self.partial_content = partial_content
        self.finish_reason = finish_reason


def get_last_served_provider() -> Optional[str]:
    """Return the provider name ('Groq', 'Gemini', or 'OpenAI') that served the latest call."""
    return _LAST_SERVED_PROVIDER.get() or _LAST_SERVED_STATE.get("provider")


def _is_real_key(key: str) -> bool:
    return bool(key) and not _PLACEHOLDER_PATTERNS.match(key)


# ── Public interface ──────────────────────────────────────────────────────────

async def chat_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    json_mode: bool = False,
    raise_on_truncation: bool = False,
) -> str:
    """
    Single-turn chat completion.
    Priority: Groq → Gemini → OpenAI (first key set wins), falling back to the
    next configured backend on timeouts or 400/413/429/5xx provider errors.
    Retries up to 3 times on rate-limit (429) errors with exponential backoff.
    """
    import httpx

    backends = []
    if _is_real_key(settings.groq_api_key):
        backends.append(("Groq", _groq_complete))
    if _is_real_key(settings.gemini_api_key):
        backends.append(("Gemini", _gemini_complete))
    if _is_real_key(settings.openai_api_key):
        backends.append(("OpenAI", _openai_complete))

    if not backends:
        raise ValueError(
            "No LLM API key configured!\n"
            "Set one of these in your .env file:\n"
            "  GROQ_API_KEY=gsk_...     (free  — https://console.groq.com)\n"
            "  GEMINI_API_KEY=AIza...   (free  — https://aistudio.google.com/app/apikey)\n"
            "  OPENAI_API_KEY=sk-...    (paid  — https://platform.openai.com)"
        )

    for idx, (backend_name, fn) in enumerate(backends):
        logger.debug("Using backend: %s", backend_name)
        used_model = model if idx == 0 else None
        req_max_tokens = min(max_tokens, _GROQ_MAX_TOKENS_CAP) if backend_name == "Groq" else max_tokens
        try:
            content = await _with_retry(
                fn,
                system_prompt,
                user_prompt,
                used_model,
                temperature,
                req_max_tokens,
                json_mode,
                raise_on_truncation=raise_on_truncation,
            )
            _LAST_SERVED_PROVIDER.set(backend_name)
            _LAST_SERVED_STATE["provider"] = backend_name
            logger.info("LLM served by %s", backend_name)
            return content
        except TruncatedResponseError:
            raise
        except Exception as exc:
            status_code = (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None
                else (getattr(exc, "code", None) or getattr(exc, "status_code", None))
            )
            is_retryable_fallback = (
                isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError))
                or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response is not None
                    and exc.response.status_code in (400, 413, 429, 502, 503, 504)
                )
                or (status_code in (400, 403, 404, 413, 429, 500, 502, 503, 504))
                or (backend_name == "Gemini")
            )
            if is_retryable_fallback and idx < len(backends) - 1:
                next_name = backends[idx + 1][0]
                logger.warning(
                    "Backend fallback: %s -> %s (status=%s, error=%s)",
                    backend_name,
                    next_name,
                    status_code or type(exc).__name__,
                    str(exc) or type(exc).__name__,
                )
                continue
            raise

    raise RuntimeError("All configured LLM backends failed")


async def _with_retry(
    fn,
    *args,
    retries: int = 3,
    base_delay: float = 5.0,
    raise_on_truncation: bool = False,
):
    """Call fn(*args). On 429, back off and retry up to `retries` times."""
    import httpx
    last_exc: Exception = RuntimeError("No attempts made")
    for attempt in range(1, retries + 1):
        try:
            if raise_on_truncation:
                return await fn(*args, raise_on_truncation=True)
            return await fn(*args)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429 and attempt < retries:
                wait = base_delay * (2 ** (attempt - 1))
                logger.warning("Rate limited (429). Retry %d/%d after %.0fs…", attempt, retries, wait)
                await asyncio.sleep(wait)
                last_exc = exc
            else:
                raise
        except Exception:
            raise
    raise last_exc


# ── Google Gemini ─────────────────────────────────────────────────────────────

# Correct, current free-tier model names (gemini-3.8-flash does NOT exist)
# Fastest available model confirmed from API guidance
_GEMINI_DEFAULT = "gemini-3.5-flash-lite"

# Known completion token caps for legacy models that reject 8192
_MODEL_MAX_TOKENS_CAP = {
    "gpt-4": 4096,
    "gpt-3.5-turbo": 4096,
}


def _cap_max_tokens(model: str, requested: int) -> int:
    for prefix, cap in _MODEL_MAX_TOKENS_CAP.items():
        if model.startswith(prefix) and not model.startswith("gpt-4o"):
            return min(requested, cap)
    return requested


def _is_max_tokens_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    resp = getattr(exc, "response", None)
    if resp is not None:
        status = getattr(resp, "status_code", None)
        body = (getattr(resp, "text", "") or "").lower()
        if status == 400 and any(k in body or k in msg for k in ("max_tokens", "max_completion_tokens", "max_output_tokens", "token")):
            return True
    return any(k in msg for k in ("max_tokens", "max_completion_tokens", "max_output_tokens"))


def _is_json_mode_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    resp = getattr(exc, "response", None)
    body = (getattr(resp, "text", "") or "").lower() if resp is not None else ""
    combined = f"{msg} {body}"
    return any(k in combined for k in ("response_format", "json_object", "response_mime_type", "json_validate_failed"))


async def _gemini_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
    raise_on_truncation: bool = False,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)

    # Use configured model if it looks like a gemini name, otherwise use default
    configured = settings.llm_model or ""
    used_model = model or (configured if configured.startswith("gemini") else _GEMINI_DEFAULT)
    effective_tokens = _cap_max_tokens(used_model, max_tokens)

    logger.debug("Gemini call: model=%s, max_tokens=%d, prompt_len=%d", used_model, effective_tokens, len(user_prompt))

    async def _call(tokens: int, use_json: bool):
        cfg_kwargs = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": tokens,
        }
        if use_json:
            cfg_kwargs["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**cfg_kwargs)
        return await client.aio.models.generate_content(
            model=used_model,
            contents=user_prompt,
            config=config,
        )

    try:
        response = await _call(effective_tokens, json_mode)
    except Exception as exc:
        if json_mode and _is_json_mode_error(exc):
            logger.warning("Gemini rejected json_mode (%s); retrying without JSON mode.", exc)
            response = await _call(effective_tokens, False)
        elif effective_tokens > 4096 and _is_max_tokens_error(exc):
            logger.warning("Gemini rejected max_tokens=%d (%s); falling back to 4096.", effective_tokens, exc)
            response = await _call(4096, json_mode)
        else:
            raise

    # Safely extract text
    try:
        content = response.text or ""
    except Exception:
        content = ""
        for part in getattr(response, "parts", []):
            content += getattr(part, "text", "")

    logger.debug("Gemini response: ~%d chars", len(content))
    if raise_on_truncation:
        cand0 = (getattr(response, "candidates", None) or [None])[0]
        fr = str(getattr(cand0, "finish_reason", "") or "").upper()
        if "MAX_TOKENS" in fr:
            raise TruncatedResponseError(
                f"Gemini response truncated (finish_reason={fr})",
                partial_content=content,
                finish_reason="length",
            )
    return content


# ── Groq ──────────────────────────────────────────────────────────────────────

_GROQ_DEFAULT = "openai/gpt-oss-20b"

async def _groq_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
    raise_on_truncation: bool = False,
) -> str:
    """Groq OpenAI-compatible API via httpx."""
    import httpx

    configured = settings.llm_model or ""
    # Don't send an OpenAI model name to Groq
    used_model = model or (
        configured if not configured.startswith("gpt") else _GROQ_DEFAULT
    )
    effective_tokens = _cap_max_tokens(used_model, max_tokens)
    logger.debug("Groq call: model=%s, max_tokens=%d, prompt_len=%d", used_model, effective_tokens, len(user_prompt))

    async def _post(tokens: int, use_json: bool, use_reasoning_effort: bool = True) -> dict:
        payload = {
            "model": used_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": tokens,
        }
        if use_json:
            payload["response_format"] = {"type": "json_object"}
        if use_reasoning_effort and "gpt-oss" in used_model.lower():
            payload["reasoning_effort"] = "low"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.groq_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                err_txt = ((getattr(exc.response, "text", "") or "") + " " + str(exc)).lower()
                if use_reasoning_effort and "reasoning_effort" in payload and "reasoning_effort" in err_txt:
                    logger.warning("Groq rejected reasoning_effort; retrying without it.")
                    return await _post(tokens, use_json, False)
                raise
            return resp.json()

    try:
        data = await _post(effective_tokens, json_mode)
    except httpx.HTTPStatusError as exc:
        if json_mode and _is_json_mode_error(exc):
            logger.warning("Groq rejected json_mode (%s); retrying without response_format.", exc)
            try:
                data = await _post(effective_tokens, False)
            except httpx.HTTPStatusError as exc2:
                if effective_tokens > 4096 and (_is_max_tokens_error(exc2) or exc2.response.status_code == 413):
                    logger.warning("Groq rejected max_tokens=%d (%s); falling back to 4096.", effective_tokens, exc2)
                    data = await _post(4096, False)
                else:
                    raise
        elif effective_tokens > 4096 and (_is_max_tokens_error(exc) or exc.response.status_code == 413):
            logger.warning("Groq rejected max_tokens=%d (%s); falling back to 4096.", effective_tokens, exc)
            try:
                data = await _post(4096, json_mode)
            except httpx.HTTPStatusError as exc2:
                if json_mode and _is_json_mode_error(exc2):
                    logger.warning("Groq rejected json_mode after 4096 fallback (%s); retrying without response_format.", exc2)
                    data = await _post(4096, False)
                else:
                    raise
        else:
            raise

    choice0 = (data.get("choices") or [{}])[0]
    content = (choice0.get("message") or {}).get("content") or ""
    finish_reason = str(choice0.get("finish_reason") or "").lower()
    logger.debug("Groq response: ~%d chars (finish_reason=%s)", len(content), finish_reason or "stop")
    if raise_on_truncation and finish_reason == "length":
        raise TruncatedResponseError(
            f"Groq response truncated (finish_reason={finish_reason})",
            partial_content=content,
            finish_reason=finish_reason,
        )
    return content


# ── OpenAI ────────────────────────────────────────────────────────────────────

async def _openai_complete(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str],
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
    raise_on_truncation: bool = False,
) -> str:
    """OpenAI chat completions via httpx."""
    import httpx

    used_model = model or settings.llm_model or "gpt-4o-mini"
    effective_tokens = _cap_max_tokens(used_model, max_tokens)
    logger.debug("OpenAI call: model=%s, max_tokens=%d, prompt_len=%d", used_model, effective_tokens, len(user_prompt))

    async def _post(tokens: int, use_json: bool) -> dict:
        payload = {
            "model": used_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": tokens,
        }
        if use_json:
            payload["response_format"] = {"type": "json_object"}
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
            return resp.json()

    try:
        data = await _post(effective_tokens, json_mode)
    except httpx.HTTPStatusError as exc:
        if json_mode and _is_json_mode_error(exc):
            logger.warning("OpenAI rejected json_mode (%s); retrying without response_format.", exc)
            data = await _post(effective_tokens, False)
        elif effective_tokens > 4096 and _is_max_tokens_error(exc):
            logger.warning("OpenAI rejected max_tokens=%d (%s); falling back to 4096.", effective_tokens, exc)
            data = await _post(4096, json_mode)
        else:
            raise

    choice0 = (data.get("choices") or [{}])[0]
    content = (choice0.get("message") or {}).get("content") or ""
    finish_reason = str(choice0.get("finish_reason") or "").lower()
    logger.debug("OpenAI response: ~%d chars (finish_reason=%s)", len(content), finish_reason or "stop")
    if raise_on_truncation and finish_reason == "length":
        raise TruncatedResponseError(
            f"OpenAI response truncated (finish_reason={finish_reason})",
            partial_content=content,
            finish_reason=finish_reason,
        )
    return content
