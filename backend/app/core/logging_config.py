"""
Centralised logging setup with API-key / secret redaction.
"""

import logging
import re
import sys
from typing import Any

from app.core.config import settings

_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{12,}"),
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"([?&](?:key|api_key|token)=)[^&\s]+", re.IGNORECASE),
]


def redact_secrets(text: Any) -> Any:
    """Mask any configured API key or recognizable provider secret pattern in `text`."""
    if not isinstance(text, str) or not text:
        return text

    out = text
    for attr in (
        "groq_api_key",
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "semantic_scholar_api_key",
    ):
        val = getattr(settings, attr, "") or ""
        if len(val) >= 6 and val in out:
            out = out.replace(val, "[REDACTED]")

    out = _SECRET_PATTERNS[0].sub("[REDACTED]", out)
    out = _SECRET_PATTERNS[1].sub("[REDACTED]", out)
    out = _SECRET_PATTERNS[2].sub("[REDACTED]", out)
    out = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", out)
    out = _SECRET_PATTERNS[4].sub(r"\1[REDACTED]", out)
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts API keys from log messages and format arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(redact_secrets(a) for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: redact_secrets(v) for k, v in record.args.items()}
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


def setup_logging() -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Reconfigure stdout in place for UTF-8 without wrapping/detaching streams
    # (which breaks pytest's CaptureIO tempfile during test runs).
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass

    logging.basicConfig(
        stream=sys.stdout,
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    secret_filter = SecretRedactingFilter()
    root_logger = logging.getLogger()
    root_logger.addFilter(secret_filter)
    for handler in root_logger.handlers:
        handler.addFilter(secret_filter)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
