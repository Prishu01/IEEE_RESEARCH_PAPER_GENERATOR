"""
Centralised logging setup.
"""

import io
import logging
import sys
from app.core.config import settings


def setup_logging() -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Wrap stdout in a UTF-8 writer so LLM output containing Unicode characters
    # (e.g. non-breaking hyphens \u2011) doesn't crash the cp1252 Windows handler.
    utf8_stdout = io.TextIOWrapper(
        sys.stdout.buffer,
        encoding="utf-8",
        errors="backslashreplace",
        line_buffering=True,
    ) if hasattr(sys.stdout, "buffer") else sys.stdout

    logging.basicConfig(
        stream=utf8_stdout,
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
