"""
Base class for all agents.
"""

import logging
import time
from typing import Any


class BaseAgent:
    """Every agent inherits from this class."""

    name: str = "BaseAgent"

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"agents.{self.name}")

    def log(self, message: str) -> None:
        self.logger.info("[%s] %s", self.name, message)

    def _timed(self, label: str):
        """Context manager for timing a block."""
        class _Timer:
            def __init__(self_, lbl):
                self_._lbl = lbl
            def __enter__(self_):
                self_._start = time.perf_counter()
                return self_
            def __exit__(self_, *_):
                elapsed = time.perf_counter() - self_._start
                self.log(f"{self_._lbl} completed in {elapsed:.2f}s")
        return _Timer(label)
