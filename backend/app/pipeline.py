"""
Pipeline module wrapper (re-exports from app.orchestrator.pipeline)
"""

from app.orchestrator.pipeline import (
    run_pipeline,
    STEPS,
    STAGE_PLANNING,
    STAGE_LITERATURE,
    STAGE_WRITING,
    STAGE_DIAGRAM,
    STAGE_FORMATTING,
    STAGE_REVIEWING,
    STAGE_DONE,
    STAGE_ERROR,
)

__all__ = [
    "run_pipeline",
    "STEPS",
    "STAGE_PLANNING",
    "STAGE_LITERATURE",
    "STAGE_WRITING",
    "STAGE_DIAGRAM",
    "STAGE_FORMATTING",
    "STAGE_REVIEWING",
    "STAGE_DONE",
    "STAGE_ERROR",
]
