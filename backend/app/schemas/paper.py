"""
Pydantic schemas for input/output of the paper generation pipeline.
"""

from __future__ import annotations

from typing import Optional, List
from pydantic import BaseModel, Field


# ── Input ──────────────────────────────────────────────────────────────────────

class ResearchPaperInput(BaseModel):
    title: str = Field(
        ...,
        min_length=5,
        max_length=300,
        description="Title of the proposed research paper",
    )
    problem_statement: str = Field(
        ...,
        min_length=20,
        description="Problem the research aims to solve",
    )
    description: str = Field(
        ...,
        min_length=20,
        description="Background and objectives of the research",
    )
    technologies: List[str] = Field(
        ...,
        min_length=1,
        description="Technologies, frameworks, or algorithms used",
    )
    dataset: Optional[str] = Field(
        default=None,
        description="Dataset details, if applicable",
    )
    methodology: str = Field(
        ...,
        min_length=20,
        description="Methods and experimental approach",
    )
    results: Optional[str] = Field(
        default=None,
        description="Actual findings; leave empty if experiments are incomplete",
    )
    target_venue: Optional[str] = Field(
        default=None,
        description="Target IEEE journal or conference, if known",
    )
    author_names: Optional[str] = Field(
        default=None,
        description="Author name(s) for the paper, e.g. 'Rishu Pandey, Jane Doe'",
    )
    affiliation: Optional[str] = Field(
        default=None,
        description="Department and institution, e.g. 'Dept. of CS, XYZ University'",
    )


# ── Intermediate: Planner ──────────────────────────────────────────────────────

class IEEESectionPlan(BaseModel):
    section_name: str
    guidance: str          # what the Writer should cover in this section
    placeholder: bool = False  # True when user data is missing


class PlannerOutput(BaseModel):
    sections: List[IEEESectionPlan]
    search_queries: List[str]
    index_terms: List[str]
    missing_info_flags: List[str]


# ── Intermediate: Literature ───────────────────────────────────────────────────

class PaperReference(BaseModel):
    ref_number: int
    title: str
    authors: List[str]
    venue: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    abstract: Optional[str] = None
    source_api: str


class LiteratureOutput(BaseModel):
    papers: List[PaperReference]
    query_used: List[str]


# ── Intermediate: Writer ───────────────────────────────────────────────────────

class DraftSection(BaseModel):
    section_name: str
    content: str             # drafted text with [n] citations
    is_placeholder: bool = False


class WriterOutput(BaseModel):
    sections: List[DraftSection]
    abstract: str
    index_terms: List[str]


# ── Intermediate: Reviewer ────────────────────────────────────────────────────

class ReviewWarning(BaseModel):
    severity: str            # "error" | "warning" | "info"
    message: str


class ReviewerOutput(BaseModel):
    passed: bool
    warnings: List[ReviewWarning]


class FigureItem(BaseModel):
    id: str = "fig1"
    caption: str
    image_path: Optional[str] = None
    url: Optional[str] = None


# ── Final response ─────────────────────────────────────────────────────────────

class GeneratedPaperResponse(BaseModel):
    paper_id: str
    title: str
    abstract: str
    index_terms: List[str]
    sections: List[DraftSection]
    references: List[PaperReference]
    reviewer_report: ReviewerOutput
    docx_url: Optional[str] = None
    latex_url: Optional[str] = None
    pdf_url: Optional[str] = None
    figure: Optional[FigureItem] = None


# ── History ───────────────────────────────────────────────────────────────────

class PaperHistoryItem(BaseModel):
    paper_id: str
    title: str
    created_at: str
    docx_url: Optional[str] = None
    pdf_url: Optional[str] = None
