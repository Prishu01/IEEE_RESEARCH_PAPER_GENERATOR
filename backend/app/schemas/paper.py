"""
Pydantic schemas for input/output of the paper generation pipeline.
"""

from __future__ import annotations

from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


# ── Input ──────────────────────────────────────────────────────────────────────

class AuthorInfo(BaseModel):
    name: Optional[str] = Field(default=None, description="Full author name")
    department: Optional[str] = Field(
        default=None,
        description="Author department or school, e.g. 'School of Computer Science'",
    )
    institution: Optional[str] = Field(
        default=None,
        description="University, institute, or organization name",
    )
    city: Optional[str] = Field(
        default=None,
        description="City of the institution",
    )
    country: Optional[str] = Field(
        default=None,
        description="Country of the institution",
    )
    email: Optional[str] = Field(
        default=None,
        description="Author email or ORCID identifier",
    )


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
    authors: Optional[List[AuthorInfo]] = Field(
        default=None,
        description="Structured list of authors for IEEE multi-author block",
    )
    acknowledgment: Optional[str] = Field(
        default=None,
        description="Optional Acknowledgment section text",
    )
    hardware_components: Optional[str] = Field(
        default=None,
        description="Hardware, boards, sensors, or compute components used",
    )
    key_parameters: Optional[str] = Field(
        default=None,
        description="Key parameters, hyperparameters, or system settings",
    )
    num_experiments: Optional[str] = Field(
        default=None,
        description="Number of experiments, runs, folds, or trials",
    )
    evaluation_metrics: Optional[str] = Field(
        default=None,
        description="Evaluation metrics tracked (e.g. accuracy, F1-score, RMSE)",
    )
    tool_versions: Optional[str] = Field(
        default=None,
        description="Tools or software versions (e.g. Python 3.10, PyTorch 2.2)",
    )
    limitations: Optional[str] = Field(
        default=None,
        description="Known constraints or study limitations",
    )
    future_work: Optional[str] = Field(
        default=None,
        description="Planned extensions or future work directions",
    )
    diagram_type: str = Field(
        default="architecture",
        description="Preferred diagram style: architecture | flowchart | data_flow | sequence",
    )
    diagram_types: Optional[List[str]] = Field(
        default=None,
        description="List of diagram styles to generate (0-4 of: architecture, flowchart, data_flow, sequence)",
    )

    @field_validator("diagram_type", mode="before")
    @classmethod
    def _normalize_diagram_type(cls, v):
        allowed = {"architecture", "flowchart", "data_flow", "sequence"}
        norm = str(v or "architecture").strip().lower().replace("-", "_").replace(" ", "_")
        return norm if norm in allowed else "architecture"

    @field_validator("diagram_types", mode="before")
    @classmethod
    def _normalize_diagram_types(cls, v):
        if v is None:
            return None
        allowed = {"architecture", "flowchart", "data_flow", "sequence"}
        raw_items = v if isinstance(v, (list, tuple, set)) else [v]
        cleaned: List[str] = []
        seen: set[str] = set()
        for item in raw_items:
            norm = str(item or "").strip().lower().replace("-", "_").replace(" ", "_")
            if norm in allowed and norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return cleaned

    def resolved_diagram_types(self) -> List[str]:
        """Return explicit diagram_types selection when provided (including []), else fallback to single diagram_type."""
        if self.diagram_types is not None:
            return list(self.diagram_types)
        return [self.diagram_type] if self.diagram_type else []

    @field_validator("num_experiments", mode="before")
    @classmethod
    def _coerce_num_experiments(cls, v):
        if v is None:
            return None
        return str(v)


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
    user_edited: bool = False


class WriterOutput(BaseModel):
    sections: List[DraftSection]
    abstract: str
    index_terms: List[str]


# ── Intermediate: Reviewer ────────────────────────────────────────────────────

class ReviewWarning(BaseModel):
    severity: str            # "error" | "warning" | "info"
    message: str
    section: Optional[str] = None


class ReviewerOutput(BaseModel):
    passed: bool
    warnings: List[ReviewWarning]


class FigureItem(BaseModel):
    id: str = "fig1"
    caption: str
    image_path: Optional[str] = None
    url: Optional[str] = None
    section_name: str = "III. Methodology"
    figure_number: int = 1
    is_diagram: bool = False
    span_columns: bool = False


# ── Final response ─────────────────────────────────────────────────────────────

class FlaggedSentence(BaseModel):
    section_name: str
    sentence: str
    tier: str = "high_overlap"
    ngram_overlap: float = 0.0
    matched_ngrams: int = 0
    semantic_score: float = 0.0
    matched_ref_number: Optional[int] = None
    matched_ref_title: str = ""
    reason: str = ""


class SectionSimilarityReport(BaseModel):
    section_name: str
    total_sentences: int = 0
    flagged_count: int = 0
    similar_topic_count: int = 0
    max_ngram_overlap: float = 0.0
    max_semantic_score: float = 0.0
    flagged_sentences: List[FlaggedSentence] = Field(default_factory=list)
    similar_topic_sentences: List[FlaggedSentence] = Field(default_factory=list)


class SimilarityReport(BaseModel):
    method_used: str
    disclaimer: str
    total_flagged: int = 0
    total_similar_topic: int = 0
    sections: List[SectionSimilarityReport] = Field(default_factory=list)
    flagged_sentences: List[FlaggedSentence] = Field(default_factory=list)
    similar_topic_sentences: List[FlaggedSentence] = Field(default_factory=list)


class ParaphraseSentenceRequest(BaseModel):
    section_name: str = Field(..., min_length=2)
    sentence: str = Field(..., min_length=5)


class GeneratedPaperResponse(BaseModel):
    paper_id: str
    title: str
    abstract: str
    index_terms: List[str]
    sections: List[DraftSection]
    references: List[PaperReference]
    reviewer_report: ReviewerOutput
    similarity_report: Optional[SimilarityReport] = None
    docx_url: Optional[str] = None
    latex_url: Optional[str] = None
    pdf_url: Optional[str] = None
    markdown_url: Optional[str] = None
    figure: Optional[FigureItem] = None
    figures: List[FigureItem] = Field(default_factory=list)
    diagram_spec: Optional[dict] = None
    storage_mode: str = "temporary"
    pdf_method: str = "reportlab"
    pdf_fallback_reason: Optional[str] = None
    original_abstract: Optional[str] = None
    original_sections: Optional[List[DraftSection]] = None


class PaperUpdateRequest(BaseModel):
    abstract: Optional[str] = None
    sections: Optional[List[DraftSection]] = None
    index_terms: Optional[List[str]] = None
    edited_sections: Optional[List[str]] = None


class RegenerateSectionRequest(BaseModel):
    section_name: str = Field(..., min_length=2)


class FigureOrderItem(BaseModel):
    id: str
    caption: Optional[str] = None
    section_name: Optional[str] = None


class FiguresReorderRequest(BaseModel):
    figures: List[FigureOrderItem]


class DiagramSpecUpdate(BaseModel):
    caption: Optional[str] = None
    diagram_type: str = "architecture"
    nodes: List[dict] = Field(..., min_length=1, max_length=10)
    edges: List[dict] = Field(default_factory=list, max_length=14)


# ── History ───────────────────────────────────────────────────────────────────

class PaperHistoryItem(BaseModel):
    paper_id: str
    title: str
    created_at: str
    docx_url: Optional[str] = None
    pdf_url: Optional[str] = None
