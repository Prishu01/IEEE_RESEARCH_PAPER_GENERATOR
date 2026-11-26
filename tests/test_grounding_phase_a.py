"""
Phase A Regression Tests — Domain-Independent Grounding Refinements
───────────────────────────────────────────────────────────────────
Covers items 1–5 from Phase A:
  1. Author names: cited sentence authors & "X et al." matching any listed ref survive;
     unknown authors become [TO BE FILLED: author name] (never "tool").
  2. Metric words (F1-score, F1-scores, F-measure, R-squared, top-1, mAP, precision, recall)
     are never treated as model identifiers.
  3. Unicode dashes (U+2010..U+2013, U+2212) normalize to "-" case-insensitively on both sides.
  4. Adjacent placeholders merge cleanly and use fitting contextual labels.
  5. Fact-sheet coverage emits a Reviewer warning listing missing technologies/dataset/metrics.
"""

from __future__ import annotations

import asyncio
import re

from app.agents.grounding import merge_adjacent_placeholders, normalize_unicode_text
from app.agents.reviewer_agent import ReviewerAgent
from app.agents.writer_agent import WriterAgent
from app.schemas.paper import (
    DraftSection,
    LiteratureOutput,
    PaperReference,
    ResearchPaperInput,
    WriterOutput,
)


def _base_input(**overrides) -> ResearchPaperInput:
    defaults = dict(
        title="Edge Sensor Monitoring Pipeline",
        problem_statement="Manual inspection misses transient anomalies in remote deployments.",
        description="Lightweight signal processing workflow for automated anomaly screening.",
        technologies=["Python"],
        dataset=None,
        methodology="Signals are sampled and processed as illustrated in Fig. 1.",
        results=None,
    )
    defaults.update(overrides)
    return ResearchPaperInput(**defaults)


def _wrap_draft(rw_text: str, meth_text: str = "Uses Python as shown in Fig. 1.", impl_text: str = "Implemented in Python.") -> WriterOutput:
    return WriterOutput(
        abstract=" ".join(["summary"] * 150) + ". Uses Python. Evaluation remains [TO BE FILLED: metric value].",
        index_terms=["monitoring", "IEEE"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Remote deployments need automated screening [1].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content=rw_text, is_placeholder=False),
            DraftSection(section_name="III. Methodology", content=meth_text, is_placeholder=False),
            DraftSection(section_name="IV. Implementation", content=impl_text, is_placeholder=False),
            DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: metric value].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Summarizes the Python workflow awaiting [TO BE FILLED: evaluation].", is_placeholder=False),
        ],
    )


def test_phase_a_1_author_names_preserved_and_unknown_never_labeled_tool():
    """Cited authors and 'X et al.' matching any listed reference survive; unknown author gets author label."""
    inp = _base_input()
    lit = LiteratureOutput(
        papers=[
            PaperReference(ref_number=1, title="Time-Frequency Grid Protection", authors=["A. Bzikha"], year=2023, source_api="openalex"),
            PaperReference(ref_number=2, title="Microgrid Relay Coordination", authors=["R. Dorale", "M. Chen"], year=2022, source_api="crossref"),
            PaperReference(ref_number=3, title="Hybrid Signal Analytics", authors=["P. Lakshay"], year=2024, source_api="arxiv"),
        ],
        query_used=["grid"],
    )
    rw = (
        "Prior spectrogram detection was shown by Bzikha [1] and extended by Lakshay [3]. "
        "Related adaptive relays were studied by Dorale et al. for distributed microgrids. "
        "Unverified work by Zyxwv et al. was also mentioned without a listing."
    )
    draft = _wrap_draft(rw)

    rev_before = asyncio.run(ReviewerAgent().run(draft, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp))
    errs = [w.message for w in rev_before.warnings if w.severity == "error"]
    assert any("Zyxwv" in m for m in errs)
    assert not any(name in m for name in ("Bzikha", "Dorale", "Lakshay") for m in errs), f"Known authors flagged: {errs}"

    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    rw_out = grounded.sections[1].content
    assert "Bzikha [1]" in rw_out
    assert "Lakshay [3]" in rw_out
    assert "Dorale et al." in rw_out
    assert "Zyxwv" not in rw_out
    assert "[TO BE FILLED: author name]" in rw_out
    assert "tool" not in rw_out.lower(), f"Person name wrongly replaced with tool label: {rw_out}"


def test_phase_a_2_metric_words_not_flagged_as_model_ids():
    """Metric vocabulary (F1-score, F1-scores, F-measure, R-squared, top-1, mAP, precision, recall) survives untouched."""
    inp = _base_input()
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Evaluation Benchmarks", authors=["A. Lee"], year=2023, source_api="openalex")],
        query_used=["eval"],
    )
    meth = (
        "In Fig. 1, Python prepares outputs for future evaluation using F1-score, F1-scores, "
        "F-measure, R-squared, top-1, mAP, precision, and recall."
    )
    draft = _wrap_draft("Prior evaluation protocols used standard metrics [1].", meth_text=meth)

    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    assert grounded.sections[2].content == meth

    rev = asyncio.run(ReviewerAgent().run(grounded, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp))
    errs = [w.message for w in rev.warnings if w.severity == "error"]
    assert not errs, f"Metric vocabulary false-positive errors: {errs}"


def test_phase_a_3_unicode_hyphen_normalization_case_insensitive():
    """U+2010..U+2013 and U+2212 normalize to '-' case-insensitively between user input and draft."""
    raw = "A\u2010B\u2011C\u2012D\u2013E\u2212F"
    assert normalize_unicode_text(raw) == "A-B-C-D-E-F"

    inp = _base_input(
        technologies=["Python", "ResNet\u201350", "all\u2010MiniLM\u2012L6\u2212v2"],
        dataset="MIT\u2011BIH Arrhythmia Database",
        methodology="Data from MIT-BIH Arrhythmia Database is processed with ResNet-50 and Python at 360\u2011Hz in Fig. 1.",
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Cardiac Signals", authors=["A. Rao"], year=2022, source_api="openalex")],
        query_used=["ecg"],
    )
    meth = (
        "In Fig. 1, python embeds text via ALL-MINILM-L6-V2 and classifies mit-bih arrhythmia database "
        "waveforms using resnet\u201150 at 360-Hz."
    )
    draft = _wrap_draft("Prior cardiac classification used machine learning [1].", meth_text=meth)

    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    meth_out = grounded.sections[2].content
    assert "[TO BE FILLED:" not in meth_out, f"Unicode/case-normalized user facts replaced: {meth_out}"
    assert "\u2011" not in meth_out

    rev = asyncio.run(ReviewerAgent().run(grounded, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp))
    errs = [w.message for w in rev.warnings if w.severity == "error"]
    assert not errs, f"Unicode/case-normalized facts flagged: {errs}"


def test_phase_a_4_adjacent_placeholders_merge_with_fitting_labels():
    """Adjacent placeholders merge cleanly and use contextual labels (hardware specification, tool name, metric value)."""
    merged = merge_adjacent_placeholders("Built on an [TO BE FILLED: frequency value] [TO BE FILLED: hardware specification] board.")
    assert merged == "Built on a [TO BE FILLED: frequency value and hardware specification] board."

    # Singular label kept after 'a'/'an' + redundant noun deduped after placeholder
    assert (
        merge_adjacent_placeholders("Uses an [TO BE FILLED: hardware specification] [TO BE FILLED: hardware specification] board.")
        == "Uses a [TO BE FILLED: hardware specification] board."
    )
    assert (
        merge_adjacent_placeholders("Achieved [TO BE FILLED: accuracy value] accuracy at [TO BE FILLED: latency value] latency.")
        == "Achieved [TO BE FILLED: accuracy value] at [TO BE FILLED: latency value]."
    )

    inp = _base_input(technologies=["Python"])
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Sensor Telemetry", authors=["K. Tan"], year=2023, source_api="openalex")],
        query_used=["sensor"],
    )
    impl = (
        "Prototyped on an Arduino Uno board via a 2.4 GHz RF module with Docker and Kubernetes, "
        "reaching F1 of 0.94 and 98.1% accuracy."
    )
    draft = _wrap_draft("Prior systems used wireless modules [1].", impl_text=impl)

    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    impl_out = grounded.sections[3].content
    assert not re.search(r"\](?:\s*,?\s*(?:and|or)?\s*)\[TO BE FILLED:", impl_out), (
        f"Adjacent placeholders survived: {impl_out}"
    )
    assert "a [TO BE FILLED: hardware specification] board" in impl_out
    assert "[TO BE FILLED: tool names]" in impl_out
    assert "accuracy value]" in impl_out
    assert "accuracy value] accuracy" not in impl_out


def test_phase_a_6_version_stripping_listed_vs_unlisted_tool():
    """Listed tool preserves name while stripping invented version; unlisted 'Tool X.Y' is replaced in full."""
    inp = _base_input(technologies=["Python"])
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Telemetry", authors=["A. Lee"], year=2023, source_api="arxiv")],
        query_used=["telemetry"],
    )
    impl = "Implemented with Python 3.10 and TensorFlow 2.12 on local compute."
    draft = _wrap_draft("Prior work ran pipelines [1].", impl_text=impl)

    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    impl_out = grounded.sections[3].content
    assert impl_out == "Implemented with Python and [TO BE FILLED: tool name] on local compute."
    assert "TensorFlow" not in impl_out
    assert "3.10" not in impl_out
    assert "2.12" not in impl_out


def test_phase_a_5_fact_sheet_coverage_warns_only_when_missing():
    """Reviewer emits a warning listing missing user technologies, dataset, or stated metric values."""
    inp = _base_input(
        technologies=["Python", "FAISS", "FastAPI"],
        dataset="University Handbook PDFs",
        methodology="Python and FAISS index University Handbook PDFs at 100 ms target latency as shown in Fig. 1.",
    )
    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Retrieval", authors=["B. Roy"], year=2023, source_api="arxiv")],
        query_used=["retrieval"],
    )

    incomplete = _wrap_draft(
        "Prior retrieval used vector search [1].",
        meth_text="Python indexes documents as shown in Fig. 1.",
        impl_text="Built with Python.",
    )
    rev_missing = asyncio.run(ReviewerAgent().run(incomplete, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp))
    cov_warnings = [w for w in rev_missing.warnings if w.severity == "warning" and "Fact-sheet coverage" in w.message]
    assert len(cov_warnings) == 1
    msg = cov_warnings[0].message
    for expected in ("FAISS", "FastAPI", "University Handbook PDFs", "100 ms"):
        assert expected in msg, f"Expected '{expected}' in coverage warning: {msg}"

    complete = _wrap_draft(
        "Prior retrieval used vector search [1].",
        meth_text="Python and FAISS index University Handbook PDFs targeting 100 ms latency in Fig. 1.",
        impl_text="Built with Python, FAISS, and FastAPI.",
    )
    rev_complete = asyncio.run(ReviewerAgent().run(complete, lit, figure={"id": "fig1", "caption": "Arch"}, input_data=inp))
    assert not [w for w in rev_complete.warnings if "Fact-sheet coverage" in w.message]
