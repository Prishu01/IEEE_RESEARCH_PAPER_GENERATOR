"""
Phase B Tests — Extended Input Schema, Fact Sheet Propagation & UI Helper Text
"""

from __future__ import annotations

from pathlib import Path
from app.agents.grounding import (
    build_user_allowlist,
    extract_fact_sheet,
    format_fact_sheet_for_prompt,
    is_token_grounded,
)
from app.agents.writer_agent import WriterAgent
from app.schemas.paper import (
    DraftSection,
    LiteratureOutput,
    PaperReference,
    ResearchPaperInput,
    WriterOutput,
)


def test_extended_optional_fields_validate_and_feed_fact_sheet():
    """All 7 new optional fields validate cleanly, populate FactSheet, and appear in Writer prompt."""
    inp = ResearchPaperInput(
        title="Edge Microgrid Fault Classifier",
        problem_statement="Conventional relays fail under low fault currents in inverter-based microgrids.",
        description="A lightweight time-frequency classifier running on edge microcontrollers.",
        technologies=["Python", "PyTorch"],
        dataset="IEEE-39 Bus Fault Traces",
        methodology="Waveforms are sampled and classified via PyTorch as shown in Fig. 1.",
        results=None,
        hardware_components="Raspberry Pi 4B, ADS1115 ADC",
        key_parameters="sampling rate 1.2 kHz, window 64 samples, lr=1e-4",
        num_experiments="5 runs",
        evaluation_metrics="Accuracy, F1-score, detection latency",
        tool_versions="Python 3.10, PyTorch 2.2",
        limitations="Evaluated only on simulated inverter topologies.",
        future_work="Deploy closed-loop hardware-in-the-loop relay testing.",
    )

    fs = extract_fact_sheet(inp)
    assert fs.hardware_components == "Raspberry Pi 4B, ADS1115 ADC"
    assert fs.key_parameters == "sampling rate 1.2 kHz, window 64 samples, lr=1e-4"
    assert fs.num_experiments == "5 runs"
    assert fs.evaluation_metrics == "Accuracy, F1-score, detection latency"
    assert fs.tool_versions == "Python 3.10, PyTorch 2.2"
    assert fs.limitations == "Evaluated only on simulated inverter topologies."
    assert fs.future_work == "Deploy closed-loop hardware-in-the-loop relay testing."

    formatted = format_fact_sheet_for_prompt(fs)
    for snippet in (
        "Raspberry Pi 4B",
        "1.2 kHz",
        "5 runs",
        "F1-score",
        "Python 3.10",
        "simulated inverter topologies",
        "hardware-in-the-loop",
    ):
        assert snippet in formatted

    # All specifics from the 7 new fields are allow-listed and survive Writer grounding
    allowed_norm, allowed_compact = build_user_allowlist(inp)
    for tok in ("Raspberry Pi 4B", "ADS1115", "1.2 kHz", "Python 3.10", "PyTorch 2.2"):
        assert is_token_grounded(tok, allowed_norm, allowed_compact), f"Expected allow-listed: {tok}"

    lit = LiteratureOutput(
        papers=[PaperReference(ref_number=1, title="Relay Protection", authors=["A. Roy"], year=2023, source_api="openalex")],
        query_used=["microgrid"],
    )
    draft = WriterOutput(
        abstract=" ".join(["word"] * 20) + " [TO BE FILLED: accuracy value].",
        index_terms=["microgrid"],
        sections=[
            DraftSection(section_name="I. Introduction", content="Addresses relay blindness [1].", is_placeholder=False),
            DraftSection(section_name="II. Related Work", content="Prior relay studies used wavelets [1].", is_placeholder=False),
            DraftSection(
                section_name="III. Methodology",
                content="As shown in Fig. 1, Python 3.10 and PyTorch 2.2 run on Raspberry Pi 4B with ADS1115 at 1.2 kHz across 5 runs.",
                is_placeholder=False,
            ),
            DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: accuracy value].", is_placeholder=True),
            DraftSection(section_name="VI. Conclusion", content="Concludes design pending hardware-in-the-loop tests.", is_placeholder=False),
        ],
    )
    grounded = WriterAgent()._enforce_grounding(draft, inp, literature=lit)
    meth = grounded.sections[2].content
    for expected in ("Python 3.10", "PyTorch 2.2", "Raspberry Pi 4B", "ADS1115", "1.2 kHz", "5 runs"):
        assert expected in meth, f"User detail from extended field was stripped: {expected} -> {meth}"


def test_num_experiments_accepts_int_and_optional_defaults():
    """Original required fields work with all new fields omitted, and num_experiments coerces ints."""
    minimal = ResearchPaperInput(
        title="Minimal Grounded Pipeline",
        problem_statement="Long enough problem statement with more than twenty characters.",
        description="Long enough project description with more than twenty characters.",
        technologies=["Python"],
        methodology="Long enough methodology description with more than twenty characters.",
        num_experiments=10,
    )
    assert minimal.num_experiments == "10"
    assert minimal.hardware_components is None
    assert minimal.limitations is None


def test_react_form_contains_helper_text_and_new_fields():
    """Verify ProjectForm.jsx defines all 7 optional inputs and exact helper text."""
    root = Path(__file__).resolve().parents[1]
    form_src = (root / "frontend-react" / "src" / "components" / "ProjectForm.jsx").read_text(encoding="utf-8")
    api_src = (root / "frontend-react" / "src" / "services" / "paperApi.js").read_text(encoding="utf-8")

    assert "The more real details you give, the fewer placeholders you get." in form_src
    for field in (
        "hardware_components",
        "key_parameters",
        "num_experiments",
        "evaluation_metrics",
        "tool_versions",
        "limitations",
        "future_work",
    ):
        assert field in form_src, f"{field} missing from ProjectForm.jsx"
        assert field in api_src, f"{field} missing from paperApi.js"
