"""
Phase G Tests — Similarity Check (Offline 6-Gram + Gemini/TF-IDF Cosine),
Disclaimer Integrity, and Flagged Sentence Paraphrase Endpoint
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import docx
from fastapi.testclient import TestClient

import main
from app.schemas.paper import (
    DraftSection,
    GeneratedPaperResponse,
    PaperReference,
    ResearchPaperInput,
    ReviewerOutput,
)
from app.services import paper_store
from app.services.similarity import SIMILARITY_DISCLAIMER, compute_similarity_report


def test_copied_sentence_flagged_and_original_not_flagged_offline():
    """Offline 6-gram + TF-IDF cosine flags a copied sentence while leaving original sentences unflagged."""
    refs = [
        PaperReference(
            ref_number=1,
            title="Industrial Wireless Sensor Packet Screening",
            abstract=(
                "Edge sensor telemetry nodes frequently experience packet drop during "
                "wireless interference bursts across industrial deployments."
            ),
            authors=["A. Rao"],
            year=2023,
            source_api="openalex",
        ),
        PaperReference(
            ref_number=2,
            title="Low-Power Transformer Compression",
            abstract="Quantizing multi-head attention weights reduces memory footprint on microcontrollers.",
            authors=["B. Lin"],
            year=2024,
            source_api="arxiv",
        ),
    ]
    copied = (
        "Edge sensor telemetry nodes frequently experience packet drop during "
        "wireless interference bursts across industrial deployments [1]."
    )
    original = (
        "Our modular FastAPI service stores structured CSV records inside local tables "
        "for downstream batch inspection."
    )
    sections = [
        DraftSection(section_name="I. Introduction", content=f"{copied} {original}", is_placeholder=False),
        DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: accuracy value].", is_placeholder=True),
    ]
    report = asyncio.run(
        compute_similarity_report(
            "This draft presents a telemetry ingestion tool for local operators.",
            sections,
            refs,
            allow_embeddings=False,
        )
    )

    assert report.disclaimer == SIMILARITY_DISCLAIMER
    assert "6-gram" in report.method_used
    assert "TF-IDF cosine" in report.method_used
    assert report.total_flagged == 1
    assert len(report.flagged_sentences) == 1
    flagged = report.flagged_sentences[0]
    assert flagged.section_name == "I. Introduction"
    assert flagged.sentence == copied
    assert flagged.matched_ref_number == 1
    assert flagged.matched_ngrams >= 3
    assert flagged.ngram_overlap >= 0.25
    assert all(original not in f.sentence for f in report.flagged_sentences)


def test_gemini_embeddings_used_when_available_and_falls_back_on_error():
    """Gemini embeddings drive semantic similarity when enabled, and errors fall back cleanly to TF-IDF."""
    refs = [
        PaperReference(
            ref_number=1,
            title="Automated Urban Traffic Counting",
            abstract="Roadside millimeter-wave counters aggregate multi-lane vehicle velocities continuously.",
            authors=["C. Park"],
            year=2022,
            source_api="crossref",
        ),
    ]
    # Zero 6-gram lexical overlap, so only semantic similarity can flag s1
    s1 = "Street-level radar units summarize highway automobile speeds across adjacent corridors."
    s2 = "Separate laboratory checklists track hardware cable labels before field installation."
    sections = [
        DraftSection(section_name="II. Related Work", content=f"{s1} {s2}", is_placeholder=False),
    ]

    # Orders sent to embed_content: [abstract(0), s1(1), s2(2), ref1(3)]
    fake_vectors = [
        SimpleNamespace(values=[0.0, 1.0, 0.0]),  # abstract
        SimpleNamespace(values=[1.0, 0.0, 0.0]),  # s1 -> cosine 1.0 with ref1
        SimpleNamespace(values=[0.0, 1.0, 0.0]),  # s2 -> cosine 0.0 with ref1
        SimpleNamespace(values=[1.0, 0.0, 0.0]),  # ref1
    ]
    fake_models = SimpleNamespace(embed_content=AsyncMock(return_value=SimpleNamespace(embeddings=fake_vectors)))
    fake_client = SimpleNamespace(aio=SimpleNamespace(models=fake_models))

    with patch("app.services.similarity.settings.gemini_api_key", "AIzaTestKeyForSimilarity12345"), \
         patch("google.genai.Client", return_value=fake_client):
        emb_report = asyncio.run(
            compute_similarity_report(
                "Completely distinct overview text.",
                sections,
                refs,
                allow_embeddings=True,
            )
        )

    assert "Gemini embeddings" in emb_report.method_used
    assert emb_report.total_flagged == 1
    assert emb_report.flagged_sentences[0].sentence == s1
    assert emb_report.flagged_sentences[0].semantic_score >= 0.99

    # Error path must fall back cleanly to TF-IDF cosine without raising
    failing_models = SimpleNamespace(embed_content=AsyncMock(side_effect=RuntimeError("429 quota exceeded")))
    failing_client = SimpleNamespace(aio=SimpleNamespace(models=failing_models))
    with patch("app.services.similarity.settings.gemini_api_key", "AIzaTestKeyForSimilarity12345"), \
         patch("app.services.similarity.asyncio.sleep", new_callable=AsyncMock) as m_sleep, \
         patch("google.genai.Client", return_value=failing_client):
        fb_report = asyncio.run(
            compute_similarity_report(
                "Completely distinct overview text.",
                sections,
                refs,
                allow_embeddings=True,
            )
        )

    assert "TF-IDF cosine" in fb_report.method_used
    assert fb_report.total_flagged == 0
    assert failing_models.embed_content.call_count == 3
    assert [c.args[0] for c in m_sleep.call_args_list] == [1.0, 2.0]


def test_gemini_embeddings_backoff_retries_on_429_and_uses_only_gemini_embedding_001():
    """Transient HTTP 429 retries with backoff on gemini-embedding-001 and never uses deprecated text-embedding-004."""
    refs = [
        PaperReference(
            ref_number=1,
            title="Automated Urban Traffic Counting",
            abstract="Roadside millimeter-wave counters aggregate multi-lane vehicle velocities continuously.",
            authors=["C. Park"],
            year=2022,
            source_api="crossref",
        ),
    ]
    s1 = "Street-level radar units summarize highway automobile speeds across adjacent corridors."
    sections = [DraftSection(section_name="II. Related Work", content=s1, is_placeholder=False)]

    fake_vectors = [
        SimpleNamespace(values=[0.0, 1.0]),  # abstract
        SimpleNamespace(values=[1.0, 0.0]),  # s1
        SimpleNamespace(values=[1.0, 0.0]),  # ref1
    ]
    seen_models: list[str] = []
    attempts = 0

    async def fake_embed_content(model=None, contents=None, **kwargs):
        nonlocal attempts
        attempts += 1
        seen_models.append(model)
        if attempts < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return SimpleNamespace(embeddings=fake_vectors)

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(embed_content=fake_embed_content)))
    with patch("app.services.similarity.settings.gemini_api_key", "AIzaTestKeyForSimilarity12345"), \
         patch("app.services.similarity.asyncio.sleep", new_callable=AsyncMock) as m_sleep, \
         patch("google.genai.Client", return_value=fake_client):
        rep = asyncio.run(
            compute_similarity_report(
                "Completely distinct overview text.",
                sections,
                refs,
                allow_embeddings=True,
            )
        )

    assert attempts == 3
    assert seen_models == ["gemini-embedding-001"] * 3
    assert "text-embedding-004" not in seen_models
    assert [c.args[0] for c in m_sleep.call_args_list] == [1.0, 2.0]
    assert "gemini-embedding-001" in rep.method_used
    assert rep.total_flagged == 1


def test_paraphrase_endpoint_replaces_only_target_keeps_user_edits_and_refreshes_exports():
    """POST /paraphrase-sentence rewrites one flagged sentence, grounds it, preserves user edits, and updates exports."""
    paper_id = str(uuid.uuid4())
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id

    copied = (
        "Edge sensor telemetry nodes frequently experience packet drop during "
        "wireless interference bursts across industrial deployments [1]."
    )
    inp = ResearchPaperInput(
        title="Grounded FastAPI Telemetry Pipeline",
        problem_statement="Factory sensor streams lose telemetry frames under radio interference.",
        description="A FastAPI ingestion tool for edge telemetry logs.",
        technologies=["FastAPI", "Python"],
        dataset="FactoryTrace-20",
        methodology="FastAPI validates telemetry CSV records cleanly.",
    )
    refs = [
        PaperReference(
            ref_number=1,
            title="Industrial Wireless Sensor Packet Screening",
            abstract=(
                "Edge sensor telemetry nodes frequently experience packet drop during "
                "wireless interference bursts across industrial deployments."
            ),
            authors=["A. Rao"],
            year=2023,
            source_api="openalex",
        ),
    ]
    sections = [
        DraftSection(section_name="I. Introduction", content=copied, is_placeholder=False),
        DraftSection(section_name="III. Methodology", content="FastAPI validates FactoryTrace-20 cleanly.", is_placeholder=False),
        DraftSection(
            section_name="IV. Results and Discussion",
            content="User benchmark recorded validation accuracy 91.2% on FactoryTrace-20.",
            is_placeholder=False,
            user_edited=True,
        ),
        DraftSection(section_name="V. Conclusion", content="Summarizes grounded pipeline.", is_placeholder=False),
    ]
    resp = GeneratedPaperResponse(
        paper_id=paper_id,
        title=inp.title,
        abstract=" ".join(["summary"] * 100) + ". Uses FastAPI and Python [1].",
        index_terms=["FastAPI", "Python"],
        sections=sections,
        references=refs,
        reviewer_report=ReviewerOutput(passed=True, warnings=[]),
        storage_mode="temporary",
    )
    asyncio.run(
        paper_store.save_paper_record(
            paper_id,
            {
                "paper_id": paper_id,
                "title": inp.title,
                "input_data": inp.model_dump(),
                "paper": resp.model_dump(),
                "original_abstract": resp.abstract,
                "original_sections": [s.model_dump() for s in sections],
                "all_references": [r.model_dump() for r in refs],
            },
        )
    )

    async def fake_chat_complete(**kwargs):
        # Deliberately include an unlisted library & invented metric so grounding proves active on paraphrase
        return "Factory telemetry collectors face connectivity interruptions in FastAPI deployments using Redis at 98.5% [1]."

    try:
        with patch("app.services.paper_store.get_db", return_value=None), \
             patch("app.agents.writer_agent.chat_complete", side_effect=fake_chat_complete), \
             patch("app.services.similarity._is_real_key", return_value=False):
            client = TestClient(main.app)
            res = client.post(
                f"/papers/{paper_id}/paraphrase-sentence",
                json={"section_name": "I. Introduction", "sentence": copied},
            )
            assert res.status_code == 200, res.text
            body = res.json()

            intro_text = body["sections"][0]["content"]
            assert copied not in intro_text
            assert "Factory telemetry collectors" in intro_text
            # Hallucinated Redis & 98.5% stripped by Fact Sheet grounding on paraphrase!
            assert "Redis" not in intro_text
            assert "98.5%" not in intro_text

            # User edit in Results survives completely untouched
            results_sec = body["sections"][2]
            assert results_sec["user_edited"] is True
            assert "validation accuracy 91.2%" in results_sec["content"]

            # Similarity report updated & 0 flagged remaining
            sim = body["similarity_report"]
            assert sim["total_flagged"] == 0
            assert sim["disclaimer"] == SIMILARITY_DISCLAIMER
            assert "TF-IDF cosine" in sim["method_used"]

            # All 4 exported formats contain the paraphrased intro & user edit
            doc = docx.Document(str(out_dir / f"{paper_id}.docx"))
            doc_text = "\n".join(p.text for p in doc.paragraphs)
            assert "Factory telemetry collectors" in doc_text
            assert "validation accuracy 91.2%" in doc_text
            assert "Factory telemetry collectors" in (out_dir / f"{paper_id}.tex").read_text(encoding="utf-8")
            assert "validation accuracy 91.2%" in (out_dir / f"{paper_id}.md").read_text(encoding="utf-8")
    finally:
        paper_store.clear_memory_store()
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)


def test_gemini_embeddings_daily_quota_fails_fast_without_backoff():
    """Daily PerDay quota 429 fails fast on attempt 1 without sleeping, falling back to TF-IDF."""
    refs = [
        PaperReference(
            ref_number=1,
            title="Adaptive Low-Power Soil Moisture Telemetry Networks",
            abstract="Capacitive soil moisture sensors reduce irrigation groundwater waste across smallholder fields.",
            authors=["A. Rao"],
            year=2023,
            source_api="openalex",
        ),
    ]
    sections = [
        DraftSection(
            section_name="I. Introduction",
            content="Wireless nodes measure soil humidity and transmit gateway packets periodically.",
            is_placeholder=False,
        )
    ]
    daily_exc = RuntimeError(
        "429 RESOURCE_EXHAUSTED: EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"
    )
    failing_models = SimpleNamespace(embed_content=AsyncMock(side_effect=daily_exc))
    failing_client = SimpleNamespace(aio=SimpleNamespace(models=failing_models))

    with patch("app.services.similarity.settings.gemini_api_key", "AIzaTestKeyForSimilarity12345"), \
         patch("app.services.similarity.asyncio.sleep", new_callable=AsyncMock) as m_sleep, \
         patch("google.genai.Client", return_value=failing_client):
        report = asyncio.run(
            compute_similarity_report(
                "",
                sections,
                refs,
                allow_embeddings=True,
            )
        )

    assert "TF-IDF" in report.method_used
    assert failing_models.embed_content.call_count == 1
    assert m_sleep.call_count == 0


def test_calibrated_two_tier_similarity_classification_and_wording():
    """Calibrated two-tier thresholds separate high overlap, informational similar topic, and unrelated originals."""
    ref = PaperReference(
        ref_number=1,
        title="Adaptive Low-Power Soil Moisture Telemetry Networks",
        abstract=(
            "Capacitive soil moisture sensors distributed across smallholder agricultural fields "
            "reduce irrigation groundwater waste by adapting valve actuation intervals according "
            "to seasonal evapotranspiration patterns and wireless gateway acknowledgments."
        ),
        authors=["K. Devi"],
        year=2024,
        source_api="openalex",
    )
    copied = (
        "Capacitive soil moisture sensors distributed across smallholder agricultural fields "
        "reduce irrigation groundwater waste by adapting valve actuation intervals according "
        "to seasonal evapotranspiration patterns and wireless gateway acknowledgments."
    )
    light_paraphrase = (
        "Capacitive soil humidity probes spread across smallholder farm plots cut irrigation "
        "groundwater waste by tuning valve actuation schedules to seasonal evapotranspiration "
        "cycles and wireless gateway confirmations."
    )
    heavy_paraphrase = (
        "By adjusting valve timing around seasonal crop water demand and radio feedback from "
        "field sensors, automated farm irrigation networks conserve aquifer reserves."
    )
    unrelated_same_topic = [
        "Solar panel trickle chargers maintain rechargeable battery voltage during overcast monsoon weeks across remote test sites.",
        "Microcontroller watchdog timers reboot frozen field nodes automatically after serial communication timeouts occur.",
        "Calibration curves map raw analog voltage readings from moisture probes onto normalized volumetric percentages.",
        "Weatherproof enclosures rated for outdoor agricultural humidity prevent corrosion on exposed copper circuit traces.",
        "Compact binary telemetry packets conserve local flash storage before scheduled daily gateway batch uploads.",
        "Smallholder farmers configure irrigation alert thresholds through a lightweight mobile dashboard prior to spring planting.",
        "Time-division scheduling assigns non-overlapping wireless slots so neighboring soil nodes avoid radio packet collisions.",
        "Diagnostic LEDs mounted on the controller board verify power rail stability during benchtop hardware validation.",
        "Historic groundwater pump duty logs exported in CSV format help agronomists audit seasonal fertilization schedules.",
        "Capacitive probes on smallholder farms transmit periodic irrigation status packets to our local SQLite database.",
    ]

    content = "\n\n".join([copied, light_paraphrase, heavy_paraphrase] + unrelated_same_topic)
    report = asyncio.run(
        compute_similarity_report(
            "",
            [DraftSection(section_name="II. Related Work", content=content, is_placeholder=False)],
            [ref],
            allow_embeddings=False,
        )
    )

    assert "topic similarity" in report.method_used.lower()
    flagged_sentences = {item.sentence: item for item in report.flagged_sentences}
    topic_sentences = {item.sentence: item for item in report.similar_topic_sentences}

    # Only copied has abstract 6-gram support -> High Overlap (TF-IDF alone never flags light_paraphrase)
    assert report.total_flagged == 1
    assert copied in flagged_sentences
    assert all(item.tier == "high_overlap" for item in report.flagged_sentences)
    assert all("topic similarity" in item.reason.lower() for item in report.flagged_sentences)

    assert report.total_similar_topic == 2
    assert light_paraphrase in topic_sentences
    assert heavy_paraphrase in topic_sentences
    assert topic_sentences[heavy_paraphrase].tier == "similar_topic"
    assert "informational only" in topic_sentences[heavy_paraphrase].reason.lower()
    assert "plagiarism" not in topic_sentences[heavy_paraphrase].reason.lower()

    for unrelated in unrelated_same_topic:
        assert unrelated not in flagged_sentences
        assert unrelated not in topic_sentences

    jsx_path = Path(__file__).resolve().parents[1] / "frontend-react" / "src" / "components" / "SimilarityReport.jsx"
    jsx_text = jsx_path.read_text(encoding="utf-8")
    assert "High Overlap" in jsx_text
    assert "Similar Topic" in jsx_text
    assert "Max Topic Similarity" in jsx_text
    # Ensure plagiarism is not used outside the mandatory honesty disclaimer
    non_disclaimer = "\n".join(
        line for line in jsx_text.splitlines() if "dedicated plagiarism checker" not in line
    )
    assert "plagiarism" not in non_disclaimer.lower()


def test_title_only_6gram_and_tfidf_alone_never_flag_high_overlap():
    """6-grams matching only a reference title and high TF-IDF with 0 abstract 6-grams never trigger high_overlap."""
    ref = PaperReference(
        ref_number=1,
        title="Cyber-Resilient Fault Diagnosis Methodology in Inverter-Based Resource-Dominated Microgrids",
        abstract="Malicious network intrusions threaten secure control stability across localized electrical distribution feeders.",
        authors=["M. Silva"],
        year=2024,
        source_api="openalex",
    )
    title_echo = (
        "Prior literature examined Cyber-Resilient Fault Diagnosis Methodology in Inverter-Based "
        "Resource-Dominated Microgrids for urban feeders [1]."
    )
    high_tfidf_no_6gram = (
        "Control stability in localized electrical distribution feeders faces growing cyber intrusion risks [1]."
    )
    report = asyncio.run(
        compute_similarity_report(
            "",
            [DraftSection(section_name="II. Related Work", content=f"{title_echo} {high_tfidf_no_6gram}", is_placeholder=False)],
            [ref],
            allow_embeddings=False,
        )
    )

    assert report.total_flagged == 0
    assert report.flagged_sentences == []
    # Both sentences have TF-IDF topic match without abstract 6-gram copying -> informational tier at most
    assert all(item.matched_ngrams == 0 for item in report.similar_topic_sentences)


def test_edit_section_preserves_reference_abstracts_for_similarity_recompute(tmp_path):
    """Editing a section and recomputing similarity via PUT /papers/{id} keeps reference abstracts available."""
    paper_id = str(uuid.uuid4())
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / paper_id
    copied_from_abstract = (
        "Capacitive soil moisture probes across smallholder agricultural plots reduce irrigation waste "
        "through seasonal evapotranspiration scheduling and acknowledgment packets [1]."
    )
    ref = PaperReference(
        ref_number=1,
        title="Completely Unrelated Reference Title Alpha",
        abstract=(
            "Capacitive soil moisture probes across smallholder agricultural plots reduce irrigation waste "
            "through seasonal evapotranspiration scheduling and acknowledgment packets."
        ),
        authors=["R. Nair"],
        year=2023,
        source_api="openalex",
    )
    inp = ResearchPaperInput(
        title="Grounded Field Irrigation Nodes",
        problem_statement="Manual irrigation wastes water on smallholder plots.",
        description="A field telemetry tool using Python.",
        technologies=["Python"],
        methodology="Sensors collect data in Fig. 1.",
    )
    sections = [
        DraftSection(section_name="I. Introduction", content="Original clean intro referencing [1].", is_placeholder=False),
        DraftSection(section_name="III. Methodology", content="Workflow is shown in Fig. 1.", is_placeholder=False),
        DraftSection(section_name="V. Results and Discussion", content="Metrics remain [TO BE FILLED: accuracy].", is_placeholder=True),
        DraftSection(section_name="VI. Conclusion", content="Summarizes system.", is_placeholder=False),
    ]
    abs_text = " ".join(["summary"] * 165) + " [1]."
    resp = GeneratedPaperResponse(
        paper_id=paper_id,
        title=inp.title,
        abstract=abs_text,
        index_terms=["Python"],
        sections=sections,
        references=[ref],
        reviewer_report=ReviewerOutput(passed=True, warnings=[]),
        storage_mode="temporary",
    )
    # Simulate paper_dict['references'] stripped of abstract (e.g. partial payload) while record retains reference_abstracts
    paper_dump = resp.model_dump()
    paper_dump["references"][0]["abstract"] = None
    asyncio.run(
        paper_store.save_paper_record(
            paper_id,
            {
                "paper_id": paper_id,
                "title": inp.title,
                "input_data": inp.model_dump(),
                "paper": paper_dump,
                "original_abstract": abs_text,
                "original_sections": [s.model_dump() for s in sections],
                "all_references": [r.model_dump() for r in [ref]],
                "reference_abstracts": {ref.title.lower(): ref.abstract or ""},
            },
        )
    )
    try:
        with patch("app.services.paper_store.get_db", return_value=None), \
             patch("app.services.similarity._is_real_key", return_value=False):
            client = TestClient(main.app)
            edited_secs = [s.model_dump() for s in sections]
            edited_secs[0]["content"] = copied_from_abstract
            res = client.put(
                f"/papers/{paper_id}",
                json={"sections": edited_secs, "edited_sections": ["I. Introduction"]},
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["references"][0]["abstract"] == ref.abstract
            sim = body["similarity_report"]
            assert sim["total_flagged"] >= 1
            assert any(f["matched_ngrams"] >= 3 for f in sim["flagged_sentences"])
    finally:
        paper_store.clear_memory_store()
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)

