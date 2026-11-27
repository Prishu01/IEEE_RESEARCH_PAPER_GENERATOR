"""
Similarity Threshold Calibration Script
──────────────────────────────────────
Evaluates 6-gram overlap (abstract-only) and TF-IDF / Gemini cosine similarity across:
  - 12 verbatim copied sentences from real academic reference abstracts
  - 12 human-authored paraphrases of those abstracts
  - 36 real generated sentences sampled across IoT, Power Systems, and Education runs

Outputs precision/recall tables and writes `calibration_scores.json` (gitignored).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import settings
from app.services.similarity import (
    NGRAM_N,
    _gemini_embedding_matrix,
    _is_real_key,
    _ngrams,
    _tfidf_cosine_matrix,
    _tokenize,
)

OUT_PATH = ROOT / "calibration_scores.json"

REAL_ABSTRACT_PAIRS: List[Dict[str, str]] = [
    {
        "title": "Soil Moisture Estimation in Precision Agriculture: A Knowledge Distillation Approach",
        "abstract": "Accurate soil moisture estimation is critical for precision agriculture, influencing irrigation, fertilization, and harvesting strategies. Traditional methods primarily rely on meteorological and soil property data.",
        "copied": "Accurate soil moisture estimation is critical for precision agriculture, influencing irrigation, fertilization, and harvesting strategies.",
        "paraphrase": "Reliable measurement of subsurface water levels plays a central role in modern farm management because it shapes watering schedules, nutrient dosing, and crop harvest planning.",
    },
    {
        "title": "Robotic Irrigation Water Management: Estimating Soil Moisture Content by Feel and Appearance",
        "abstract": "In this paper we propose a robotic system for Irrigation Water Management (IWM) in a structured robotic greenhouse environment. A commercially available robotic manipulator is equipped with an RGB-D camera and a soil moisture sensor.",
        "copied": "In this paper we propose a robotic system for Irrigation Water Management (IWM) in a structured robotic greenhouse environment.",
        "paraphrase": "This work introduces an automated actuator platform built to regulate horticultural watering inside an organized indoor cultivation facility.",
    },
    {
        "title": "School Attendance Control System Based on RFID Technology with Raspberry Pi and Arduino: EDURFID",
        "abstract": "This paper presents EDURFID, an automated school attendance control system based on RFID technology designed for rural educational institutions in Peru. The system integrates open-source hardware with card readers.",
        "copied": "This paper presents EDURFID, an automated school attendance control system based on RFID technology designed for rural educational institutions in Peru.",
        "paraphrase": "We describe a contactless student check-in solution utilizing radio-frequency identification tags tailored for remote countryside classrooms in South America.",
    },
    {
        "title": "Arduino control of a pulsatile flow rig",
        "abstract": "This note describes the design and testing of a programmable pulsatile flow pump using an Arduino micro-controller. The goal of this work is to build a compact and affordable system.",
        "copied": "This note describes the design and testing of a programmable pulsatile flow pump using an Arduino micro-controller.",
        "paraphrase": "The study outlines how an embedded microcontroller board was engineered and bench-evaluated to drive configurable rhythmic fluid pumping.",
    },
    {
        "title": "F2GAN: A Feature-Feedback Generative Framework for Reliable AI-Based Fault Diagnosis in Inverter-Dominated Microgrids",
        "abstract": "Enhancing the reliability of AI based fault diagnosis in inverter dominated microgrids requires diverse and statistically balanced datasets. However, the scarcity and imbalance of high fidelity fault data creates challenges.",
        "copied": "Enhancing the reliability of AI based fault diagnosis in inverter dominated microgrids requires diverse and statistically balanced datasets.",
        "paraphrase": "Improving machine-learning dependability for disturbance detection in converter-fed power distribution grids depends on broad, well-proportioned training records.",
    },
    {
        "title": "Cyber-Resilient Fault Diagnosis Methodology in Inverter-Based Resource-Dominated Microgrids with Single-Point Measurement",
        "abstract": "Cyber-attacks jeopardize the safe operation of inverter-based resource-dominated microgrids (IBR-dominated microgrids). At the same time, existing diagnostic methods depend on expensive instrumentation.",
        "copied": "Cyber-attacks jeopardize the safe operation of inverter-based resource-dominated microgrids (IBR-dominated microgrids).",
        "paraphrase": "Malicious network intrusions threaten secure control stability across converter-rich localized electrical networks.",
    },
    {
        "title": "ArcadeDB in Python: An In-Process Multi-Model Database",
        "abstract": "Some Python workflows need transactional reads and writes over documents, traversals over a graph, and similarity search over vector embeddings. In practice these are split across separate systems.",
        "copied": "Some Python workflows need transactional reads and writes over documents, traversals over a graph, and similarity search over vector embeddings.",
        "paraphrase": "Certain data-processing pipelines must combine atomic record storage, relational link walking, and nearest-neighbor retrieval across dense numerical representations.",
    },
    {
        "title": "ePython: An implementation of Python for the many-core Epiphany coprocessor",
        "abstract": "The Epiphany is a many-core, low power, low on-chip memory architecture and one can very cheaply gain access to a number of parallel cores which is beneficial for HPC education and prototyping.",
        "copied": "The Epiphany is a many-core, low power, low on-chip memory architecture and one can very cheaply gain access to a number of parallel cores which is beneficial for HPC education and prototyping.",
        "paraphrase": "Affordable energy-efficient processor arrays with distributed scratchpad storage allow students and researchers to experiment easily with parallel supercomputing workloads.",
    },
    {
        "title": "Social Network Analysis: From Graph Theory to Applications with Python",
        "abstract": "Social network analysis is the process of investigating social structures through the use of networks and graph theory. It combines a variety of techniques for analyzing interpersonal links.",
        "copied": "Social network analysis is the process of investigating social structures through the use of networks and graph theory.",
        "paraphrase": "Studying human community topology involves modeling relational patterns mathematically using interconnected nodes and edges.",
    },
    {
        "title": "Introducing an Instructional Model for Teaching Blended Math-Science Sensemaking in Undergraduate STEM Courses Using Computer Simulations",
        "abstract": "The ability to express scientific concepts in mathematical terms and integrate scientific and mathematical reasoning about a phenomenon is a foundational cognitive process involved in scientific thinking.",
        "copied": "The ability to express scientific concepts in mathematical terms and integrate scientific and mathematical reasoning about a phenomenon is a foundational cognitive process involved in scientific thinking.",
        "paraphrase": "Translating natural laws into formal equations and uniting quantitative analysis with physical intuition sits at the heart of scientific inquiry.",
    },
    {
        "title": "Introduction of Intellectual Property Courses in STEM Curriculum",
        "abstract": "The paper explains and emphasizes the need to include mandatory Intellectual Property (IP) courses in the undergraduate and graduate curriculum of STEM students. It prescribes core syllabus topics.",
        "copied": "The paper explains and emphasizes the need to include mandatory Intellectual Property (IP) courses in the undergraduate and graduate curriculum of STEM students.",
        "paraphrase": "The authors argue for requiring patent and licensing instruction across bachelor and master engineering and science degree tracks.",
    },
    {
        "title": "Towards a Model of Systemic Change in University STEM Education",
        "abstract": "Despite numerous calls for the transformation of undergraduate STEM education, there is still a lack of successful models for creating large-scale, systemic cultural changes in STEM departments.",
        "copied": "Despite numerous calls for the transformation of undergraduate STEM education, there is still a lack of successful models for creating large-scale, systemic cultural changes in STEM departments.",
        "paraphrase": "Although reform in collegiate science teaching is widely urged, proven blueprints for shifting departmental norms at institutional scale remain scarce.",
    },
]

LIVE_GENERATED_SENTENCES: List[Dict[str, str]] = [
    {"domain": "iot", "sentence": "Smallholder farms often operate without automated telemetry, leading to inefficient irrigation and groundwater depletion."},
    {"domain": "iot", "sentence": "A lightweight sensing workflow that aggregates field soil readings and triggers threshold alerts can mitigate water waste and improve crop yield."},
    {"domain": "iot", "sentence": "This work proposes a low-power wireless system that employs [TO BE FILLED: tool name] controllers to read capacitive moisture sensors and send alerts to a central aggregator."},
    {"domain": "iot", "sentence": "The architecture is designed to be energy-efficient, scalable, and easy to deploy in resource-constrained environments."},
    {"domain": "iot", "sentence": "By providing real-time moisture information, farmers can schedule irrigation cycles more precisely, reducing groundwater usage."},
    {"domain": "iot", "sentence": "Wireless sensor networks have been widely explored for smart irrigation."},
    {"domain": "iot", "sentence": "Ngozi Ndunagu et al. [1] demonstrated a drip-based smart irrigation system utilizing wireless nodes."},
    {"domain": "iot", "sentence": "Duarte and colleagues [2] calibrated [TO BE FILLED: tool name] capacitive moisture sensors for field deployment."},
    {"domain": "iot", "sentence": "Kulmány [3] and Radi [4] provided calibration guidelines for low-cost soil moisture sensors, emphasizing accuracy and repeatability."},
    {"domain": "iot", "sentence": "Vokoun [5] evaluated communication frequencies for IoT telemetry in agriculture, highlighting energy trade-offs."},
    {"domain": "iot", "sentence": "Similar multi-hop wireless architectures were presented by Lalitha [6] and Hamami [7], focusing on alert generation and network reliability."},
    {"domain": "iot", "sentence": "These foundational studies underpin the design of a lightweight, [TO BE FILLED: tool name] telemetry system tailored for smallholder irrigation management."},
    {"domain": "power_systems", "sentence": "Distributed generation in the form of inverter-based resources has become ubiquitous in modern distribution systems."},
    {"domain": "power_systems", "sentence": "However, their low fault-current contribution diminishes the effectiveness of conventional overcurrent protection, leading to blind faults and potential cascading failures."},
    {"domain": "power_systems", "sentence": "Transient fault screening is therefore critical for maintaining reliability in inverter-dominated microgrids."},
    {"domain": "power_systems", "sentence": "Existing protection schemes often rely on high-current signatures that are absent in such networks, necessitating alternative detection strategies."},
    {"domain": "power_systems", "sentence": "This study proposes a time-frequency analysis framework that transforms simulated bus voltage and current waveforms into spectral energy features for relay trip classification, thereby addressing the unique challenges posed by high inverter penetration."},
    {"domain": "power_systems", "sentence": "Gu [3] discussed the distinct dynamics of inverter-based resources and their impact on system stability."},
    {"domain": "power_systems", "sentence": "Hussain [4] reviewed recent developments in AC microgrid fault detection, noting the limitations of conventional relays."},
    {"domain": "power_systems", "sentence": "Fahim [5] compared machine-learning approaches for fault classification, demonstrating the potential of data-driven methods."},
    {"domain": "power_systems", "sentence": "These studies collectively underscore the necessity for robust transient fault screening in high-inverter penetration environments."},
    {"domain": "power_systems", "sentence": "The proposed time-frequency fault detection pipeline operates in two stages."},
    {"domain": "power_systems", "sentence": "Spectral energy features extracted from three-phase voltage waveforms feed downstream trip classification cleanly."},
    {"domain": "power_systems", "sentence": "MATLAB and Python modules log disturbance events for offline relay timing inspection."},
    {"domain": "education", "sentence": "Large introductory engineering lectures face significant challenges in diagnosing individual prerequisite misconceptions because traditional static question banks treat all learners uniformly [1]."},
    {"domain": "education", "sentence": "In undergraduate STEM courses, students often progress with unaddressed knowledge gaps that hinder long-term retention and mastery."},
    {"domain": "education", "sentence": "To address this limitation, formative assessments must dynamically adapt to individual student understanding [3]."},
    {"domain": "education", "sentence": "This paper introduces a concept-tagged formative assessment workflow that sequences practice hints based on student mastery states."},
    {"domain": "education", "sentence": "By leveraging a targeted technological stack, the system aims to provide personalized learning pathways for undergraduate students in large classroom environments."},
    {"domain": "education", "sentence": "Prior research has emphasized the transition from standardized static testing to automated formative assessment for adaptive teaching and learning environments [3, 4]."},
    {"domain": "education", "sentence": "Studies on adaptive online learning platforms demonstrate that tailoring quiz difficulty and hint sequencing improves student engagement and concept mastery [4, 2]."},
    {"domain": "education", "sentence": "Furthermore, addressing knowledge gaps in large STEM classes requires scalable digital tools capable of tracking student progress [1]."},
    {"domain": "education", "sentence": "Recent frameworks also explore concept-based quiz generation to reinforce key educational objectives [5]."},
    {"domain": "education", "sentence": "While existing platforms offer adaptive capabilities, integrating concept-tagged workflows specifically for undergraduate engineering courses remains an area requiring further development."},
    {"domain": "education", "sentence": "The proposed system employs a concept-tagged formative assessment workflow designed to sequence practice hints based on student mastery states."},
    {"domain": "education", "sentence": "Concept mastery states guide adaptive quiz sequencing delivered to learners in a React frontend backed by Python as shown in Fig. 1."},
]


def _pr_metrics(preds: List[bool], labels: List[bool]) -> Dict[str, Any]:
    tp = sum(1 for p, y in zip(preds, labels) if p and y)
    fp = sum(1 for p, y in zip(preds, labels) if p and not y)
    fn = sum(1 for p, y in zip(preds, labels) if not p and y)
    tn = sum(1 for p, y in zip(preds, labels) if not p and not y)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
    }


async def main() -> None:
    dataset: List[Dict[str, Any]] = []
    for i, item in enumerate(REAL_ABSTRACT_PAIRS):
        dataset.append({"id": f"copied_{i+1:02d}", "group": "copied", "is_copy": True, "sentence": item["copied"]})
        dataset.append({"id": f"para_{i+1:02d}", "group": "paraphrased", "is_copy": False, "sentence": item["paraphrase"]})
    for i, g in enumerate(LIVE_GENERATED_SENTENCES):
        dataset.append({"id": f"live_{i+1:02d}", "group": f"live_{g['domain']}", "is_copy": False, "sentence": g["sentence"]})

    sent_texts = [d["sentence"] for d in dataset]
    ref_full_texts = [f"{r['title']} {r['abstract']}" for r in REAL_ABSTRACT_PAIRS]
    ref_abs_grams = [_ngrams(_tokenize(r["abstract"]), NGRAM_N) for r in REAL_ABSTRACT_PAIRS]
    tfidf_mat = _tfidf_cosine_matrix(sent_texts, ref_full_texts)

    gem_mat = None
    gem_error = None
    if _is_real_key(settings.gemini_api_key):
        try:
            gem_mat, _ = await _gemini_embedding_matrix(sent_texts, ref_full_texts)
        except Exception as exc:
            gem_error = str(exc)[:220]

    rows = []
    for idx, item in enumerate(dataset):
        s_grams = _ngrams(_tokenize(item["sentence"]), NGRAM_N)
        best_mc = max((len(s_grams & ag) for ag in ref_abs_grams), default=0) if s_grams else 0
        best_ov = round((best_mc / len(s_grams)) if s_grams else 0.0, 4)
        rows.append({
            **item,
            "matched_abs_6grams": best_mc,
            "abs_ngram_overlap": best_ov,
            "max_tfidf": round(max(float(v) for v in tfidf_mat[idx]), 4),
            "max_gemini": round(max(gem_mat[idx]), 4) if gem_mat else None,
        })

    labels = [r["is_copy"] for r in rows]
    sweep = []
    for t in (0.20, 0.25, 0.30, 0.35, 0.45):
        sweep.append({"rule": f"tfidf_alone >= {t:.2f}", **_pr_metrics([r["max_tfidf"] >= t for r in rows], labels)})
    for t in (0.30, 0.35, 0.40):
        preds = [
            (r["matched_abs_6grams"] >= 1 and (r["abs_ngram_overlap"] >= 0.25 or r["matched_abs_6grams"] >= 3))
            or (r["matched_abs_6grams"] >= 1 and r["max_tfidf"] >= t)
            for r in rows
        ]
        sweep.append({"rule": f"gated (abs_6gram & (ngram_flag or tfidf>={t:.2f}))", **_pr_metrics(preds, labels)})

    out = {
        "counts": {"total": len(rows), "copied": len(REAL_ABSTRACT_PAIRS), "paraphrased": len(REAL_ABSTRACT_PAIRS), "live_generated": len(LIVE_GENERATED_SENTENCES)},
        "gemini_calibrated": gem_mat is not None,
        "gemini_error": gem_error,
        "precision_recall_sweep": sweep,
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
