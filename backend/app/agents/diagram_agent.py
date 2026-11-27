"""
Diagram Agent
─────────────
Generates a JSON specification for system architecture and process flow diagrams.
Enforces IEEE column constraints: max 10 nodes, max 14 edges, validated references,
and plain-text labels.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.agents.base import BaseAgent
from app.agents.grounding import (
    extract_concrete_specifics,
    extract_fact_sheet,
    format_fact_sheet_for_prompt,
    is_token_grounded,
    norm_for_grounding,
    normalize_unicode_text,
)
from app.core.config import settings

logger = logging.getLogger(__name__)

VALID_DIAGRAM_TYPES = {"architecture", "flowchart", "data_flow", "sequence"}

_DIAGRAM_GENERIC_WORDS = {
    "buffer", "broker", "gate", "decision", "dispatcher", "handler", "step",
    "start", "end", "aggregator", "worker", "layer", "node", "service",
    "engine", "manager", "parser", "loader", "trainer", "scorer", "detector",
    "classifier", "encoder", "decoder", "storage", "store", "cache", "queue",
    "stream", "gateway", "router", "switch", "controller", "monitor",
    "dashboard", "interface", "endpoint", "user", "client", "server",
    "request", "response", "output", "input", "module", "component",
    "pipeline", "workflow", "process", "stage", "data", "model",
    "frontend", "backend", "database", "search", "vector", "feature",
    "features", "evaluation", "validation", "preprocessing", "extraction",
    "inference", "prediction", "predictions", "query", "ingestion",
    "filtering", "tokenization", "embedding", "embeddings", "clustering",
    "ranking", "scoring", "indexing", "api", "ui", "system", "core",
    "source", "sink", "result", "results", "alert", "alerts", "metrics",
    "logs", "report", "check", "loop", "transform", "flow", "throughput",
}

_DIAGRAM_TYPE_INSTRUCTIONS = {
    "architecture": "system architecture block diagram showing structural components and interconnections",
    "flowchart": "step-by-step process flowchart with start/end stages and clear conditional checks (end decision labels with '?')",
    "data_flow": "data flow diagram (DFD) emphasizing data sources, transformations, and data stores",
    "sequence": "sequence flow diagram ordering component interactions with concise numbered step labels on edges",
}

_DIAGRAM_SYSTEM_PROMPT = """You are the Diagram Agent in a multi-agent IEEE research paper generator.
Your role is to design a clear, accurate technical diagram based ONLY on the APPROVED FACT SHEET.

RULES (strictly enforced):
1. Output ONLY a valid JSON object — no Markdown fences, no explanations, no DOT code, no SVG.
2. GROUNDING RULE: Every node and edge label MUST come ONLY from components, datasets, technologies, or steps in the APPROVED FACT SHEET. NEVER invent unlisted libraries, databases, hardware, models, or metrics.
3. Maximum 10 nodes and 14 edges.
4. Node labels must be short plain text (1 to 4 words max, no brackets, HTML, or markup).
5. Every edge must reference existing node ids (from and to).
6. Include "diagram_type" ("architecture" | "flowchart" | "data_flow" | "sequence") and a concise figure caption for "Fig. 1".

JSON Schema:
{
  "diagram_type": "architecture",
  "caption": "System architecture of the proposed pipeline",
  "nodes": [
    {"id": "n1", "label": "Input Data"},
    {"id": "n2", "label": "Model Processing"}
  ],
  "edges": [
    {"from": "n1", "to": "n2", "label": "features"}
  ]
}
"""


def normalize_diagram_type(raw: Any) -> str:
    norm = str(raw or "architecture").strip().lower().replace("-", "_").replace(" ", "_")
    return norm if norm in VALID_DIAGRAM_TYPES else "architecture"


def validate_diagram_spec(spec: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Validates diagram JSON:
      - Max 10 nodes and 14 edges
      - Every edge references existing node IDs
      - Labels are short plain text
    Returns (validated_spec, None) or (None, warning_message).
    """
    if not isinstance(spec, dict):
        return None, "Diagram spec is not a JSON object/dict."

    nodes = spec.get("nodes")
    edges = spec.get("edges")

    if not isinstance(nodes, list) or len(nodes) == 0:
        return None, "Diagram spec must contain a non-empty 'nodes' list."

    if len(nodes) > 10:
        return None, f"Diagram exceeds maximum node count of 10 (got {len(nodes)})."

    if not isinstance(edges, list):
        return None, "Diagram spec must contain an 'edges' list."

    if len(edges) > 14:
        return None, f"Diagram exceeds maximum edge count of 14 (got {len(edges)})."

    node_ids: set[str] = set()
    cleaned_nodes: List[Dict[str, str]] = []

    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            return None, f"Node at index {idx} must be an object/dict."

        raw_id = node.get("id")
        if raw_id is None or not str(raw_id).strip():
            return None, f"Node at index {idx} has missing or empty id."
        nid = str(raw_id).strip()

        if nid in node_ids:
            return None, f"Duplicate node id '{nid}' in diagram."
        node_ids.add(nid)

        raw_label = node.get("label", nid)
        if not isinstance(raw_label, str):
            return None, f"Node '{nid}' label must be plain text."

        label = raw_label.strip()
        if len(label) == 0:
            label = nid
        if len(label) > 60:
            return None, f"Node '{nid}' label is too long ({len(label)} chars, max 60)."

        # Plain text check: reject HTML/SVG/code tags
        if re.search(r"<[^>]+>|[{}\[\];`]", label):
            return None, f"Node '{nid}' label contains invalid markup or code symbols."

        cleaned_nodes.append({"id": nid, "label": label})

    cleaned_edges: List[Dict[str, str]] = []
    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            return None, f"Edge at index {idx} must be an object/dict."

        src = edge.get("from") if "from" in edge else edge.get("source")
        dst = edge.get("to") if "to" in edge else edge.get("target")

        if src is None or dst is None:
            return None, f"Edge at index {idx} must specify both source and target."

        src_str = str(src).strip()
        dst_str = str(dst).strip()

        if src_str not in node_ids:
            return None, f"Edge references non-existent source node id: '{src_str}'."
        if dst_str not in node_ids:
            return None, f"Edge references non-existent target node id: '{dst_str}'."

        cleaned_edge: Dict[str, str] = {"from": src_str, "to": dst_str}
        lbl = edge.get("label")
        if lbl and isinstance(lbl, str):
            clean_lbl = lbl.strip()
            if len(clean_lbl) <= 40 and not re.search(r"<[^>]+>", clean_lbl):
                cleaned_edge["label"] = clean_lbl

        cleaned_edges.append(cleaned_edge)

    raw_caption = spec.get("caption")
    if isinstance(raw_caption, str) and raw_caption.strip():
        caption = raw_caption.strip()
    else:
        caption = "System Architecture and Workflow Overview"

    dtype = normalize_diagram_type(spec.get("diagram_type"))

    return {
        "id": "fig1",
        "diagram_type": dtype,
        "caption": caption,
        "nodes": cleaned_nodes,
        "edges": cleaned_edges,
    }, None


def build_demo_diagram(
    technologies: Any,
    title: Optional[str] = None,
    diagram_type: str = "architecture",
) -> Dict[str, Any]:
    """
    Builds a deterministic Fact-Sheet-grounded diagram from the user's technologies list
    in demo mode (when no LLM API key is configured).
    """
    dtype = normalize_diagram_type(diagram_type)
    if isinstance(technologies, str):
        tech_list = [t.strip() for t in technologies.split(",") if t.strip()]
    elif isinstance(technologies, list):
        tech_list = [str(t).strip() for t in technologies if str(t).strip()]
    else:
        tech_list = []

    if not tech_list:
        tech_list = ["Data Input", "Preprocessing", "Core Processing", "Evaluation", "Output"]

    # Limit to max 8 nodes for clean 3.5" IEEE column layout
    selected = tech_list[:8]
    nodes = [{"id": f"n{i}", "label": name} for i, name in enumerate(selected, start=1)]
    edges: List[Dict[str, str]] = []
    for i in range(1, len(nodes)):
        edge: Dict[str, str] = {"from": f"n{i}", "to": f"n{i+1}"}
        if dtype == "data_flow":
            edge["label"] = "data stream"
        elif dtype == "sequence":
            edge["label"] = f"{i}. pass"
        elif dtype == "flowchart":
            edge["label"] = "next"
        edges.append(edge)

    cap_techs = ", ".join(selected[:3])
    type_noun = {
        "architecture": "system architecture",
        "flowchart": "process flowchart",
        "data_flow": "data flow diagram",
        "sequence": "sequence diagram",
    }[dtype]
    caption = f"Proposed {type_noun} integrating {cap_techs}."

    return {
        "id": "fig1",
        "diagram_type": dtype,
        "caption": caption,
        "nodes": nodes,
        "edges": edges,
    }


def ground_diagram_spec(spec: Dict[str, Any], inp: Any) -> Dict[str, Any]:
    """
    Ensure every node/edge label and caption in `spec` contains ONLY Fact-Sheet
    concepts or generic architectural roles — stripping any unlisted tool,
    model, dataset, or number hallucinated by the LLM.
    """
    inp_data = _extract_input_fields(inp)
    parts: List[str] = []
    for k, v in inp_data.items():
        if k in ("demo", "diagram_type", "diagram_types"):
            continue
        if isinstance(v, list):
            parts.extend(str(x) for x in v if x)
        elif v:
            parts.append(str(v))
    allowed_norm = norm_for_grounding(" ".join(parts))
    allowed_compact = allowed_norm.replace(" ", "")

    if not allowed_norm:
        return spec

    _prefix = "Check "

    def _trim_at_word_boundary(text: str, max_len: int) -> str:
        if len(text) <= max_len:
            return text
        cutoff = max(1, max_len - 3)
        head = text[:cutoff].rstrip()
        if " " in head:
            candidate = head.rsplit(" ", 1)[0].rstrip(" ,.-:")
            if len(candidate) >= max(8, cutoff // 2):
                head = candidate
        return head.rstrip(" ,.-:") + "..."

    def _clean_label(raw: str, fallback: str, max_len: int = 60, strip_fig_prefix: bool = False) -> str:
        normed = normalize_unicode_text(raw).strip()
        if strip_fig_prefix:
            normed = re.sub(r"^(?:Fig\.|Figure)\s*\d+\s*[\.:]\s*", "", normed, flags=re.IGNORECASE).strip()
        specifics = extract_concrete_specifics(_prefix + normed)
        out = normed
        for item in reversed(specifics):
            s_idx = item.start - len(_prefix)
            e_idx = item.end - len(_prefix)
            if s_idx < 0:
                continue
            tok_norm = norm_for_grounding(item.text)
            if tok_norm in _DIAGRAM_GENERIC_WORDS or is_token_grounded(item.text, allowed_norm, allowed_compact):
                continue

            is_num = (
                item.category.endswith(("_metric", "_unit", "_count", "_size"))
                or item.category in ("percentage", "metric_value", "number", "dimension", "version_string")
                or (len(item.text) > 0 and item.text[0].isdigit())
            )
            if is_num:
                repl = ""
            else:
                kept_words = []
                for w in item.text.split():
                    wn = norm_for_grounding(w)
                    if wn in _DIAGRAM_GENERIC_WORDS or is_token_grounded(w, allowed_norm, allowed_compact):
                        kept_words.append(w)
                repl = " ".join(kept_words) if kept_words else "Module"

            out = (out[:s_idx] + repl + out[e_idx:]).strip()
        out = re.sub(r"\bModule(?:\s+Module)+\b", "Module", out)
        out = re.sub(r"[\[\]{}<>;`]", "", out)
        out = re.sub(r"\s{2,}", " ", out).strip(" ,.-:")
        if not out:
            return fallback
        return _trim_at_word_boundary(out, max_len)

    grounded_nodes = [
        {"id": n["id"], "label": _clean_label(n["label"], f"Component {idx}", max_len=60)}
        for idx, n in enumerate(spec.get("nodes", []), 1)
    ]
    grounded_edges = []
    for e in spec.get("edges", []):
        ne = {"from": e["from"], "to": e["to"]}
        if e.get("label"):
            cleaned_e = _clean_label(e["label"], "", max_len=40)
            if cleaned_e:
                ne["label"] = cleaned_e
        grounded_edges.append(ne)

    return {
        **spec,
        "caption": _clean_label(
            spec.get("caption", "System overview"),
            "Proposed system workflow",
            max_len=140,
            strip_fig_prefix=True,
        ),
        "nodes": grounded_nodes,
        "edges": grounded_edges,
    }


def _extract_input_fields(inp: Any) -> Dict[str, Any]:
    if hasattr(inp, "model_dump"):
        return inp.model_dump()
    if isinstance(inp, dict):
        return inp
    return {}


def _is_demo_mode(llm: Any, inp_data: Dict[str, Any]) -> bool:
    if llm is None or llm == "demo":
        return True
    if inp_data.get("demo") is True:
        return True
    # Check if all LLM keys are empty
    has_key = bool(
        settings.groq_api_key
        or settings.gemini_api_key
        or settings.openai_api_key
    )
    if not has_key and not callable(llm):
        return True
    return False


def _parse_raw_llm_json(raw: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not raw or not isinstance(raw, str):
        return None, "Empty response from LLM."
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    try:
        data = json.loads(cleaned)
        return validate_diagram_spec(data)
    except json.JSONDecodeError as exc:
        return None, f"Failed to parse Diagram JSON: {exc}"


def diagram(llm: Any = None, inp: Any = None, diagram_type: Optional[str] = None) -> Any:
    """
    Sixth Agent: Diagram generator.
    Requirement:
      diagram(llm, inp) calls the LLM with the system prompt and parses the JSON.
      In demo mode (no API key) skips the LLM and builds a simple diagram from
      the comma-separated technologies list.
      Validates max 10 nodes and 14 edges; on any failure returns None and adds a warning.
    Supports both synchronous and asynchronous execution.
    """
    inp_data = _extract_input_fields(inp)
    dtype = normalize_diagram_type(diagram_type if diagram_type is not None else inp_data.get("diagram_type"))

    # Demo mode handling
    if _is_demo_mode(llm, inp_data):
        techs = inp_data.get("technologies", [])
        title = inp_data.get("title", "")
        spec = build_demo_diagram(techs, title, diagram_type=dtype)
        valid_spec, warning = validate_diagram_spec(spec)
        if warning:
            logger.warning("Diagram demo warning: %s", warning)
        return valid_spec

    # Build Fact Sheet prompt when full input schema is available
    fact_block = ""
    try:
        from app.schemas.paper import ResearchPaperInput
        if all(k in inp_data for k in ("title", "problem_statement", "description", "technologies", "methodology")):
            fs = extract_fact_sheet(inp if isinstance(inp, ResearchPaperInput) else ResearchPaperInput(**inp_data))
            fact_block = format_fact_sheet_for_prompt(fs) + "\n\n"
    except Exception:
        fact_block = ""

    type_desc = _DIAGRAM_TYPE_INSTRUCTIONS[dtype]
    user_prompt = (
        f"{fact_block}"
        f"Requested diagram_type: {dtype} ({type_desc})\n"
        f"Title: {inp_data.get('title', 'Research Project')}\n"
        f"Problem Statement: {inp_data.get('problem_statement', '')}\n"
        f"Description: {inp_data.get('description', '')}\n"
        f"Technologies: {inp_data.get('technologies', [])}\n"
        f"Methodology: {inp_data.get('methodology', '')}\n\n"
        f"Generate ONLY valid JSON for diagram_type='{dtype}' using components strictly from the above facts."
    )

    def _finalize(parsed: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not parsed:
            return None
        parsed["diagram_type"] = normalize_diagram_type(parsed.get("diagram_type") or dtype)
        grounded = ground_diagram_spec(parsed, inp)
        valid_g, _ = validate_diagram_spec(grounded)
        return valid_g or parsed

    if inspect.iscoroutinefunction(llm):
        async def _async_diagram() -> Optional[Dict[str, Any]]:
            try:
                raw = await llm(system_prompt=_DIAGRAM_SYSTEM_PROMPT, user_prompt=user_prompt)
                valid_spec, warning = _parse_raw_llm_json(raw)
                if warning:
                    logger.warning("Diagram agent warning: %s", warning)
                return _finalize(valid_spec)
            except Exception as exc:
                logger.warning("Diagram LLM call failed: %s", exc)
                return None
        return _async_diagram()

    # Synchronous LLM callable or mock
    try:
        if callable(llm):
            try:
                raw = llm(system_prompt=_DIAGRAM_SYSTEM_PROMPT, user_prompt=user_prompt)
            except TypeError:
                raw = llm(user_prompt)
        elif isinstance(llm, str):
            raw = llm
        else:
            return None

        valid_spec, warning = _parse_raw_llm_json(raw)
        if warning:
            logger.warning("Diagram agent warning: %s", warning)
        return _finalize(valid_spec)
    except Exception as exc:
        logger.warning("Diagram generation failed: %s", exc)
        return None


class DiagramAgent(BaseAgent):
    name = "DiagramAgent"

    async def run(self, input_data: Any, diagram_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        self.log("Designing system architecture diagram...")
        from app.agents.llm_client import chat_complete

        # Check if keys are set
        has_key = bool(
            settings.groq_api_key
            or settings.gemini_api_key
            or settings.openai_api_key
        )

        if not has_key:
            self.log("No LLM API key detected: running Diagram Agent in demo mode.")
            return diagram(None, input_data, diagram_type=diagram_type)

        # Call with LLM
        res = diagram(chat_complete, input_data, diagram_type=diagram_type)
        if inspect.isawaitable(res):
            spec = await res
        else:
            spec = res

        if spec:
            self.log(
                f"Generated diagram with {len(spec.get('nodes', []))} nodes, "
                f"{len(spec.get('edges', []))} edges."
            )
        else:
            self.log("Diagram generation returned None.")
        return spec
