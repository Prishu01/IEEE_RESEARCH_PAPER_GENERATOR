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
from app.core.config import settings

logger = logging.getLogger(__name__)

_DIAGRAM_SYSTEM_PROMPT = """You are the Diagram Agent in a multi-agent IEEE research paper generator.
Your role is to design a clear, accurate system architecture or methodology workflow diagram
based ONLY on the provided project description, methodology, and technologies.

RULES (strictly enforced):
1. Output ONLY a valid JSON object — no Markdown fences, no explanations, no DOT code, no SVG.
2. Do NOT invent components. Use only the frameworks, datasets, algorithms, and steps explicitly given.
3. Maximum 10 nodes and 14 edges.
4. Node labels must be short plain text (1 to 4 words max, no special characters or markup).
5. Every edge must reference existing node ids (from and to).
6. Provide a concise figure caption for "Fig. 1".

JSON Schema:
{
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

    return {
        "id": "fig1",
        "caption": caption,
        "nodes": cleaned_nodes,
        "edges": cleaned_edges,
    }, None


def build_demo_diagram(technologies: Any, title: Optional[str] = None) -> Dict[str, Any]:
    """
    Builds a deterministic pipeline diagram directly from the comma-separated technologies list.
    Used in demo mode when no API key is provided.
    """
    if isinstance(technologies, str):
        tech_list = [t.strip() for t in technologies.split(",") if t.strip()]
    elif isinstance(technologies, list):
        tech_list = [str(t).strip() for t in technologies if str(t).strip()]
    else:
        tech_list = []

    if not tech_list:
        tech_list = ["Data Ingestion", "Preprocessing", "Core Architecture", "Evaluation", "Deployment"]

    # Limit to max 8 nodes for clean 3.5" column layout
    selected = tech_list[:8]
    nodes = [{"id": f"n{i}", "label": name} for i, name in enumerate(selected, start=1)]
    edges = [{"from": f"n{i}", "to": f"n{i+1}"} for i in range(1, len(nodes))]

    cap_techs = ", ".join(selected[:3])
    caption = f"Proposed system pipeline integrating {cap_techs}."

    return {
        "id": "fig1",
        "caption": caption,
        "nodes": nodes,
        "edges": edges,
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


def diagram(llm: Any = None, inp: Any = None) -> Any:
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

    # Demo mode handling
    if _is_demo_mode(llm, inp_data):
        techs = inp_data.get("technologies", [])
        title = inp_data.get("title", "")
        spec = build_demo_diagram(techs, title)
        valid_spec, warning = validate_diagram_spec(spec)
        if warning:
            logger.warning("Diagram demo warning: %s", warning)
        return valid_spec

    # LLM execution
    user_prompt = (
        f"Title: {inp_data.get('title', 'Research Project')}\n"
        f"Problem Statement: {inp_data.get('problem_statement', '')}\n"
        f"Description: {inp_data.get('description', '')}\n"
        f"Technologies: {inp_data.get('technologies', [])}\n"
        f"Methodology: {inp_data.get('methodology', '')}\n\n"
        "Generate the system architecture diagram JSON now."
    )

    if inspect.iscoroutinefunction(llm):
        async def _async_diagram() -> Optional[Dict[str, Any]]:
            try:
                raw = await llm(system_prompt=_DIAGRAM_SYSTEM_PROMPT, user_prompt=user_prompt)
                valid_spec, warning = _parse_raw_llm_json(raw)
                if warning:
                    logger.warning("Diagram agent warning: %s", warning)
                return valid_spec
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
        return valid_spec
    except Exception as exc:
        logger.warning("Diagram generation failed: %s", exc)
        return None


class DiagramAgent(BaseAgent):
    name = "DiagramAgent"

    async def run(self, input_data: Any) -> Optional[Dict[str, Any]]:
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
            return diagram(None, input_data)

        # Call with LLM
        res = diagram(chat_complete, input_data)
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
