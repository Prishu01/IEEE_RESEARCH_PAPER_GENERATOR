"""
Diagram Renderer
────────────────
Renders diagram specifications to PNG using the graphviz Python package.
IEEE formatting:
  - Grayscale-friendly contrast
  - 300 dpi, single-column width suited to 3.5 inches
  - Times-style serif font
  - Supports 4 diagram types: architecture, flowchart, data_flow, sequence
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import graphviz

logger = logging.getLogger(__name__)

# If portable Graphviz exists in .venv, ensure it is in PATH
_LOCAL_DOT_BIN = (
    Path(__file__).resolve().parents[2]
    / ".venv"
    / "graphviz"
    / "Graphviz-12.2.1-win64"
    / "bin"
)
if _LOCAL_DOT_BIN.exists():
    bin_str = str(_LOCAL_DOT_BIN)
    if bin_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")

_DATASTORE_HINT_RE = re.compile(r"\b(?:data|dataset|database|store|storage|db|corpus|records|cache|index)\b", re.IGNORECASE)


def render(spec: Dict[str, Any], path: str | Path) -> Optional[str]:
    """
    Renders diagram specification to an IEEE grayscale-friendly 300 DPI PNG
    using Times-style serif typography at single-column width (3.5 in).
    """
    if not spec or not isinstance(spec, dict):
        logger.warning("Diagram render skipped: empty or invalid spec provided.")
        return None

    target_path = Path(path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = target_path.with_suffix("")

    dtype = str(spec.get("diagram_type") or "architecture").strip().lower().replace("-", "_").replace(" ", "_")
    if dtype not in {"architecture", "flowchart", "data_flow", "sequence"}:
        dtype = "architecture"

    rankdir = "TB" if dtype == "flowchart" else "LR"
    font = "Times"

    try:
        dot = graphviz.Digraph(name=f"ieee_{dtype}", format="png")
        dot.attr(
            rankdir=rankdir,
            dpi="300",
            fontname=font,
            fontsize="10",
            size="3.5,!",
            ratio="compress",
            margin="0.08",
            bgcolor="white",
        )

        dot.attr(
            "node",
            shape="box",
            style="filled",
            fillcolor="#f4f4f4",
            color="#222222",
            fontcolor="#111111",
            fontname=font,
            fontsize="10",
            margin="0.08,0.04",
            height="0.3",
        )

        edge_attrs = {
            "fontname": font,
            "fontsize": "9",
            "color": "#333333",
            "fontcolor": "#222222",
            "arrowsize": "0.7",
        }
        if dtype == "sequence":
            edge_attrs["arrowhead"] = "vee"
        dot.attr("edge", **edge_attrs)

        nodes = spec.get("nodes", [])
        for idx, node in enumerate(nodes):
            nid = str(node.get("id"))
            label = str(node.get("label", nid))
            n_attrs: Dict[str, str] = {}
            if dtype == "flowchart":
                if idx == 0 or idx == len(nodes) - 1:
                    n_attrs["style"] = "rounded,filled"
                    n_attrs["fillcolor"] = "#e8e8e8"
                elif label.endswith("?"):
                    n_attrs["shape"] = "diamond"
                    n_attrs["fillcolor"] = "#f0f0f0"
            elif dtype == "data_flow":
                if _DATASTORE_HINT_RE.search(label):
                    n_attrs["shape"] = "cylinder"
                    n_attrs["fillcolor"] = "#ebebeb"
                else:
                    n_attrs["style"] = "rounded,filled"
            elif dtype == "sequence":
                n_attrs["fillcolor"] = "#ffffff"
                n_attrs["penwidth"] = "1.2"
            else:
                n_attrs["style"] = "rounded,filled"

            dot.node(nid, label, **n_attrs)

        edges = spec.get("edges", [])
        for idx, edge in enumerate(edges, start=1):
            src = str(edge.get("from") or edge.get("source"))
            dst = str(edge.get("to") or edge.get("target"))
            lbl = edge.get("label")
            e_attrs: Dict[str, str] = {}
            if dtype == "sequence":
                step_lbl = str(lbl).strip() if lbl else "step"
                if not re.match(r"^\d+\.", step_lbl):
                    step_lbl = f"{idx}. {step_lbl}"
                e_attrs["label"] = step_lbl
                if idx % 2 == 0:
                    e_attrs["style"] = "dashed"
            elif lbl:
                e_attrs["label"] = str(lbl)
            dot.edge(src, dst, **e_attrs)

        rendered_file = dot.render(
            filename=str(base_path),
            format="png",
            cleanup=True,
        )
        rendered_path = Path(rendered_file)
        if rendered_path != target_path and rendered_path.exists():
            shutil.move(str(rendered_path), str(target_path))

        logger.info("Diagram (%s) rendered cleanly to %s", dtype, target_path)
        return str(target_path)

    except Exception as exc:
        logger.warning("Graphviz render failed: %s. Continuing without rendered image.", exc)
        return None
