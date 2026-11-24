"""
Diagram Renderer
────────────────
Renders diagram specifications to PNG using the graphviz Python package.
IEEE formatting: rankdir LR, 300 dpi, Times New Roman 10pt, box shapes,
width suited to a 3.5 inch column.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import graphviz

logger = logging.getLogger(__name__)

# If portable Graphviz exists in .venv, ensure it is in PATH
_LOCAL_DOT_BIN = (
    Path(__file__).resolve().parents[3]
    / ".venv"
    / "graphviz"
    / "Graphviz-12.2.1-win64"
    / "bin"
)
if _LOCAL_DOT_BIN.exists():
    bin_str = str(_LOCAL_DOT_BIN)
    if bin_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


def render(spec: Dict[str, Any], path: str | Path) -> Optional[str]:
    """
    Renders diagram specification to a 300 DPI PNG at the specified path.

    Requirements:
      - rankdir LR
      - 300 dpi
      - Times New Roman font size 10
      - box shapes
      - width suited to a 3.5 inch column
    """
    if not spec or not isinstance(spec, dict):
        logger.warning("Diagram render skipped: empty or invalid spec provided.")
        return None

    target_path = Path(path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Base name for graphviz.render (without .png extension)
    base_path = target_path.with_suffix("")

    try:
        dot = graphviz.Digraph(
            name="system_architecture",
            format="png",
        )

        # Graph-level attributes: rankdir LR, 300 dpi, Times New Roman 10pt, 3.5in width
        dot.attr(
            rankdir="LR",
            dpi="300",
            fontname="Times New Roman",
            fontsize="10",
            size="3.5,!",
            ratio="compress",
            margin="0.1",
        )

        # Node attributes: box shape, Times New Roman 10pt
        dot.attr(
            "node",
            shape="box",
            style="rounded,filled",
            fillcolor="#f8f9fa",
            color="#333333",
            fontname="Times New Roman",
            fontsize="10",
            margin="0.08,0.04",
            height="0.3",
        )

        # Edge attributes: Times New Roman 10pt
        dot.attr(
            "edge",
            fontname="Times New Roman",
            fontsize="10",
            color="#555555",
            arrowsize="0.7",
        )

        # Add nodes
        for node in spec.get("nodes", []):
            nid = str(node.get("id"))
            label = str(node.get("label", nid))
            dot.node(nid, label)

        # Add edges
        for edge in spec.get("edges", []):
            src = str(edge.get("from") or edge.get("source"))
            dst = str(edge.get("to") or edge.get("target"))
            lbl = edge.get("label")
            if lbl:
                dot.edge(src, dst, label=str(lbl))
            else:
                dot.edge(src, dst)

        # Render to target path
        rendered_file = dot.render(
            filename=str(base_path),
            format="png",
            cleanup=True,
        )

        # Ensure the destination matches target_path exactly
        rendered_path = Path(rendered_file)
        if rendered_path != target_path and rendered_path.exists():
            shutil.move(str(rendered_path), str(target_path))

        logger.info("Diagram successfully rendered to %s", target_path)
        return str(target_path)

    except Exception as exc:
        logger.warning("Graphviz render failed: %s. Continuing without rendered image.", exc)
        return None
