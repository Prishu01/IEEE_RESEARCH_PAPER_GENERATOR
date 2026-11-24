"""
Reviewer Agent
──────────────
Validates the generated paper for:
  • Citation consistency  (every [n] in text → entry in reference list, and vice-versa)
  • Section completeness  (all mandatory IEEE sections present and non-empty)
  • Placeholder warnings  (sections that are still stubs)
"""

from __future__ import annotations

import re
from typing import List, Optional, Dict, Any
from app.agents.base import BaseAgent
from app.schemas.paper import (
    WriterOutput,
    LiteratureOutput,
    ReviewerOutput,
    ReviewWarning,
)

_REQUIRED_SECTIONS = {
    "abstract",
    "introduction",
    "related work",
    "methodology",
    "results",
    "conclusion",
    # "references" is handled by the Formatter via LiteratureOutput,
    # not as a WriterOutput section — so we don't check for it here.
}


class ReviewerAgent(BaseAgent):
    name = "ReviewerAgent"

    async def run(
        self,
        writer_output: WriterOutput,
        literature: LiteratureOutput,
        figure: Optional[Dict[str, Any]] = None,
    ) -> ReviewerOutput:
        self.log("Reviewing paper for consistency and completeness…")

        warnings: list[ReviewWarning] = []

        warnings += self._check_citations(writer_output, literature)
        warnings += self._check_sections(writer_output)
        warnings += self._check_placeholders(writer_output)
        warnings += self._check_abstract_length(writer_output.abstract)
        warnings += self._check_figures(writer_output, figure)

        has_errors = any(w.severity == "error" for w in warnings)
        passed = not has_errors

        self.log(
            f"Review done: {'PASSED' if passed else 'FAILED'} | "
            f"{len(warnings)} warning(s)."
        )
        return ReviewerOutput(passed=passed, warnings=warnings)

    # ── Citation checks ────────────────────────────────────────────────────────

    def _check_citations(
        self, writer: WriterOutput, literature: LiteratureOutput
    ) -> List[ReviewWarning]:
        warnings = []
        valid_nums = {p.ref_number for p in literature.papers}

        # Collect all [n] references in body text.
        # Handles: [1]  [1, 2]  [1,2,3]  [1-3]  [1–3] (en-dash)
        all_text = writer.abstract + " " + " ".join(s.content for s in writer.sections)
        cited_nums: set[int] = set()

        for match in re.finditer(r"\[([0-9,\s\-–]+)\]", all_text):
            inner = match.group(1)
            # Handle comma-separated: "1, 2, 3"
            for part in re.split(r"[,\s]+", inner):
                part = part.strip()
                if not part:
                    continue
                # Handle ranges: "1-3" or "1–3"
                range_match = re.match(r"^(\d+)[–\-](\d+)$", part)
                if range_match:
                    start, end = int(range_match.group(1)), int(range_match.group(2))
                    cited_nums.update(range(start, end + 1))
                else:
                    try:
                        cited_nums.add(int(part))
                    except ValueError:
                        pass

        # Citations in text that are NOT in pool
        ghost = cited_nums - valid_nums
        for n in sorted(ghost):
            warnings.append(
                ReviewWarning(
                    severity="error",
                    message=f"In-text citation [{n}] has no matching reference in the pool.",
                )
            )

        # Pool entries never cited in text
        uncited = valid_nums - cited_nums
        for n in sorted(uncited):
            ref = next((p for p in literature.papers if p.ref_number == n), None)
            title = ref.title[:60] if ref else "?"
            warnings.append(
                ReviewWarning(
                    severity="info",
                    message=f"Reference [{n}] (\"{title}\") was retrieved but not cited in the text.",
                )
            )

        return warnings

    # ── Section completeness ──────────────────────────────────────────────────

    def _check_sections(self, writer: WriterOutput) -> List[ReviewWarning]:
        warnings = []
        present = {
            self._normalize(s.section_name)
            for s in writer.sections
            if s.content.strip()
        }
        # Also check abstract
        if writer.abstract.strip():
            present.add("abstract")

        for req in _REQUIRED_SECTIONS:
            if not any(req in p for p in present):
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"Mandatory section missing or empty: '{req}'.",
                    )
                )
        return warnings

    # ── Placeholder warnings ──────────────────────────────────────────────────

    def _check_placeholders(self, writer: WriterOutput) -> List[ReviewWarning]:
        warnings = []
        for sec in writer.sections:
            if sec.is_placeholder or "[Insert" in sec.content:
                warnings.append(
                    ReviewWarning(
                        severity="warning",
                        message=(
                            f"Section '{sec.section_name}' contains a placeholder. "
                            "Please fill in the actual content before submission."
                        ),
                    )
                )
        return warnings

    # ── Abstract length ───────────────────────────────────────────────────────

    def _check_abstract_length(self, abstract: str) -> List[ReviewWarning]:
        word_count = len(abstract.split())
        if word_count < 100:
            return [
                ReviewWarning(
                    severity="warning",
                    message=f"Abstract is short ({word_count} words). IEEE recommends 150–250 words.",
                )
            ]
        if word_count > 300:
            return [
                ReviewWarning(
                    severity="warning",
                    message=f"Abstract is long ({word_count} words). IEEE recommends 150–250 words.",
                )
            ]
        return []

    # ── Figure checks ─────────────────────────────────────────────────────────

    def _check_figures(
        self, writer: WriterOutput, figure: Optional[Dict[str, Any]] = None
    ) -> List[ReviewWarning]:
        warnings = []
        all_text = writer.abstract + " " + " ".join(s.content for s in writer.sections)
        cited_nums = set(re.findall(r"(?:Fig\.|Figure)\s*(\d+)", all_text, re.IGNORECASE))
        has_fig1 = bool(figure and (figure.get("id") or figure.get("image_path") or figure.get("caption")))

        # Warn if figure is never cited
        if has_fig1 and "1" not in cited_nums:
            warnings.append(
                ReviewWarning(
                    severity="warning",
                    message="Figure 'Fig. 1' was generated but is never cited in the paper text.",
                )
            )

        # Warn if text cites a figure that does not exist
        for num in sorted(cited_nums):
            if num == "1" and not has_fig1:
                warnings.append(
                    ReviewWarning(
                        severity="warning",
                        message="Text cites 'Fig. 1', but no corresponding figure exists in the paper.",
                    )
                )
            elif num != "1":
                warnings.append(
                    ReviewWarning(
                        severity="warning",
                        message=f"Text cites 'Fig. {num}', but no corresponding figure exists in the paper.",
                    )
                )

        return warnings

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"^[IVXLCDM]+\.\s+", "", name).lower().strip()
