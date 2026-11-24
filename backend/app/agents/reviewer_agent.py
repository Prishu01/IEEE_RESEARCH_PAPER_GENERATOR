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
from app.agents.writer_agent import _norm_for_grounding
from app.schemas.paper import (
    ResearchPaperInput,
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
        input_data: Optional[ResearchPaperInput] = None,
    ) -> ReviewerOutput:
        self.log("Reviewing paper for consistency and completeness…")

        warnings: list[ReviewWarning] = []

        warnings += self._check_citations(writer_output, literature)
        warnings += self._check_sections(writer_output)
        warnings += self._check_placeholders(writer_output)
        warnings += self._check_abstract_length(writer_output.abstract)
        warnings += self._check_figures(writer_output, figure)
        warnings += self._check_ungrounded_claims(writer_output, input_data)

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

    # ── Grounding checks ──────────────────────────────────────────────────────

    def _check_ungrounded_claims(
        self,
        writer: WriterOutput,
        input_data: Optional[ResearchPaperInput],
    ) -> List[ReviewWarning]:
        """Flag metrics, units, hyperparameters, and comparative claims absent from user input."""
        if input_data is None:
            return []

        input_parts = [
            input_data.title or "",
            input_data.problem_statement or "",
            input_data.description or "",
            " ".join(input_data.technologies or []),
            input_data.dataset or "",
            input_data.methodology or "",
            input_data.results or "",
            input_data.target_venue or "",
        ]
        allowed_norm = _norm_for_grounding(" ".join(input_parts))
        allowed_compact = allowed_norm.replace(" ", "")
        results_norm = _norm_for_grounding(input_data.results or "")

        all_text = writer.abstract + " " + " ".join(s.content for s in writer.sections)
        # Allow-list citations [3], figure refs Fig. 1, years 2024, and dimensions 224x224
        scan_text = all_text
        for allow_pat in (
            r"\[[0-9,\s\-–]+\]",
            r"(?:Fig\.|Figure)\s*\d+\b",
            r"\b(?:19|20)\d{2}\b",
            r"\b\d+\s*[x×]\s*\d+\b",
        ):
            scan_text = re.sub(allow_pat, " ", scan_text, flags=re.IGNORECASE)

        metric_patterns = [
            r"\b\d+(?:\.\d+)?\s*%",
            r"\b\d+(?:\.\d+)?\s*(?:MB|GB|KB|MiB|GiB|TB)\b",
            r"\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?)\b",
            r"\b\d+\s+epochs?\b",
            r"(?:learning\s+rate(?:\s+of)?|lr)\s*(?:is|=|:)?\s*(?:\d+(?:\.\d+)?\s*[eE][\-–\u2010-\u2012\u2212+]?\d+|0\.\d+)",
            r"(?<![A-Za-z0-9])\d+(?:\.\d+)?[eE][\-–\u2010-\u2012\u2212]\d+\b",
            r"\b(?:accuracy|F1(?:[-\s]*score)?|mAP|AUC)\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?",
        ]

        warnings: List[ReviewWarning] = []
        seen_errors: set[str] = set()

        for pat in metric_patterns:
            for m in re.finditer(pat, scan_text, re.IGNORECASE):
                token = m.group(0).strip()
                norm = _norm_for_grounding(token)
                if norm in allowed_norm or norm.replace(" ", "") in allowed_compact:
                    continue
                if norm not in seen_errors:
                    seen_errors.add(norm)
                    warnings.append(
                        ReviewWarning(
                            severity="error",
                            message=f"Ungrounded metric or hyperparameter '{token}' is not in user input.",
                        )
                    )

        comp_pat = (
            r"\b(?:significantly\s+)?outperform(?:s|ed|ing)?\b|"
            r"\bstate[-\u2010-\u2012\u2212\s]+of[-\u2010-\u2012\u2212\s]+the[-\u2010-\u2012\u2212\s]+art\b|"
            r"\bcompetitive\s+(?:accuracy|performance|results)\b|"
            r"\bsuperior\s+(?:accuracy|performance|results)\b"
        )
        for m in re.finditer(comp_pat, scan_text, re.IGNORECASE):
            claim = m.group(0).strip()
            norm = _norm_for_grounding(claim)
            if results_norm and norm in results_norm:
                continue
            if norm not in seen_errors:
                seen_errors.add(norm)
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"Unsupported comparative claim '{claim}' is not backed by user Results.",
                    )
                )

        return warnings

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"^[IVXLCDM]+\.\s+", "", name).lower().strip()
