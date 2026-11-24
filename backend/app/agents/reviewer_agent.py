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
from typing import List, Optional, Dict, Any, Tuple
from app.agents.base import BaseAgent
from app.agents.writer_agent import (
    _norm_for_grounding,
    build_user_allowlist,
    is_token_grounded,
    _is_hyphenated_model_id,
    _sentence_has_uncited_rw_claim,
    _split_sentences,
    _VERSION_STOPWORDS,
    _OUTCOME_CLAIM_PATTERNS,
    _NON_TOOL_CAMELCASE,
)
from app.schemas.paper import (
    ResearchPaperInput,
    WriterOutput,
    LiteratureOutput,
    ReviewerOutput,
    ReviewWarning,
)

# Known embedding model -> expected vector dimension for consistency checks
_MODEL_EMBEDDING_DIMS: Dict[str, int] = {
    "all-minilm-l6-v2": 384,
    "all-minilm-l12-v2": 384,
    "all-mpnet-base-v2": 768,
    "bge-small-en": 384,
    "bge-small-en-v1.5": 384,
    "bge-base-en": 768,
    "bge-base-en-v1.5": 768,
    "bge-large-en": 1024,
    "text-embedding-ada-002": 1536,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}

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
        warnings += self._check_uncited_related_work_claims(writer_output)
        warnings += self._check_internal_consistency(writer_output)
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

    # ── Grounding, uncited claims & internal consistency checks ───────────────

    def _check_uncited_related_work_claims(self, writer: WriterOutput) -> List[ReviewWarning]:
        """Flag Related Work sentences asserting 'validated'/'demonstrated'/'shown in prior' with no [n]."""
        warnings: List[ReviewWarning] = []
        for sec in writer.sections:
            if "related" not in sec.section_name.lower():
                continue
            for s in _split_sentences(sec.content):
                if s and _sentence_has_uncited_rw_claim(s):
                    warnings.append(
                        ReviewWarning(
                            severity="error",
                            message=(
                                "Uncited Related Work claim ('validated'/'demonstrated'/'shown in prior' "
                                f"with no [n] citation). Sentence: \"{s}\""
                            ),
                        )
                    )
        return warnings

    def _check_internal_consistency(self, writer: WriterOutput) -> List[ReviewWarning]:
        """Verify stated embedding dimensions match any named embedding model from lookup table."""
        all_blocks: List[Tuple[str, str]] = [("Abstract", writer.abstract)] + [
            (s.section_name, s.content) for s in writer.sections
        ]
        found_models: List[Tuple[str, int, str]] = []
        found_dims: List[Tuple[int, str]] = []

        for _sec_name, text in all_blocks:
            for s in _split_sentences(text):
                if not s:
                    continue
                norm_s = _norm_for_grounding(s)
                for model_key, expected_dim in _MODEL_EMBEDDING_DIMS.items():
                    if model_key in norm_s:
                        found_models.append((model_key, expected_dim, s))
                for dm in re.finditer(
                    r"\b(\d+)[-\u2010-\u2012\u2212\s]*(?:dimensional|dim)\b|\bdimensions?\s*(?:of|=|:)?\s*(\d+)\b",
                    s,
                    re.IGNORECASE,
                ):
                    dim_val = int(dm.group(1) or dm.group(2))
                    found_dims.append((dim_val, s))

        warnings: List[ReviewWarning] = []
        seen: set[Tuple[str, int]] = set()
        for model_key, expected_dim, model_sent in found_models:
            for stated_dim, dim_sent in found_dims:
                if stated_dim != expected_dim and (model_key, stated_dim) not in seen:
                    seen.add((model_key, stated_dim))
                    warnings.append(
                        ReviewWarning(
                            severity="error",
                            message=(
                                f"Internal consistency mismatch: '{model_key}' produces "
                                f"{expected_dim}-dimensional embeddings, not {stated_dim}-dimensional. "
                                f"Sentence: \"{dim_sent}\" (model mentioned in: \"{model_sent}\")"
                            ),
                        )
                    )
        return warnings

    def _check_ungrounded_claims(
        self,
        writer: WriterOutput,
        input_data: Optional[ResearchPaperInput],
    ) -> List[ReviewWarning]:
        """
        Flag metrics, design parameters (chunk size, top-k=N, dims), unlisted tools,
        versions, named models, stray numbers, comparative claims, and outcome claims
        not backed by user input, reporting each flagged item with sentence and reason.
        """
        if input_data is None:
            return []

        allowed_norm, allowed_compact = build_user_allowlist(input_data)
        results_norm = _norm_for_grounding(input_data.results or "")
        has_results = bool(results_norm)

        sections_to_scan: List[Tuple[str, str]] = [("Abstract", writer.abstract)] + [
            (s.section_name, s.content) for s in writer.sections
        ]

        # (regex, flags, reason)
        specific_checks: List[Tuple[str, int, str]] = [
            (r"\b\d+(?:\.\d+)?\s*%", re.IGNORECASE, "Ungrounded percentage not in user input"),
            (r"\b\d+(?:\.\d+)?\s*(?:MB|GB|KB|MiB|GiB|TB|kB)\b", re.IGNORECASE, "Ungrounded size metric not in user input"),
            (r"\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?)\b", re.IGNORECASE, "Ungrounded latency metric not in user input"),
            (r"\b\d+\s+epochs?\b", re.IGNORECASE, "Ungrounded epoch count not in user input"),
            (r"\bbatch\s+size(?:\s+of)?\s*(?:is|=|:)?\s*\d+\b", re.IGNORECASE, "Ungrounded batch size not in user input"),
            (r"(?:learning\s+rate(?:\s+of)?|lr)\s*(?:is|=|:)?\s*(?:\d+(?:\.\d+)?\s*[eE][\-–\u2010-\u2012\u2212+]?\d+|0\.\d+)|(?<![A-Za-z0-9])\d+(?:\.\d+)?[eE][\-–\u2010-\u2012\u2212]\d+\b", re.IGNORECASE, "Ungrounded learning rate not in user input"),
            (r"\b(?:accuracy|F1(?:[-\s]*score)?|mAP|AUC)\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?", re.IGNORECASE, "Ungrounded evaluation score not in user input"),
            (r"\b\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\b", re.IGNORECASE, "Ungrounded chunk size/overlap parameter not in user input"),
            (r"\bk\s*=\s*\d+\b|\btop[-\u2010-\u2012\u2212]\d+\b", re.IGNORECASE, "Ungrounded top-k value not in user input"),
            (r"\b\d+[-\u2010-\u2012\u2212\s]*(?:dimensional|dim)\b|\bdimensions?\s*(?:of|=|:)?\s*\d+\b", re.IGNORECASE, "Ungrounded embedding dimension not in user input"),
            (r"\b(?:IndexFlatL2|IndexFlatIP|IndexIVFFlat|flat\s+index|IVF(?:PQ|Flat)?\s+index|HNSW\s+index|Annoy\s+index)\b", re.IGNORECASE, "Ungrounded vector index type not in user input"),
            (r"\b\d[\d,]*\s+(?:students?|users?|participants?|subjects?|respondents?|volunteers?|patients?)\b", re.IGNORECASE, "Ungrounded study sample size not in user input"),
            (r"\b(?:PyMuPDF|fitz|PyPDF2|pypdf|pdfplumber|pdfminer|Tesseract|Docker|Kubernetes|Podman|Redis|PostgreSQL|MySQL|SQLite|MongoDB|Nginx|Gunicorn|Uvicorn|ChromaDB|Pinecone|Weaviate|Milvus|Qdrant|Streamlit|Gradio|Flask|Django|Celery|Kafka|Raspbian|TensorRT|ONNX|PyTorch|Keras|scikit-learn|SciPy|Pandas|NumPy|HuggingFace|MLflow)\b", re.IGNORECASE, "Unlisted tool or library not in user Technologies"),
        ]

        comp_pat = (
            r"\b(?:significantly\s+)?outperform(?:s|ed|ing)?\b|"
            r"\bstate[-\u2010-\u2012\u2212\s]+of[-\u2010-\u2012\u2212\s]+the[-\u2010-\u2012\u2212\s]+art\b|"
            r"\bcompetitive\s+(?:accuracy|performance|results)\b|"
            r"\bsuperior\s+(?:accuracy|performance|results)\b"
        )

        warnings: List[ReviewWarning] = []
        seen_errors: set[Tuple[str, str]] = set()

        def _add_error(reason: str, token: str, sent: str) -> None:
            key = (_norm_for_grounding(token), reason)
            if key not in seen_errors:
                seen_errors.add(key)
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"{reason}: '{token}'. Sentence: \"{sent}\"",
                    )
                )

        for sec_name, text in sections_to_scan:
            sec_lower = sec_name.lower()
            for sent in _split_sentences(text):
                if not sent:
                    continue

                # Mask citations, placeholders, Fig/Table/Section refs, years, and 224x224 dims before scanning numbers
                scan_s = sent
                for allow_pat in (
                    r"\[[^\]]+\]",
                    r"(?:Fig\.|Figure|Table|Section)\s*\d+\b",
                    r"\b(?:19|20)\d{2}\b",
                    r"\b\d+\s*[x×]\s*\d+\b",
                ):
                    scan_s = re.sub(allow_pat, " ", scan_s, flags=re.IGNORECASE)

                # 1. Explicit pattern checks
                for pat, fl, reason in specific_checks:
                    for m in re.finditer(pat, scan_s, fl):
                        tok = m.group(0).strip()
                        if "top-1" in tok.lower() and "top-k" in reason.lower():
                            continue
                        if not is_token_grounded(tok, allowed_norm, allowed_compact):
                            _add_error(reason, tok, sent)

                # 2. Version strings (e.g. Python 3.10)
                for vm in re.finditer(
                    r"\b([A-Za-z][A-Za-z0-9+#._-]{1,24})\s+(v?\d+\.\d+(?:\.\d+)?|v?\d+\.x)\b(?!\s*(?:%|MB|GB|KB|MiB|GiB|TB|kB|ms|msec))",
                    scan_s,
                    re.IGNORECASE,
                ):
                    tool_word = vm.group(1)
                    if tool_word.lower() in _VERSION_STOPWORDS:
                        continue
                    full_v = vm.group(0).strip()
                    if not is_token_grounded(full_v, allowed_norm, allowed_compact):
                        _add_error("Ungrounded software version not in user input", full_v, sent)

                # 3. Hyphenated model identifiers (e.g. all-MiniLM-L6-v2, MobileNetV3-small)
                for hm in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*(?:[-\u2010-\u2012][A-Za-z0-9]+){1,4})\b", scan_s):
                    tok = hm.group(1)
                    if _is_hyphenated_model_id(tok) and not is_token_grounded(tok, allowed_norm, allowed_compact):
                        _add_error("Ungrounded model identifier not in user input", tok, sent)

                # 4. Generic CamelCase tool/library identifiers
                for cm in re.finditer(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b", scan_s):
                    tok = cm.group(1)
                    if tok.lower() not in _NON_TOOL_CAMELCASE and not is_token_grounded(tok, allowed_norm, allowed_compact):
                        _add_error("Unlisted CamelCase tool or model name not in user input", tok, sent)

                # 5. Standalone ungrounded Arabic numbers (after specific rules, check remaining standalone numbers)
                for nm in re.finditer(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?(?![A-Za-z0-9_.\-])", scan_s):
                    tok = nm.group(0)
                    if not is_token_grounded(tok, allowed_norm, allowed_compact):
                        _add_error("Ungrounded standalone numeric value not in user input", tok, sent)

                # 6. Comparative claims & invented outcome claims when Results is blank
                for cm in re.finditer(comp_pat, sent, re.IGNORECASE):
                    claim = cm.group(0).strip()
                    if not (has_results and _norm_for_grounding(claim) in results_norm):
                        _add_error("Unsupported comparative claim not backed by user Results", claim, sent)

                if not has_results and "related" not in sec_lower:
                    for opat in _OUTCOME_CLAIM_PATTERNS:
                        for om in re.finditer(opat, sent, re.IGNORECASE):
                            _add_error("Invented results/outcome claim when Results is blank", om.group(0).strip(), sent)
                    if not re.search(r"\b(?:lack|struggle|fail|cannot|without|difficult)\b", sent, re.IGNORECASE):
                        for am in re.finditer(
                            r"\b(?:delivers?|provides?|offers?|produces?|maintains?)\s+(?:highly\s+|competitive\s+)?(?:accurate|effective)\b",
                            sent,
                            re.IGNORECASE,
                        ):
                            _add_error("Unsupported accuracy/effectiveness claim when Results is blank", am.group(0).strip(), sent)

        return warnings

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"^[IVXLCDM]+\.\s+", "", name).lower().strip()
