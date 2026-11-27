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
from app.agents.grounding import (
    OUTCOME_CLAIM_PATTERNS as _OUTCOME_CLAIM_PATTERNS,
    build_sentence_citation_allowlist,
    extract_concrete_specifics,
    find_missing_facts,
    is_specific_allowed,
    mask_math_spans,
    normalize_unicode_text,
    reference_author_surnames,
)
from app.agents.writer_agent import (
    _norm_for_grounding,
    build_user_allowlist,
    is_token_grounded,
    _sentence_has_uncited_rw_claim,
    _split_sentences,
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
        edited_sections: Optional[set[str]] = None,
        figures: Optional[List[Dict[str, Any]]] = None,
    ) -> ReviewerOutput:
        self.log("Reviewing paper for consistency and completeness…")

        user_edited_keys: set[str] = {self._normalize(s) for s in (edited_sections or set())}
        user_edited_keys |= {s.lower().strip() for s in (edited_sections or set())}
        for sec in writer_output.sections:
            if getattr(sec, "user_edited", False):
                user_edited_keys.add(self._normalize(sec.section_name))
                user_edited_keys.add(sec.section_name.lower().strip())

        warnings: list[ReviewWarning] = []

        warnings += self._check_citations(writer_output, literature)
        warnings += self._check_sections(writer_output)
        warnings += self._check_placeholders(writer_output)
        warnings += self._check_abstract_length(writer_output.abstract)
        warnings += self._check_figures(writer_output, figure, figures=figures)
        warnings += self._check_uncited_related_work_claims(writer_output)
        warnings += self._check_internal_consistency(writer_output)
        warnings += self._check_ungrounded_claims(
            writer_output, input_data, literature=literature, user_edited_keys=user_edited_keys
        )
        warnings += self._check_fact_sheet_coverage(writer_output, input_data)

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

        # Collect all [n] references in body text (skip display math blocks).
        # Handles: [1]  [1, 2]  [1,2,3]  [1-3]  [1–3] (en-dash)
        all_text = mask_math_spans(
            writer.abstract + " " + " ".join(s.content for s in writer.sections),
            include_numeric_inline=False,
        )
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

        for sec in writer.sections:
            sec_low = sec.section_name.lower()
            content_low = sec.content.lower()
            if (
                "generation error" in sec_low
                or "writer agent output was truncated" in content_low
            ):
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"Fallback error section detected: '{sec.section_name}'. Generation must be retried.",
                        section=sec.section_name,
                    )
                )

        if "[abstract generation failed" in (writer.abstract or "").lower():
            warnings.append(
                ReviewWarning(
                    severity="error",
                    message="Fallback error marker detected in Abstract. Generation must be retried.",
                    section="Abstract",
                )
            )

        for req in _REQUIRED_SECTIONS:
            if not any(req in p for p in present):
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"Mandatory section missing or empty: '{req}'.",
                    )
                )
        return warnings

    # ── Placeholder warnings & malformed/nested errors ────────────────────────

    def _check_placeholders(self, writer: WriterOutput) -> List[ReviewWarning]:
        warnings = []
        nested_re = re.compile(
            r"\[TO BE FILLED:[^\]]*(?:\[TO BE FILLED:|TO BE FILLED:)",
            re.IGNORECASE,
        )
        malformed_empty_re = re.compile(
            r"\[TO BE FILLED\s*:\s*[\.\,\;\:\!\?\-\s]*\]",
            re.IGNORECASE,
        )

        placeholder_bracket_re = re.compile(
            r"\[(?:TO BE FILLED\s*:|Insert)\s*([^\]]+)\]",
            re.IGNORECASE,
        )

        blocks = [("Abstract", writer.abstract or "", False)] + [
            (sec.section_name, sec.content or "", sec.is_placeholder)
            for sec in writer.sections
        ]
        grouped_labels: List[str] = []
        total_placeholders = 0

        for sec_name, text, is_ph in blocks:
            if nested_re.search(text):
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"Nested placeholder detected in '{sec_name}'. Clean up '[TO BE FILLED: ...]' markers.",
                        section=sec_name,
                    )
                )
            if malformed_empty_re.search(text):
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"Malformed or empty placeholder ('[TO BE FILLED:.]') detected in '{sec_name}'.",
                        section=sec_name,
                    )
                )

            labels = [
                lbl
                for lbl in (
                    re.sub(r"\s+", " ", m.group(1)).strip(" .,:;!?-")
                    for m in placeholder_bracket_re.finditer(text)
                )
                if lbl
            ]
            if sec_name != "Abstract" and is_ph and not labels:
                labels = ["section content"]
            if labels:
                total_placeholders += len(labels)
                unique_labels = list(dict.fromkeys(labels))
                grouped_labels.append(f"{sec_name} ({', '.join(unique_labels)})")

        if total_placeholders > 0:
            noun = "placeholder needs" if total_placeholders == 1 else "placeholders need"
            warnings.append(
                ReviewWarning(
                    severity="warning",
                    message=(
                        f"{total_placeholders} {noun} your data: "
                        + "; ".join(grouped_labels)
                        + "."
                    ),
                )
            )
        return warnings

    # ── Abstract length ───────────────────────────────────────────────────────

    def _check_abstract_length(self, abstract: str) -> List[ReviewWarning]:
        word_count = len(abstract.split())
        if word_count < 150:
            return [
                ReviewWarning(
                    severity="error",
                    message=f"Abstract is too short ({word_count} words). IEEE requires at least 150 words (150–250 recommended).",
                    section="Abstract",
                )
            ]
        if word_count > 250:
            return [
                ReviewWarning(
                    severity="warning",
                    message=f"Abstract is long ({word_count} words). IEEE recommends 150–250 words.",
                    section="Abstract",
                )
            ]
        return []

    # ── Figure checks ─────────────────────────────────────────────────────────

    def _check_figures(
        self,
        writer: WriterOutput,
        figure: Optional[Dict[str, Any]] = None,
        figures: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ReviewWarning]:
        warnings = []
        all_text = writer.abstract + " " + " ".join(s.content for s in writer.sections)
        cited_nums = set(re.findall(r"(?:Fig\.|Figure)\s*(\d+)", all_text, re.IGNORECASE))

        existing_nums: set[str] = set()
        if figures:
            for idx, fg in enumerate(figures, 1):
                existing_nums.add(str(fg.get("figure_number") or idx))
        elif figure and (figure.get("id") or figure.get("image_path") or figure.get("caption")):
            existing_nums.add("1")

        for num in sorted(existing_nums):
            if num not in cited_nums:
                warnings.append(
                    ReviewWarning(
                        severity="warning",
                        message=f"Figure 'Fig. {num}' was generated but is never cited in the paper text."
                        if num == "1" else f"Figure 'Fig. {num}' is included but is never cited in the paper text.",
                    )
                )

        for num in sorted(cited_nums):
            if num not in existing_nums:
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
                            section=sec.section_name,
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
        literature: Optional[LiteratureOutput] = None,
        user_edited_keys: Optional[set[str]] = None,
    ) -> List[ReviewWarning]:
        """
        Primary allow-list grounding check across any domain: extracts concrete
        specifics (numbers, units, versions, hyphenated/alnum IDs, unlisted
        libraries/models/acronyms/entities) and flags any not backed by user input
        OR a matching [n] citation's title/abstract/authors, keeping blocklist checks
        (comparative/outcome claims and legacy tool patterns) as backup.
        For sections typed/edited by the user, emits an informational note
        ("User-provided value (kept as typed)") instead of a hard error.
        """
        if input_data is None:
            return []

        edited_set = user_edited_keys or set()
        allowed_norm, allowed_compact = build_user_allowlist(input_data)
        ref_surnames = reference_author_surnames(literature)
        results_norm = _norm_for_grounding(input_data.results or "")
        has_results = bool(results_norm)

        sections_to_scan: List[Tuple[str, str]] = [("Abstract", writer.abstract)] + [
            (s.section_name, s.content) for s in writer.sections
        ]

        # Backup explicit patterns (supplementing extract_concrete_specifics)
        backup_checks: List[Tuple[str, int, str]] = [
            (r"\b(?:accuracy|F1(?:[-\s]*score)?|mAP|AUC)\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?", re.IGNORECASE, "Ungrounded evaluation score not in user input"),
            (r"\b(?:IndexFlatL2|IndexFlatIP|IndexIVFFlat|flat\s+index|IVF(?:PQ|Flat)?\s+index|HNSW\s+index|Annoy\s+index)\b", re.IGNORECASE, "Ungrounded vector index type not in user input"),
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

        def _add_finding(reason: str, token: str, sent: str, sec_name: str, is_edited: bool) -> None:
            norm_tok = _norm_for_grounding(token)
            if (norm_tok, sent) in {(k[0], k[1]) for k in seen_errors}:
                return
            seen_errors.add((norm_tok, sent))
            if is_edited:
                warnings.append(
                    ReviewWarning(
                        severity="info",
                        message=f"User-provided value/claim (kept as typed in edited section): '{token}'. Sentence: \"{sent}\"",
                        section=sec_name,
                    )
                )
            else:
                warnings.append(
                    ReviewWarning(
                        severity="error",
                        message=f"{reason}: '{token}'. Sentence: \"{sent}\"",
                        section=sec_name,
                    )
                )

        for sec_name, text in sections_to_scan:
            sec_lower = sec_name.lower()
            is_edited = sec_lower.strip() in edited_set or self._normalize(sec_name) in edited_set
            # Check structural lines (headings, table captions, table rows) separately from prose
            # with allow_title_case=True so Title-Cased headings/headers don't trigger step-8 false positives
            # while invented tools/metrics/numbers anywhere in headings or tables are still caught.
            text_for_split = mask_math_spans(text or "", include_numeric_inline=False)
            text_for_split = re.sub(r"\[TO BE FILLED:[^\]]*\]", " placeholder ", text_for_split, flags=re.IGNORECASE)
            lines_norm: List[str] = []
            units_to_scan: List[Tuple[str, bool]] = []
            for ln in text_for_split.replace("\r\n", "\n").split("\n"):
                st = ln.strip()
                if not st or re.match(r"^\|[\s:\-|]+\|$", st):
                    continue
                if re.match(r"^#{2,4}\s+", st):
                    if lines_norm:
                        for s_p in _split_sentences(" ".join(lines_norm)):
                            units_to_scan.append((s_p, False))
                        lines_norm = []
                    units_to_scan.append((re.sub(r"^#{2,4}\s+", "", st), True))
                elif st.startswith("|") and st.endswith("|"):
                    if lines_norm:
                        for s_p in _split_sentences(" ".join(lines_norm)):
                            units_to_scan.append((s_p, False))
                        lines_norm = []
                    for cell in st[1:-1].split("|"):
                        c_s = cell.strip()
                        if c_s:
                            units_to_scan.append((c_s, True))
                elif re.match(r"^(?:\*\*)?Table(?:\s+[IVXLCDM\d]+)?\s*[:.\-–]\s*\S", st, re.IGNORECASE):
                    if lines_norm:
                        for s_p in _split_sentences(" ".join(lines_norm)):
                            units_to_scan.append((s_p, False))
                        lines_norm = []
                    units_to_scan.append((st, True))
                else:
                    lines_norm.append(st)
            if lines_norm:
                for s_p in _split_sentences(" ".join(lines_norm)):
                    units_to_scan.append((s_p, False))

            for sent, title_case_ctx in units_to_scan:
                if not sent:
                    continue

                cited_norm, cited_compact = build_sentence_citation_allowlist(sent, literature)
                sent_norm_u = normalize_unicode_text(sent)

                def _is_grounded_in_sent(tok: str) -> bool:
                    return is_token_grounded(tok, allowed_norm, allowed_compact) or (
                        bool(cited_norm) and is_token_grounded(tok, cited_norm, cited_compact)
                    )

                # 1. Primary domain-independent allow-list extraction
                for item in extract_concrete_specifics(sent_norm_u, allow_title_case=title_case_ctx):
                    if not is_specific_allowed(
                        item,
                        allowed_norm,
                        allowed_compact,
                        cited_norm,
                        cited_compact,
                        reference_surnames=ref_surnames,
                    ):
                        _add_finding(item.reason, item.text, sent, sec_name, is_edited)

                # 2. Backup blocklist & legacy phrasing patterns
                scan_s = re.sub(r"\[TO BE FILLED:[^\]]*\]", " ", sent_norm_u, flags=re.IGNORECASE)
                for pat, fl, reason in backup_checks:
                    for m in re.finditer(pat, scan_s, fl):
                        tok = m.group(0).strip()
                        if not _is_grounded_in_sent(tok):
                            _add_finding(reason, tok, sent, sec_name, is_edited)

                # 3. Comparative claims & invented outcome claims when Results is blank
                for cm in re.finditer(comp_pat, sent, re.IGNORECASE):
                    claim = cm.group(0).strip()
                    cited_has = bool(cited_norm) and is_token_grounded(claim, cited_norm, cited_compact)
                    results_has = has_results and _norm_for_grounding(claim) in results_norm
                    if not (results_has or ("related" in sec_lower and cited_has)):
                        _add_finding("Unsupported comparative claim not backed by user Results", claim, sent, sec_name, is_edited)

                if not has_results and "related" not in sec_lower:
                    for opat in _OUTCOME_CLAIM_PATTERNS:
                        for om in re.finditer(opat, sent, re.IGNORECASE):
                            _add_finding("Invented results/outcome claim when Results is blank", om.group(0).strip(), sent, sec_name, is_edited)
                    if not re.search(r"\b(?:lack|struggle|fail|cannot|without|difficult)\b", sent, re.IGNORECASE):
                        for am in re.finditer(
                            r"\b(?:delivers?|provides?|offers?|produces?|maintains?)\s+(?:highly\s+|competitive\s+)?(?:accurate|effective)\b",
                            sent,
                            re.IGNORECASE,
                        ):
                            _add_finding("Unsupported accuracy/effectiveness claim when Results is blank", am.group(0).strip(), sent, sec_name, is_edited)

        return warnings

    def _check_fact_sheet_coverage(
        self,
        writer: WriterOutput,
        input_data: Optional[ResearchPaperInput],
    ) -> List[ReviewWarning]:
        """Warn when any user-supplied technology, dataset, or stated metric never appears in the draft."""
        if input_data is None:
            return []
        combined = writer.abstract + " " + " ".join(s.content for s in writer.sections)
        missing = find_missing_facts(combined, input_data)
        if not missing:
            return []
        return [
            ReviewWarning(
                severity="warning",
                message=f"Fact-sheet coverage: user-provided item(s) missing from draft: {', '.join(missing)}.",
            )
        ]

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"^[IVXLCDM]+\.\s+", "", name).lower().strip()
