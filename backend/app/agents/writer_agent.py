"""
Writer Agent
────────────
Drafts each IEEE section using ONLY the user's input and the verified
citation pool. Never invents references or experimental results.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Tuple

from app.agents.base import BaseAgent
from app.agents.llm_client import chat_complete
from app.schemas.paper import (
    ResearchPaperInput,
    PlannerOutput,
    LiteratureOutput,
    PaperReference,
    WriterOutput,
    DraftSection,
)

_SYSTEM_PROMPT = """
You are the Writer Agent in a multi-agent IEEE research paper generator.

RULES (strictly enforced):
1. Draft each IEEE section in formal academic English. Keep sections SHORT and focused:
   - Abstract: 120-150 words
   - Introduction: 100-130 words
   - Related Work: 100-130 words (cite relevant references)
   - Methodology: 130-160 words
   - Implementation: 100-130 words
   - Results and Discussion: 120-150 words
   - Conclusion: 80-100 words
   - Future Work: 60-80 words
2. You may ONLY cite papers from the provided citation pool using [1], [2], etc. Match each citation to the sentence topic using the reference title/abstract. Every claim in Related Work saying "validated", "demonstrated", or "shown in prior studies" MUST have a matching citation [n].
3. Do NOT invent any citation numbers beyond what is in the pool.
4. GROUNDING RULE (CRITICAL): Any number, metric (%, MB, ms, FPS, accuracy, F1), hyperparameter (epochs, learning rate, batch size, top-k=N, chunk size/overlap, embedding dimension), named model variant (e.g. all-MiniLM-L6-v2, MobileNetV3-small), unlisted library/tool (e.g. PyMuPDF, Docker), software version (e.g. Python 3.10), hardware model/version (e.g. Raspberry Pi 4), index type (e.g. flat index, HNSW), or study/sample size (e.g. 50 students) MUST come explicitly from the user's input fields.
   - Only cite tools/technologies listed in the user's Technologies/Methodology fields.
   - If a specific value is NOT in the user's input, NEVER invent it — write generic wording or an explicit placeholder such as [TO BE FILLED: chunk size], [TO BE FILLED: embedding dimension], [TO BE FILLED: top-k value], [TO BE FILLED: model name], [TO BE FILLED: accuracy], or [TO BE FILLED: epochs].
5. IMPLEMENTATION SECTION RULE: If the user supplied no implementation details beyond Technologies, keep the Implementation section generic and built ONLY from the user's input — do NOT invent filenames, endpoints, libraries, version numbers, containerization, or deployment details.
6. NO INVENTED RESULTS OR COMPARATIVE CLAIMS: NEVER write comparative claims ("outperforms", "state-of-the-art", "competitive accuracy") or outcome claims ("preliminary evaluations demonstrate", "early results suggest", "demonstrates the feasibility", "delivers accurate") unless backed by the user's Results field.
7. When Results is blank / "Not provided", Abstract and Conclusion MUST only describe what was built and what will be evaluated, and BOTH Abstract and Results and Discussion MUST use [TO BE FILLED: ...] placeholders (with "is_placeholder": true on Results and Discussion).
8. A system architecture diagram exists as "Fig. 1: <caption>". You MUST cite it once in the Methodology section as "Fig. 1" (e.g., "The proposed architecture is illustrated in Fig. 1.").
9. Return ONLY a valid JSON object — no text before or after. Schema:
{
  "abstract": "<120-150 word abstract>",
  "index_terms": ["term1", "term2", "term3", "term4"],
  "sections": [
    {"section_name": "<name>", "content": "<text>", "is_placeholder": false}
  ]
}
"""


# Characters normalized during grounding comparison (handles Unicode hyphens/spaces)
_GROUNDING_CHAR_TRANS = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u202f": " ",
})


def _norm_for_grounding(text: str) -> str:
    """Normalize hyphens, non-breaking spaces, and whitespace for comparison."""
    return re.sub(r"\s+", " ", text.translate(_GROUNDING_CHAR_TRANS)).strip().lower()


def build_user_allowlist(input_data: ResearchPaperInput) -> Tuple[str, str]:
    """Return normalized allow-list strings (spaced and compact) from all user input fields."""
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
    joined = " ".join(input_parts)
    norm = _norm_for_grounding(joined)
    return norm, norm.replace(" ", "")


def is_token_grounded(token: str, allowed_norm: str, allowed_compact: str) -> bool:
    """True if normalized token (with hyphens or spaces) appears in the user input allow-list."""
    norm = _norm_for_grounding(token)
    if not norm:
        return True
    return (
        norm in allowed_norm
        or norm.replace(" ", "") in allowed_compact
        or norm.replace("-", " ") in allowed_norm
        or norm.replace("-", "") in allowed_compact
    )


# Non-tool CamelCase tokens & common hyphenated adjectives/units that must not false-positive
_NON_TOOL_CAMELCASE = {
    "arxiv", "github", "gitlab", "ieee", "ieeetran", "latex", "bibtex",
    "javascript", "typescript", "postscript", "chatgpt",
}
_SAFE_HYPHEN_SEGMENTS = {"bit", "way", "stage", "step", "fold", "class", "layer", "shot", "hop"}
_VERSION_STOPWORDS = {
    "fig", "figure", "table", "section", "v1", "v2", "v3",
    "at", "of", "by", "in", "is", "are", "was", "were", "for", "with", "from",
    "to", "on", "as", "or", "and", "per", "than", "about", "around", "nearly",
    "over", "under", "approx", "reaches", "reached", "achieves", "achieved",
    "yields", "delivers", "equals", "ratio", "score",
}

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Fig\.)(?<!et al\.)(?<!Prof\.)(?<!Dr\.)(?<!vs\.)(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?])\s+"
)


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences without breaking on abbreviations like 'Fig.' or 'et al.'."""
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


_OUTCOME_CLAIM_PATTERNS = (
    r"\b(?:preliminary|initial|early)\s+(?:qualitative\s+|quantitative\s+)?(?:evaluations?|assessments?|results?|findings?|experiments?|tests?)\s+(?:demonstrate|indicate|suggest|show|confirm|reveal)\b",
    r"\b(?:early|initial)\s+(?:qualitative\s+)?results\b",
    r"\b(?:the\s+study|these\s+results|this\s+work|overall,?\s+the\s+results)\s+demonstrates?\s+the\s+feasibility\b",
    r"\bdemonstrates?\s+the\s+feasibility\b",
)

_UNCITED_RW_CLAIM_RE = re.compile(
    r"\b(?:validated\s+in\s+prior|demonstrated\s+in\s+prior|shown\s+in\s+prior|validated|demonstrated|shown)\b(?![^\.]*\[\d)",
    re.IGNORECASE,
)


def _sentence_has_uncited_rw_claim(sentence: str) -> bool:
    """True if a Related Work sentence asserts 'validated'/'demonstrated'/'shown in prior' with no [n] citation."""
    if _CITATION_EXPR_RE.search(sentence):
        return False
    return bool(
        re.search(
            r"\b(?:validated|demonstrated)\b|\bshown\s+in\s+prior\b|\bin\s+prior\s+(?:retrieval\s+)?(?:studies|work|research|literature)\b",
            sentence,
            re.IGNORECASE,
        )
    )


def _is_hyphenated_model_id(token: str) -> bool:
    """Detect hyphenated model identifiers like all-MiniLM-L6-v2, MobileNetV3-small, bge-base-en."""
    norm = _norm_for_grounding(token)
    parts = [p for p in norm.split("-") if p]
    if len(parts) < 2:
        return False
    if parts[-1] in {"small", "large", "base", "tiny", "mini", "nano", "xl", "xxl"} and any(
        ch.isupper() for ch in token
    ):
        return True
    if norm.startswith(("all-", "bge-", "e5-", "text-embedding-", "gpt-", "llama-", "claude-", "bert-", "roberta-", "qwen", "mistral-")):
        return True
    if any(p in _SAFE_HYPHEN_SEGMENTS for p in parts):
        return False
    has_mixed_alnum = any(re.search(r"[a-z]+\d+|\d+[a-z]+", p) for p in parts)
    return has_mixed_alnum and len(parts) >= 3


_MANDATORY_SECTION_KEYS = (
    "introduction",
    "related work",
    "methodology",
    "results",
    "conclusion",
)
_META_SECTION_NAMES = {"title", "abstract", "index terms", "references"}


def _norm_section_key(name: str) -> str:
    return re.sub(r"^(?:[IVXLCDM]+\.\s*)+", "", name.strip(), flags=re.IGNORECASE).lower().strip()


class WriterAgent(BaseAgent):
    name = "WriterAgent"

    async def run(
        self,
        input_data: ResearchPaperInput,
        plan: PlannerOutput,
        literature: LiteratureOutput,
    ) -> WriterOutput:
        self.log(
            f"Drafting {len(plan.sections)} sections "
            f"with {len(literature.papers)} references…"
        )

        user_prompt = self._build_prompt(input_data, plan, literature)
        with self._timed("LLM drafting"):
            raw = await chat_complete(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.4,
                max_tokens=8192,  # extra headroom prevents mid-JSON truncation (falls back to 4096 if rejected)
            )

        data = self._parse_json(raw)
        sections = [DraftSection(**s) for s in data.get("sections", []) if s.get("section_name")]

        # ── Recover any planned/required sections dropped by truncation ───────
        missing_planned = self._find_missing_planned_sections(sections, plan)
        if missing_planned:
            self.log(
                f"Detected {len(missing_planned)} missing section(s) after initial draft "
                f"({', '.join(s.section_name for s in missing_planned)}); running follow-up pass…"
            )
            followup_prompt = self._build_followup_prompt(
                input_data, missing_planned, literature, sections
            )
            with self._timed("LLM follow-up drafting"):
                followup_raw = await chat_complete(
                    system_prompt=_SYSTEM_PROMPT,
                    user_prompt=followup_prompt,
                    temperature=0.3,
                    max_tokens=4096,
                )
            recovered = self._parse_followup_sections(followup_raw)
            merged_count = self._merge_recovered_sections(sections, recovered)
            self.log(f"Recovered {merged_count} missing section(s) via follow-up pass.")

        # ── Fail loudly if mandatory IEEE sections are still missing/empty ────
        still_missing = self._find_missing_mandatory_sections(sections)
        if still_missing:
            raise RuntimeError(
                f"Paper generation incomplete: missing required IEEE section(s): "
                f"{', '.join(still_missing)}. Please retry generation."
            )

        # Drop meta-sections (Title, Abstract, Index Terms, References) so they don't
        # duplicate exported document blocks or trigger false placeholder warnings.
        body_sections = [
            s for s in sections
            if _norm_section_key(s.section_name) not in _META_SECTION_NAMES
        ]

        output = WriterOutput(
            sections=body_sections,
            abstract=data.get("abstract", ""),
            index_terms=data.get("index_terms", plan.index_terms),
        )

        # ── Strip hallucinated citations not in the verified pool ─────────────
        valid_nums = {p.ref_number for p in literature.papers}
        output = self._sanitize_citations(output, valid_nums)

        # ── Enforce strict grounding against user input ───────────────────────
        output = self._enforce_grounding(output, input_data)

        # ── Ensure Fig. 1 is cited once in Methodology ─────────────────────────
        output = self._ensure_figure_citation(output)

        self.log(f"Drafted {len(output.sections)} sections.")
        return output

    # ── helpers ───────────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        d: ResearchPaperInput,
        plan: PlannerOutput,
        lit: LiteratureOutput,
    ) -> str:
        techs = ", ".join(d.technologies)

        # Citation pool — include title + topic/abstract snippet for accurate topical matching
        pool_text = self._format_pool_text(lit)

        # Section plan — section name + placeholder flag only (skip verbose guidance)
        plan_lines = []
        for s in plan.sections:
            flag = " [PLACEHOLDER]" if s.placeholder else ""
            plan_lines.append(f"  - {s.section_name}{flag}")
        plan_text = "\n".join(plan_lines)

        results_text = d.results.strip() if d.results else ""
        if results_text:
            results_line = f"Results: {results_text}"
        else:
            results_line = (
                "Results: NOT PROVIDED (blank). You MUST use explicit [TO BE FILLED: ...] "
                "placeholders in BOTH Abstract and Results and Discussion. Abstract and Conclusion "
                "must only describe what was built and what will be evaluated — NO invented numbers, "
                "design parameters (chunk size, k=N, dim), unlisted tools/versions, outcome claims, or comparative claims."
            )

        return f"""=== PROJECT INFO ===
Title: {d.title}
Problem: {d.problem_statement[:400]}
Description: {d.description[:400]}
Technologies: {techs}
Dataset: {d.dataset or "Not provided"}
Methodology: {d.methodology[:400]}
{results_line}
Venue: {d.target_venue or "Not specified"}

=== SECTIONS TO DRAFT ===
{plan_text}
(Note for Implementation: keep it generic using ONLY the listed Technologies; do not invent files, libraries, versions, or deployment containers.)

=== CITATION POOL ===
(Cite [n] ONLY when reference [n]'s title/topic matches the claim in that sentence.)
{pool_text}

=== FIGURE AVAILABLE ===
Fig. 1: Proposed system architecture and workflow for {d.title}
(You MUST cite "Fig. 1" once in Methodology.)

Draft all sections now. Return only the JSON object."""

    def _parse_json(self, raw: str) -> dict:
        # Strip markdown fences
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

        # Try clean parse first
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            self.logger.warning("Writer JSON parse failed (%s) — attempting repair…", exc)

        # ── Repair strategy: truncated JSON ──────────────────────────────────
        # The model cut off mid-string. Try to recover what was parsed so far.
        repaired = self._repair_truncated_json(cleaned)
        if repaired:
            self.logger.info("Writer JSON repaired successfully — recovered %d sections.", len(repaired.get("sections", [])))
            return repaired

        # ── Last resort fallback ──────────────────────────────────────────────
        self.logger.error("Writer JSON repair failed — returning empty draft.")
        return {
            "abstract": "[Abstract generation failed — please retry]",
            "index_terms": [],
            "sections": [
                {
                    "section_name": "Generation Error",
                    "content": "The Writer Agent output was truncated. Please try generating again.",
                    "is_placeholder": True,
                }
            ],
        }

    def _repair_truncated_json(self, text: str) -> dict | None:
        """
        Attempt to recover a truncated JSON response by:
        1. Extracting abstract and index_terms if present
        2. Extracting all complete section objects
        3. Discarding the incomplete trailing section
        """
        try:
            result = {}

            # Extract abstract
            abs_match = re.search(r'"abstract"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            if abs_match:
                result["abstract"] = abs_match.group(1)

            # Extract index_terms array
            it_match = re.search(r'"index_terms"\s*:\s*(\[[^\]]*\])', text)
            if it_match:
                try:
                    result["index_terms"] = json.loads(it_match.group(1))
                except Exception:
                    result["index_terms"] = []

            # Extract complete section objects (must have all 3 keys)
            sections = []
            # Match complete section objects: {...} with section_name, content, is_placeholder
            section_pattern = re.compile(
                r'\{\s*"section_name"\s*:\s*"([^"]+)"\s*,\s*'
                r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*'
                r'"is_placeholder"\s*:\s*(true|false)\s*\}',
                re.DOTALL,
            )
            for m in section_pattern.finditer(text):
                sections.append({
                    "section_name": m.group(1),
                    "content": m.group(2).replace("\\n", "\n").replace('\\"', '"'),
                    "is_placeholder": m.group(3) == "true",
                })

            result["sections"] = sections

            # Need at least abstract or some sections to be useful
            if result.get("abstract") or sections:
                return result

        except Exception as e:
            self.logger.debug("JSON repair exception: %s", e)

        return None

    # ── Missing section detection & follow-up recovery ────────────────────────

    def _find_missing_planned_sections(
        self, sections: List[DraftSection], plan: PlannerOutput
    ) -> List[Any]:
        present_keys = {
            _norm_section_key(s.section_name)
            for s in sections
            if s.content and s.content.strip()
        }
        missing = []
        for s in plan.sections:
            key = _norm_section_key(s.section_name)
            if key in _META_SECTION_NAMES:
                continue
            if not any(key in p or p in key for p in present_keys):
                missing.append(s)
        # Guarantee any mandatory IEEE section missing from the plan is also included
        planned_keys = {_norm_section_key(s.section_name) for s in plan.sections}
        from app.schemas.paper import IEEESectionPlan
        for req in _MANDATORY_SECTION_KEYS:
            if not any(req in p or p in req for p in present_keys) and not any(req in k for k in planned_keys):
                missing.append(IEEESectionPlan(section_name=req.title(), guidance=f"Draft {req} section.", placeholder=False))
        return missing

    def _find_missing_mandatory_sections(self, sections: List[DraftSection]) -> List[str]:
        present_keys = {
            _norm_section_key(s.section_name)
            for s in sections
            if s.content and s.content.strip()
        }
        return [
            req for req in _MANDATORY_SECTION_KEYS
            if not any(req in p for p in present_keys)
        ]

    def _build_followup_prompt(
        self,
        d: ResearchPaperInput,
        missing_sections: List[Any],
        lit: LiteratureOutput,
        existing: List[DraftSection],
    ) -> str:
        techs = ", ".join(d.technologies)
        pool_text = self._format_pool_text(lit)
        miss_text = "\n".join(f"  - {s.section_name}" for s in missing_sections)
        done_names = ", ".join(s.section_name for s in existing) or "None"
        results_line = (
            f"Results: {d.results.strip()}"
            if d.results and d.results.strip()
            else "Results: NOT PROVIDED (use [TO BE FILLED: ...] placeholders; NO invented numbers or comparative claims)."
        )
        return f"""The previous draft completed only: {done_names}.
Now draft ONLY these remaining IEEE sections concisely so the JSON completes cleanly:
{miss_text}

=== PROJECT INFO ===
Title: {d.title}
Technologies: {techs}
Dataset: {d.dataset or "Not provided"}
Methodology: {d.methodology[:350]}
{results_line}

=== CITATION POOL ===
(Cite [n] ONLY when reference [n]'s title/topic matches the claim in that sentence.)
{pool_text}

Return ONLY valid JSON: {{"sections": [{{"section_name": "<name>", "content": "<text>", "is_placeholder": false}}]}}."""

    def _parse_followup_sections(self, raw: str) -> List[DraftSection]:
        parsed = self._parse_json(raw)
        recovered: List[DraftSection] = []
        for item in parsed.get("sections", []):
            name = item.get("section_name", "").strip()
            content = item.get("content", "").strip()
            if name and content and name != "Generation Error":
                recovered.append(DraftSection(**item))
        return recovered

    def _merge_recovered_sections(
        self, existing: List[DraftSection], recovered: List[DraftSection]
    ) -> int:
        present_keys = {
            _norm_section_key(s.section_name)
            for s in existing
            if s.content and s.content.strip()
        }
        added = 0
        for sec in recovered:
            key = _norm_section_key(sec.section_name)
            if key in present_keys or key in _META_SECTION_NAMES:
                continue
            existing.append(sec)
            present_keys.add(key)
            added += 1
        return added

    # ── Citation pool formatting & alignment ──────────────────────────────────

    @staticmethod
    def _format_pool_text(lit: LiteratureOutput) -> str:
        if not lit.papers:
            return "  (No papers retrieved)"
        pool_lines = []
        for p in lit.papers:
            first_author = p.authors[0] if p.authors else "Unknown"
            year = p.year or "n.d."
            line = f"  [{p.ref_number}] {first_author}, \"{p.title[:90]}\", {year}."
            if p.abstract:
                line += f" Topic: {p.abstract[:160]}"
            pool_lines.append(line)
        return "\n".join(pool_lines)

    # ── Citation sanitization ─────────────────────────────────────────────────

    def _sanitize_citations(
        self,
        writer_output: WriterOutput,
        valid_ref_numbers: set,
    ) -> WriterOutput:
        """
        Remove any bracketed citation numbers that are NOT present in the
        verified literature pool.

        Handles:
          • Single:           [3]        → removed if 3 not in pool
          • Comma-separated:  [1, 3, 5]  → keeps only valid numbers, e.g. [1, 5]
          • Ranges:           [1-3]      → expands to [1, 2, 3], keeps valid subset

        An entire bracket is dropped (not replaced with a placeholder text) when
        none of its numbers survive, so the surrounding prose still reads cleanly.
        """
        def _clean(text: str) -> str:
            def _replace(m: re.Match) -> str:
                inner = m.group(1)
                kept: List[int] = []
                for part in re.split(r"[,\s]+", inner):
                    part = part.strip()
                    if not part:
                        continue
                    # Range notation: "1-3" or "1\u20133"
                    range_m = re.match(r"^(\d+)[\u2013\-](\d+)$", part)
                    if range_m:
                        start, end = int(range_m.group(1)), int(range_m.group(2))
                        kept.extend(n for n in range(start, end + 1) if n in valid_ref_numbers)
                    else:
                        try:
                            n = int(part)
                            if n in valid_ref_numbers:
                                kept.append(n)
                        except ValueError:
                            pass
                if not kept:
                    return ""  # drop the entire bracket
                # Preserve original order, deduplicate
                seen: set = set()
                ordered = [x for x in kept if not (x in seen or seen.add(x))]  # type: ignore[func-returns-value]
                return "[" + ", ".join(str(n) for n in ordered) + "]"

            return re.sub(r"\[([0-9,\s\-\u2013]+)\]", _replace, text)

        # Count removed citations for logging
        all_before = re.findall(r"\[([0-9,\s\-\u2013]+)\]",
                                writer_output.abstract + " " +
                                " ".join(s.content for s in writer_output.sections))

        clean_abstract = _clean(writer_output.abstract)
        clean_sections = [
            DraftSection(
                section_name=sec.section_name,
                content=_clean(sec.content),
                is_placeholder=sec.is_placeholder,
            )
            for sec in writer_output.sections
        ]

        all_after = re.findall(r"\[([0-9,\s\-\u2013]+)\]",
                               clean_abstract + " " +
                               " ".join(s.content for s in clean_sections))
        removed = len(all_before) - len(all_after)
        if removed:
            self.logger.warning(
                "Sanitizer removed %d ghost citation(s) not in the verified pool "
                "(valid pool: %s).",
                removed,
                sorted(valid_ref_numbers),
            )
        else:
            self.logger.debug("Citation sanitizer: all citations are within pool.") if not removed else None

        return WriterOutput(
            sections=clean_sections,
            abstract=clean_abstract,
            index_terms=writer_output.index_terms,
        )

    def _ensure_figure_citation(self, writer_output: WriterOutput) -> WriterOutput:
        """
        Ensures that Fig. 1 is cited once in the Methodology section.
        """
        updated_sections = []
        found_methodology = False

        for sec in writer_output.sections:
            if "methodology" in sec.section_name.lower():
                found_methodology = True
                content = sec.content
                if not re.search(r"(?:Fig\.|Figure)\s*1\b", content, re.IGNORECASE):
                    clause = " The overall methodology and system workflow are illustrated in Fig. 1."
                    if content.strip().endswith("."):
                        content = content.rstrip() + clause
                    else:
                        content = content.rstrip() + "." + clause
                updated_sections.append(
                    DraftSection(
                        section_name=sec.section_name,
                        content=content,
                        is_placeholder=sec.is_placeholder,
                    )
                )
            else:
                updated_sections.append(sec)

        # Fallback if no section named methodology exists
        if not found_methodology and updated_sections:
            first_sec = updated_sections[0]
            content = first_sec.content
            if not re.search(r"(?:Fig\.|Figure)\s*1\b", content, re.IGNORECASE):
                content += " The system architecture is depicted in Fig. 1."
            updated_sections[0] = DraftSection(
                section_name=first_sec.section_name,
                content=content,
                is_placeholder=first_sec.is_placeholder,
            )

        return WriterOutput(
            sections=updated_sections,
            abstract=writer_output.abstract,
            index_terms=writer_output.index_terms,
        )

    # ── Grounding enforcement ─────────────────────────────────────────────────

    def _enforce_grounding(
        self,
        writer_output: WriterOutput,
        input_data: ResearchPaperInput,
    ) -> WriterOutput:
        """
        Deterministically replace ungrounded numbers, metrics, hyperparameters,
        design parameters (chunk size/overlap, top-k=N, embedding dims), named models,
        unlisted libraries/tools, software versions, index types, sample sizes, and
        unsupported comparative/outcome claims using user input as the allow-list.
        """
        allowed_norm, allowed_compact = build_user_allowlist(input_data)
        has_results = bool(input_data.results and input_data.results.strip())

        def _is_grounded(token: str) -> bool:
            return is_token_grounded(token, allowed_norm, allowed_compact)

        def _replace_if_ungrounded(
            text: str,
            pattern: str,
            placeholder: str | Callable[[str, re.Match], str],
            flags: int = re.IGNORECASE,
        ) -> str:
            def _sub(m: re.Match) -> str:
                matched = m.group(0)
                if _is_grounded(matched):
                    return matched
                if callable(placeholder):
                    return placeholder(text, m)
                return placeholder

            return re.sub(pattern, _sub, text, flags=flags)

        def _pct_placeholder(full_text: str, m: re.Match) -> str:
            window = full_text[max(0, m.start() - 35):min(len(full_text), m.end() + 35)].lower()
            if any(k in window for k in ("accuracy", "top-1", "top‑1", "precision", "recall")):
                return "[TO BE FILLED: accuracy]"
            return "[TO BE FILLED: metric]"

        def _version_repl(_full_text: str, m: re.Match) -> str:
            tool = m.group(1)
            if tool.lower() in _VERSION_STOPWORDS:
                return m.group(0)
            if _is_grounded(tool):
                return tool
            return "[TO BE FILLED: tool]"

        def _hyphen_model_repl(_full_text: str, m: re.Match) -> str:
            token = m.group(1)
            if _is_grounded(token):
                return m.group(0)
            if _is_hyphenated_model_id(token):
                return "[TO BE FILLED: model name]"
            return m.group(0)

        def _camelcase_tool_repl(_full_text: str, m: re.Match) -> str:
            token = m.group(1)
            if _is_grounded(token) or token.lower() in _NON_TOOL_CAMELCASE:
                return token
            if "pdf" in token.lower():
                return "a PDF parser"
            return "[TO BE FILLED: tool]"

        # Ordered rules: specific multi-word parameters/metrics before standalone specifics
        rules: List[Tuple[str, str | Callable[[str, re.Match], str], int]] = [
            # Chunk sizes & overlaps (grammatical phrasing first)
            (
                r"\b\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\s+(?:chunks?|segments?|windows?)\b",
                "chunks of [TO BE FILLED: chunk size]",
                re.IGNORECASE,
            ),
            (
                r"\b(?:with\s+)?(?:a\s+)?\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\s+overlap\b",
                lambda _t, m: ("with " if m.group(0).lower().startswith("with ") else "") + "[TO BE FILLED: chunk overlap] overlap",
                re.IGNORECASE,
            ),
            (
                r"\b\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\b",
                "[TO BE FILLED: chunk size]",
                re.IGNORECASE,
            ),
            # Top-k with numeric values (plain 'top-k' without a value stays intact)
            (
                r"\btop[-\u2010-\u2012\u2212\s]*k\s*\(\s*k\s*=\s*\d+\s*\)",
                "top-k ([TO BE FILLED: top-k value])",
                re.IGNORECASE,
            ),
            (
                r"\bk\s*=\s*\d+\b",
                "[TO BE FILLED: top-k value]",
                re.IGNORECASE,
            ),
            (
                r"\btop[-\u2010-\u2012\u2212]\d+\b",
                lambda _t, m: m.group(0) if "top-1" in m.group(0).lower() else "top-[TO BE FILLED: top-k value]",
                re.IGNORECASE,
            ),
            # Embedding dimensions
            (
                r"\b\d+[-\u2010-\u2012\u2212\s]*(?:dimensional|dim)\b",
                "[TO BE FILLED: embedding dimension]",
                re.IGNORECASE,
            ),
            (
                r"\bdimensions?\s*(?:of|=|:)?\s*\d+\b",
                "dimension [TO BE FILLED: embedding dimension]",
                re.IGNORECASE,
            ),
            # Index types
            (
                r"\b(?:IndexFlatL2|IndexFlatIP|IndexIVFFlat|flat\s+index|IVF(?:PQ|Flat)?\s+index|HNSW\s+index|Annoy\s+index)\b",
                "vector index",
                re.IGNORECASE,
            ),
            # Study / sample sizes
            (
                r"\b(?:a\s+sample\s+of\s+)?\d[\d,]*\s+(?:students?|users?|participants?|subjects?|respondents?|volunteers?|patients?)\b",
                "[TO BE FILLED: sample size]",
                re.IGNORECASE,
            ),
            # Learning rates (labeled or scientific notation like 1e-4 / 1e‑4)
            (
                r"(?:learning\s+rate(?:\s+of)?|lr)\s*(?:is|=|:)?\s*(?:\d+(?:\.\d+)?\s*[eE][\-–\u2010-\u2012\u2212+]?\d+|0\.\d+)",
                "learning rate [TO BE FILLED: learning rate]",
                re.IGNORECASE,
            ),
            (
                r"(?<![A-Za-z0-9])\d+(?:\.\d+)?[eE][\-–\u2010-\u2012\u2212]\d+\b",
                "[TO BE FILLED: learning rate]",
                re.IGNORECASE,
            ),
            # Named metrics without % (F1, mAP, AUC)
            (
                r"\bF1(?:[-\s]*score)?\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?%?",
                "[TO BE FILLED: F1 score]",
                re.IGNORECASE,
            ),
            (
                r"\b(?:mAP|AUC)\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?%?",
                "[TO BE FILLED: accuracy]",
                re.IGNORECASE,
            ),
            # Percentages (e.g. 94.3%, ±20 %, 99 %)
            (
                r"(?:(?:sub[-\u2010-\u2012\u2212\s]*|~|±|around|approximately|up\s+to)\s*)?\d+(?:\.\d+)?\s*%",
                _pct_placeholder,
                re.IGNORECASE,
            ),
            # Memory / model sizes
            (
                r"\b\d+(?:\.\d+)?\s*(?:MB|GB|KB|MiB|GiB|TB|kB)\b",
                "[TO BE FILLED: model size]",
                re.IGNORECASE,
            ),
            # Inference latency / runtime in ms
            (
                r"(?:(?:\b(?:sub|under|below)[-\u2010-\u2012\u2212\s]*)|~)?\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?)\b",
                "[TO BE FILLED: latency]",
                re.IGNORECASE,
            ),
            # Epochs & batch size
            (
                r"\b\d+\s+epochs?\b",
                "[TO BE FILLED: epochs]",
                re.IGNORECASE,
            ),
            (
                r"\bbatch\s+size(?:\s+of)?\s*(?:is|=|:)?\s*\d+\b",
                "batch size [TO BE FILLED: batch size]",
                re.IGNORECASE,
            ),
            # Hardware models with invented version/series numbers
            (
                r"\bRaspberry\s+Pi\s+\d+(?:\s*B\+?)?\b",
                "[TO BE FILLED: hardware]",
                re.IGNORECASE,
            ),
            (
                r"\bNVIDIA\s+(?:Jetson\s+[A-Za-z0-9]+|(?:RTX|GTX|Tesla)\s+\d+[A-Za-z]*)\b|\b(?:Jetson\s+(?:Nano|Xavier|Orin|TX\d)|(?:RTX|GTX)\s+\d{3,4}(?:\s*Ti)?|Tesla\s+[VTPA]\d+|A100|H100)\b",
                "[TO BE FILLED: hardware]",
                re.IGNORECASE,
            ),
            # Dataset splits & counts not present in input
            (
                r"\b\d{1,2}/\d{1,2}/\d{1,2}\s+(?:train/validation/test|train/val/test|split)\b",
                "[TO BE FILLED: dataset split]",
                re.IGNORECASE,
            ),
            (
                r"\b\d[\d,]*\s*(?:images|samples|classes|instances)\b",
                "[TO BE FILLED: dataset size]",
                re.IGNORECASE,
            ),
            (
                r"\b\d+[-\u2010-\u2012\s]*class(?:es)?\b",
                "[TO BE FILLED: number of classes]",
                re.IGNORECASE,
            ),
            (
                r"\b\d+(?:\.\d+)?\s*°",
                "[TO BE FILLED: angle]",
                0,
            ),
            # Software/library version strings (e.g. Python 3.10, TensorFlow 2.12, TensorFlow 2.x)
            (
                r"\b([A-Za-z][A-Za-z0-9+#._-]{1,24})\s+(?:v?\d+\.\d+(?:\.\d+)?|v?\d+\.x)\b(?!\s*(?:%|MB|GB|KB|MiB|GiB|TB|kB|ms|msec))",
                _version_repl,
                re.IGNORECASE,
            ),
            # Explicit PDF parser libraries & unlisted infrastructure/ML tools
            (
                r"\b(?:PyMuPDF|fitz|PyPDF2|pypdf|pdfplumber|pdfminer|Tesseract)\b",
                "a PDF parser",
                re.IGNORECASE,
            ),
            (
                r"\b(?:Docker|Kubernetes|Podman|Redis|PostgreSQL|MySQL|SQLite|MongoDB|Nginx|Gunicorn|Uvicorn|ChromaDB|Pinecone|Weaviate|Milvus|Qdrant|Streamlit|Gradio|Flask|Django|Celery|Kafka|Raspbian|TensorRT|ONNX|PyTorch|Keras|scikit-learn|SciPy|Pandas|NumPy|HuggingFace|MLflow)\b",
                "[TO BE FILLED: tool]",
                re.IGNORECASE,
            ),
            # Named model variants & generic hyphenated model identifiers (quoted or unquoted)
            (
                r"(?:'|\")?\b([A-Za-z][A-Za-z0-9]*(?:[-\u2010-\u2012][A-Za-z0-9]+){1,4})\b(?:'|\")?",
                _hyphen_model_repl,
                0,
            ),
            # Generic CamelCase / mixed-case library/model identifiers not in user input
            (
                r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b",
                _camelcase_tool_repl,
                0,
            ),
        ]

        comparative_patterns = [
            r"\b(?:significantly\s+)?outperform(?:s|ed|ing)?\b",
            r"\bstate[-\u2010-\u2012\u2212\s]+of[-\u2010-\u2012\u2212\s]+the[-\u2010-\u2012\u2212\s]+art\b",
            r"\bcompetitive\s+(?:accuracy|performance|results)\b",
            r"\bsuperior\s+(?:accuracy|performance|results)\b",
        ]

        def _strip_stray_numbers(text: str) -> str:
            """Replace ungrounded standalone Arabic numbers outside citations, Fig/Table refs, years, and dimensions."""
            protected: List[Tuple[int, int]] = []
            for p_pat in (
                r"\[[^\]]+\]",
                r"(?:Fig\.|Figure|Table|Section)\s*\d+\b",
                r"\b(?:19|20)\d{2}\b",
                r"\b\d+\s*[x×]\s*\d+\b",
            ):
                for pm in re.finditer(p_pat, text, re.IGNORECASE):
                    protected.append((pm.start(), pm.end()))

            def _is_protected(s: int, e: int) -> bool:
                return any(ps <= s and e <= pe for ps, pe in protected)

            def _num_sub(m: re.Match) -> str:
                if _is_protected(m.start(), m.end()):
                    return m.group(0)
                tok = m.group(0)
                if _is_grounded(tok):
                    return tok
                return "[TO BE FILLED: value]"

            return re.sub(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?(?![A-Za-z0-9_.\-])", _num_sub, text)

        def _strip_outcome_claims(text: str, section_role: str) -> str:
            """When Results is blank, remove or neutralize invented outcome claims and unsupported 'accurate'/'effective' assertions."""
            if has_results:
                return text

            sentences = _split_sentences(text)
            cleaned: List[str] = []
            added_eval_note = False

            for sent in sentences:
                s = sent.strip()
                if not s:
                    continue

                is_outcome = any(re.search(p, s, re.IGNORECASE) for p in _OUTCOME_CLAIM_PATTERNS)
                if is_outcome:
                    if not added_eval_note:
                        added_eval_note = True
                        if section_role == "abstract":
                            cleaned.append(
                                "Experimental evaluation of system latency and accuracy remains [TO BE FILLED: experimental evaluation]."
                            )
                        elif section_role == "conclusion":
                            cleaned.append(
                                "Quantitative evaluation of the proposed architecture remains [TO BE FILLED: experimental evaluation]."
                            )
                        elif section_role == "results":
                            cleaned.append(
                                "Experimental evaluation is pending ([TO BE FILLED: quantitative evaluation])."
                            )
                    continue

                # Neutralize ungrounded outcome adjectives like "delivers accurate" / "provide accurate" / "effective responses"
                s = re.sub(
                    r"\b(delivers?|provides?|offers?|produces?|obtains?|ensures?)\s+(?:highly\s+|competitive\s+)?accurate\s*,?\s*",
                    "is designed to generate ",
                    s,
                    flags=re.IGNORECASE,
                )
                s = re.sub(
                    r"\b(?:provide|deliver|produce|achieve|maintain)\s+(?:highly\s+|diagnostic\s+)?(?:accurate|accuracy|effective)\b",
                    "target [TO BE FILLED: evaluation metric]",
                    s,
                    flags=re.IGNORECASE,
                )
                if section_role != "related_work":
                    # Avoid modifying problem-statement negation phrases ("lack accurate answers", "cannot achieve")
                    if not re.search(r"\b(?:lack|struggle|fail|cannot|without|difficult)\b", s, re.IGNORECASE):
                        if not is_token_grounded("effective", allowed_norm, allowed_compact):
                            s = re.sub(r"\beffective\b", "intended", s, flags=re.IGNORECASE)
                        if not is_token_grounded("accurate", allowed_norm, allowed_compact):
                            s = re.sub(r"\baccurate\s*,?\s*", "", s, flags=re.IGNORECASE)

                cleaned.append(s)

            return " ".join(cleaned)

        def _clean_uncited_related_work(text: str) -> str:
            """Remove uncited Related Work claims ('validated'/'demonstrated'/'shown in prior') that lack [n]."""
            sentences = _split_sentences(text)
            kept: List[str] = []
            for sent in sentences:
                s = sent.strip()
                if not s:
                    continue
                if _sentence_has_uncited_rw_claim(s):
                    # Try keeping only the leading architectural clause if the uncited claim follows a comma
                    prefix_m = re.match(
                        r"^([^,]+),\s*(?:a\s+technique\s+|which\s+has\s+been\s+|as\s+)?(?:validated|demonstrated|shown)\b.*$",
                        s,
                        re.IGNORECASE,
                    )
                    if prefix_m and len(prefix_m.group(1).split()) >= 5:
                        kept.append(prefix_m.group(1).rstrip() + ".")
                    continue
                kept.append(s)
            return " ".join(kept)

        def _ground_text(text: str, section_role: str = "body") -> str:
            out = text
            for pattern, repl, fl in rules:
                out = _replace_if_ungrounded(out, pattern, repl, flags=fl)
            out = _strip_stray_numbers(out)
            if not has_results:
                for comp_pat in comparative_patterns:
                    out = re.sub(
                        comp_pat,
                        "[TO BE FILLED: comparative evaluation]",
                        out,
                        flags=re.IGNORECASE,
                    )
            out = _strip_outcome_claims(out, section_role=section_role)
            if section_role == "related_work":
                out = _clean_uncited_related_work(out)
            return _clean_sentence_readability(out)

        clean_abstract = _ground_text(writer_output.abstract, section_role="abstract")
        if not has_results and "[TO BE FILLED:" not in clean_abstract:
            clean_abstract = (
                clean_abstract.rstrip()
                + " Experimental results remain [TO BE FILLED: evaluation metrics]."
            )

        clean_sections: List[DraftSection] = []
        for sec in writer_output.sections:
            sec_lower = sec.section_name.lower()
            role = (
                "results" if "result" in sec_lower
                else "conclusion" if "conclusion" in sec_lower
                else "related_work" if "related" in sec_lower
                else "body"
            )
            content = _ground_text(sec.content, section_role=role)
            is_ph = sec.is_placeholder
            if not has_results and role == "results":
                is_ph = True
                if "[TO BE FILLED:" not in content:
                    content = (
                        content.rstrip()
                        + " Quantitative performance metrics are [TO BE FILLED: accuracy, latency, and model size]."
                    )
            clean_sections.append(
                DraftSection(
                    section_name=sec.section_name,
                    content=content,
                    is_placeholder=is_ph,
                )
            )

        return WriterOutput(
            sections=clean_sections,
            abstract=clean_abstract,
            index_terms=writer_output.index_terms,
        )


def _clean_sentence_readability(text: str) -> str:
    """Normalize punctuation/whitespace and ensure no empty or conjunction-dangling sentences."""
    out = re.sub(r"[ \t]{2,}", " ", text).strip()
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"[,;]\s*\.", ".", out)
    out = re.sub(r"\.\s*\.", ".", out)

    raw_sentences = _split_sentences(out)
    kept: List[str] = []
    for sent in raw_sentences:
        s = sent.strip()
        if not s or re.fullmatch(r"[.,;:!?\s]+", s):
            continue
        # Remove leading comma or dangling conjunction + comma left by stripped clauses
        s = re.sub(r"^(?:(?:And|But|Or|Nor|Yet|So)[,;]\s*|,\s*)", "", s)
        # Drop sentence that collapsed to just a bare conjunction
        if re.fullmatch(r"(?:And|But|Or|Nor|Yet|So)\.?", s, re.IGNORECASE):
            continue
        if s and s[0].islower():
            s = s[0].upper() + s[1:]
        kept.append(s)

    return " ".join(kept)


_CITATION_EXPR_RE = re.compile(
    r"\[(\d+)\]\s*[-–\u2010-\u2012\u2212]\s*\[(\d+)\]|\[([0-9,\s\-–\u2010-\u2012\u2212]+)\]"
)


def _expand_citation_match(m: re.Match, valid_ref_numbers: set[int]) -> List[int]:
    """Expand a bracketed citation match ([5], [1, 3], [1-3], or [1]-[3]) to valid ints."""
    nums: List[int] = []
    if m.group(1) and m.group(2):
        a, b = int(m.group(1)), int(m.group(2))
        lo, hi = min(a, b), max(a, b)
        if hi - lo <= 30:
            nums.extend(n for n in range(lo, hi + 1) if n in valid_ref_numbers)
    else:
        inner = m.group(3) or ""
        for part in re.split(r"[,\s]+", inner):
            part = part.strip()
            if not part:
                continue
            range_m = re.match(r"^(\d+)[\-–\u2010-\u2012\u2212](\d+)$", part)
            if range_m:
                start, end = int(range_m.group(1)), int(range_m.group(2))
                lo, hi = min(start, end), max(start, end)
                if hi - lo <= 30:
                    nums.extend(n for n in range(lo, hi + 1) if n in valid_ref_numbers)
            else:
                try:
                    n = int(part)
                    if n in valid_ref_numbers:
                        nums.append(n)
                except ValueError:
                    pass
    seen: set[int] = set()
    return [x for x in nums if not (x in seen or seen.add(x))]  # type: ignore[func-returns-value]


def align_citations_and_references(
    writer_output: WriterOutput,
    literature: LiteratureOutput,
) -> Tuple[WriterOutput, LiteratureOutput]:
    """
    Renumber in-text citations in order of first appearance (Abstract -> sections)
    and drop uncited references from LiteratureOutput so every reference is cited.
    """
    ref_map: Dict[int, PaperReference] = {p.ref_number: p for p in literature.papers}
    valid_nums = set(ref_map.keys())
    old_to_new: Dict[int, int] = {}

    def _register_appearance(text: str) -> None:
        for m in _CITATION_EXPR_RE.finditer(text):
            for n in _expand_citation_match(m, valid_nums):
                if n not in old_to_new:
                    old_to_new[n] = len(old_to_new) + 1

    _register_appearance(writer_output.abstract)
    for sec in writer_output.sections:
        _register_appearance(sec.content)

    def _rewrite_text(text: str) -> str:
        def _repl(m: re.Match) -> str:
            expanded = _expand_citation_match(m, valid_nums)
            mapped: List[int] = []
            seen: set[int] = set()
            for n in expanded:
                new_n = old_to_new.get(n)
                if new_n is not None and new_n not in seen:
                    seen.add(new_n)
                    mapped.append(new_n)
            if not mapped:
                return ""
            return "[" + ", ".join(str(x) for x in mapped) + "]"

        rewritten = _CITATION_EXPR_RE.sub(_repl, text)
        # Clean extra space left if invalid bracket dropped before punctuation
        return re.sub(r"\s+([.,;:])", r"\1", rewritten)

    new_abstract = _rewrite_text(writer_output.abstract)
    new_sections = [
        DraftSection(
            section_name=sec.section_name,
            content=_rewrite_text(sec.content),
            is_placeholder=sec.is_placeholder,
        )
        for sec in writer_output.sections
    ]

    ordered_old_nums = [old for old, _ in sorted(old_to_new.items(), key=lambda kv: kv[1])]
    new_papers = [
        ref_map[old].model_copy(update={"ref_number": old_to_new[old]})
        for old in ordered_old_nums
    ]

    return (
        WriterOutput(
            sections=new_sections,
            abstract=new_abstract,
            index_terms=writer_output.index_terms,
        ),
        LiteratureOutput(
            papers=new_papers,
            query_used=literature.query_used,
        ),
    )
