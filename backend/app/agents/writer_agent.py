"""
Writer Agent
────────────
Drafts each IEEE section using ONLY the user's input and the verified
citation pool. Never invents references or experimental results.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.agents.base import BaseAgent
from app.agents.grounding import (
    CITATION_EXPR_RE as _CITATION_EXPR_RE,
    NON_TOOL_CAMELCASE as _NON_TOOL_CAMELCASE,
    OUTCOME_CLAIM_PATTERNS as _OUTCOME_CLAIM_PATTERNS,
    SENTENCE_SPLIT_RE as _SENTENCE_SPLIT_RE,
    VERSION_STOPWORDS as _VERSION_STOPWORDS,
    FactSheet,
    build_sentence_citation_allowlist,
    build_user_allowlist,
    expand_citation_match as _expand_citation_match,
    extract_concrete_specifics,
    extract_fact_sheet,
    format_fact_sheet_for_prompt,
    is_hyphenated_model_id as _is_hyphenated_model_id,
    is_specific_allowed,
    is_token_grounded,
    mask_placeholders,
    merge_adjacent_placeholders,
    norm_for_grounding as _norm_for_grounding,
    normalize_unicode_text,
    reference_author_surnames,
    restore_placeholders,
    sanitize_malformed_placeholders,
    sentence_has_uncited_rw_claim as _sentence_has_uncited_rw_claim,
    split_sentences as _split_sentences,
)
from app.agents.llm_client import TruncatedResponseError, chat_complete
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
1. Draft each requested IEEE body section in formal academic English matching IEEE conference paper depth:
   - Introduction: 140-180 words
   - Related Work: 140-180 words (organized with `### ` subsections if helpful; cite relevant references)
   - Methodology: 170-220 words (use `### ` subsections, include 1 grounded `$$...$$` equation, cite "Fig. 1", and reference `Table I`)
   - Implementation: 120-160 words (use `### ` subsections if helpful; stay strictly within Fact Sheet)
   - Results and Discussion: 130-180 words (use `### ` subsections; summarize results or evaluation plan with a table)
   - Conclusion: 90-120 words
   - Future Work: 60-90 words
   (Do NOT write the Abstract here; it will be drafted separately after all body sections finish.)
2. STRUCTURAL FORMATTING (IEEE CONFERENCE STYLE):
   - Subsections: Divide multi-part sections (such as Related Work, Methodology, Implementation, Results and Discussion) using concise Markdown subheadings `### Subsection Title` separated by blank lines (do NOT prefix A., B. — numbering is added automatically).
   - Equation: In Methodology, include ONE grounded display equation on its own paragraph delimited by `$$ ... $$` (e.g., weighted scoring, threshold condition, or RMSE/loss formulation strictly grounded in your methodology with NO invented numeric constants), referenced in prose as `(1)`. Always wrap inline mathematical variables and symbols in `$...$` (for example, `$I_t$`, `$\theta$`, `$w_m$`); NEVER use `\\(...\\)` or un-delimited parentheses `(\theta)`. Inside JSON strings, double-escape EVERY LaTeX backslash as `\\\\` (so `\\frac`, `\\theta`, `\\tilde`, `\\cdot` survive JSON parsing).
   - Table: Include at least ONE compact grounded Markdown pipe table (2-4 columns, 3-5 rows) preceded on the line immediately above by `Table: <Short Descriptive Title>`, e.g. summarizing ONLY Approved Fact Sheet components/parameters in Methodology/Implementation (`Table I`) and/or a `Table: Planned Evaluation Metrics` schema using `[TO BE FILLED: ...]` cells in Results and Discussion when Results are blank. NEVER invent hardware specs or metrics in tables.
3. FACT SHEET BOUNDARY (CRITICAL): Draft strictly from the APPROVED FACT SHEET and the verified CITATION POOL. Every claim in Related Work saying "validated", "demonstrated", or "shown in prior studies" MUST have a matching citation [n] whose title/abstract supports it.
4. Do NOT invent any citation numbers beyond what is in the pool.
5. GROUNDING RULE (CRITICAL): Any number, physical/engineering unit, metric (%, MB, ms, FPS, Hz, kW, dB, accuracy, F1, RMSE), hyperparameter (epochs, learning rate, batch size, top-k=N, chunk size/overlap, embedding dimension), named model variant, unlisted library/tool/protocol/dataset, software version, hardware model/version, index type, or study/sample size MUST come explicitly from the APPROVED FACT SHEET (or be backed by [n] on that sentence).
   - Only use tools/technologies/datasets listed in the APPROVED FACT SHEET.
   - If a specific value is NOT in the Fact Sheet, NEVER invent it — write generic wording or an explicit placeholder such as [TO BE FILLED: parameter], [TO BE FILLED: model name], [TO BE FILLED: dataset], [TO BE FILLED: accuracy], or [TO BE FILLED: epochs].
6. IMPLEMENTATION SECTION RULE: If the user supplied no implementation details beyond Technologies, keep the Implementation section generic and built ONLY from the Fact Sheet — do NOT invent filenames, endpoints, libraries, version numbers, containerization, or deployment details.
7. NO INVENTED RESULTS OR COMPARATIVE CLAIMS: NEVER write comparative claims ("outperforms", "state-of-the-art", "competitive accuracy") or outcome claims ("preliminary evaluations demonstrate", "early results suggest", "demonstrates the feasibility", "delivers accurate") unless backed by the user's Results field.
8. When Results is blank / "Not provided", Conclusion MUST only describe what was built and what will be evaluated, and Results and Discussion MUST explain the planned evaluation protocol cleanly using `### Planned Evaluation Protocol` and a compact `Table: Planned Evaluation Metrics` table with `[TO BE FILLED: ...]` cells (with "is_placeholder": true on Results and Discussion).
9. A system architecture diagram exists as "Fig. 1: <caption>". You MUST cite it once in the Methodology section as "Fig. 1" (e.g., "The proposed architecture is illustrated in Fig. 1.").
10. Return ONLY a valid JSON object — no text before or after. Schema:
{
  "index_terms": ["term1", "term2", "term3", "term4"],
  "sections": [
    {"section_name": "<name>", "content": "<text>", "is_placeholder": false}
  ]
}
"""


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
    MAX_SECTION_RETRIES = 2
    MAX_WRITER_TOTAL_SECONDS = 180.0

    async def run(
        self,
        input_data: ResearchPaperInput,
        plan: PlannerOutput,
        literature: LiteratureOutput,
    ) -> WriterOutput:
        writer_start = time.monotonic()
        self.initial_json_parse_failed = False
        self.log(
            f"Drafting {len(plan.sections)} sections "
            f"with {len(literature.papers)} references…"
        )

        body_plan = [
            s for s in plan.sections
            if _norm_section_key(s.section_name) not in _META_SECTION_NAMES
        ] or list(plan.sections)
        batch_size = 3
        section_batches = [
            body_plan[i : i + batch_size]
            for i in range(0, len(body_plan), batch_size)
        ]

        sections: List[DraftSection] = []
        index_terms = list(plan.index_terms or [])
        truncated_batch = False

        for batch_idx, batch_plan in enumerate(section_batches):
            pending_in_batch = [
                ps for ps in batch_plan
                if not any(
                    _norm_section_key(ps.section_name) in _norm_section_key(es.section_name)
                    or _norm_section_key(es.section_name) in _norm_section_key(ps.section_name)
                    for es in sections
                    if es.content and es.content.strip()
                )
            ]
            if not pending_in_batch:
                continue

            self._check_writer_budget(writer_start)
            batch_prompt = self._build_batch_prompt(input_data, pending_in_batch, literature, sections)
            try:
                with self._timed(f"LLM drafting batch {batch_idx + 1}/{len(section_batches)}"):
                    raw = await chat_complete(
                        system_prompt=_SYSTEM_PROMPT,
                        user_prompt=batch_prompt,
                        temperature=0.4,
                        max_tokens=4096,
                        json_mode=True,
                        raise_on_truncation=True,
                    )
                parse_source = raw
            except TruncatedResponseError as exc:
                self.logger.warning(
                    "Writer batch %d/%d truncated (finish_reason=%s); salvaging complete sections and switching to retry recovery.",
                    batch_idx + 1,
                    len(section_batches),
                    exc.finish_reason,
                )
                parse_source = exc.partial_content or ""
                truncated_batch = True
                if batch_idx == 0:
                    self.initial_json_parse_failed = True

            data = self._parse_json(parse_source)
            parse_failed = bool(data.pop("_parse_failed", False))
            if parse_failed and batch_idx == 0:
                self.initial_json_parse_failed = True

            if data.get("index_terms") and batch_idx == 0:
                index_terms = list(data["index_terms"])

            batch_secs = [
                DraftSection(**s)
                for s in data.get("sections", [])
                if s.get("section_name")
                and _norm_section_key(s.get("section_name", "")) != "generation error"
                and (s.get("content") or "").strip()
            ]
            added = self._merge_recovered_sections(sections, batch_secs)
            if batch_idx > 0 and added > 0:
                self.log(f"Recovered {added} missing section(s) via follow-up pass.")

            if truncated_batch or parse_failed:
                break
            if not self._find_missing_planned_sections(sections, plan):
                break

        # ── Step A: Batch follow-up JSON pass if partial JSON succeeded ───────
        missing_planned = self._find_missing_planned_sections(sections, plan)
        if missing_planned and sections and not self.initial_json_parse_failed:
            self._check_writer_budget(writer_start)
            self.log(
                f"Detected {len(missing_planned)} missing section(s) after batched draft "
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
                    json_mode=True,
                )
            recovered = self._parse_followup_sections(followup_raw)
            merged_count = self._merge_recovered_sections(sections, recovered)
            self.log(f"Recovered {merged_count} missing section(s) via follow-up pass.")

        # ── Step B: Plain-text per-section retries for anything still missing ──
        still_missing_planned = self._find_missing_planned_sections(sections, plan)
        if still_missing_planned:
            self.log(
                f"Retrying {len(still_missing_planned)} section(s) individually in plain text…"
            )
        for plan_sec in still_missing_planned:
            sec_key = _norm_section_key(plan_sec.section_name)
            sections = [
                s for s in sections
                if _norm_section_key(s.section_name) != sec_key or (s.content and s.content.strip())
            ]
            recovered_text = ""
            for attempt in range(1, self.MAX_SECTION_RETRIES + 1):
                self._check_writer_budget(writer_start)
                candidate = await self._draft_single_section_plain_text(
                    plan_sec.section_name,
                    input_data,
                    literature,
                    sections,
                    is_abstract=False,
                    placeholder=bool(getattr(plan_sec, "placeholder", False)),
                )
                if candidate:
                    recovered_text = candidate
                    break
                self.logger.warning(
                    "Plain-text retry %d/%d for section '%s' returned empty or invalid output.",
                    attempt,
                    self.MAX_SECTION_RETRIES,
                    plan_sec.section_name,
                )
            if recovered_text:
                is_ph = bool(
                    getattr(plan_sec, "placeholder", False)
                    or "[TO BE FILLED:" in recovered_text
                )
                sections.append(
                    DraftSection(
                        section_name=plan_sec.section_name,
                        content=recovered_text,
                        is_placeholder=is_ph,
                    )
                )
            elif any(req in sec_key for req in _MANDATORY_SECTION_KEYS):
                break

        # ── Step C: Fail loudly if body sections are invalid or incomplete ─────
        if any(_norm_section_key(s.section_name) == "generation error" for s in sections):
            raise RuntimeError(
                "Paper generation failed: invalid fallback section encountered. Please click Retry."
            )

        still_missing = self._find_missing_mandatory_sections(sections)
        if still_missing:
            raise RuntimeError(
                f"Paper generation incomplete after {self.MAX_SECTION_RETRIES} retries: "
                f"missing required IEEE section(s): {', '.join(still_missing)}. Please click Retry."
            )

        # Drop meta-sections (Title, Abstract, Index Terms, References) so they don't
        # duplicate exported document blocks or trigger false placeholder warnings.
        body_sections = [
            s for s in sections
            if _norm_section_key(s.section_name) not in _META_SECTION_NAMES
        ]

        valid_nums = {p.ref_number for p in literature.papers}
        body_output = WriterOutput(
            sections=body_sections,
            abstract="",
            index_terms=index_terms,
        )
        body_output = self._sanitize_citations(body_output, valid_nums)
        body_output = self._enforce_grounding(body_output, input_data, literature=literature)
        body_changes = list(getattr(self, "last_grounding_changes", []))
        body_output = self._ensure_figure_citation(body_output)

        # ── Step D: Generate Abstract LAST from Fact Sheet + finished sections ─
        final_abstract = await self._draft_abstract_from_sections(
            input_data=input_data,
            literature=literature,
            body_sections=body_output.sections,
            valid_nums=valid_nums,
            writer_start=writer_start,
        )
        abs_changes = list(getattr(self, "last_grounding_changes", []))
        self.last_grounding_changes = body_changes + abs_changes

        output = WriterOutput(
            sections=body_output.sections,
            abstract=final_abstract,
            index_terms=body_output.index_terms,
        )

        self.log(
            f"Drafted {len(output.sections)} sections "
            f"(Abstract: {len(final_abstract.split())} words)."
        )
        return output

    async def regenerate_section(
        self,
        section_name: str,
        input_data: ResearchPaperInput,
        literature: LiteratureOutput,
        existing_sections: List[DraftSection],
        current_abstract: str = "",
    ) -> Tuple[Optional[str], Optional[DraftSection]]:
        """
        Regenerate ONLY a single section (or Abstract) using the FactSheet and verified
        citation pool, running strict grounding on the regenerated text without modifying
        any other user-edited sections.
        Returns (new_abstract, None) if section_name == 'Abstract', else (None, DraftSection).
        """
        fact_sheet_text = format_fact_sheet_for_prompt(extract_fact_sheet(input_data))
        pool_text = self._format_pool_text(literature, max_refs=6, max_abstract_chars=80)
        outline = ", ".join(s.section_name for s in existing_sections) or "Standard IEEE sections"
        is_abstract = _norm_section_key(section_name) == "abstract"

        if is_abstract:
            section_ctx = "\n".join(
                f"- {s.section_name}: {s.content[:180].strip()}" for s in existing_sections
            ) or "Standard IEEE sections"
            prompt = (
                f"{fact_sheet_text}\n\n"
                f"=== TASK: REGENERATE ABSTRACT ONLY ===\n"
                f"Target length: 170–220 words (single cohesive paragraph). "
                f"Use ONLY the Fact Sheet and finished sections below; do NOT invent numbers or specifics.\n"
                f"Finished sections:\n{section_ctx}\n"
                f"=== CITATION POOL ===\n{pool_text}\n\n"
                f'Return ONLY valid JSON: {{"abstract": "<170-220 word abstract>"}}'
            )
        else:
            prompt = (
                f"{fact_sheet_text}\n\n"
                f"=== TASK: REGENERATE ONE SECTION ONLY ===\n"
                f"Target section: {section_name}\n"
                f"Other sections in paper: {outline}\n"
                f"Abstract summary: {current_abstract[:250]}\n\n"
                f"=== CITATION POOL ===\n{pool_text}\n"
                f'(If target is Methodology, cite "Fig. 1" once.)\n\n'
                f'Return ONLY valid JSON: {{"section_name": "{section_name}", "content": "<text>", "is_placeholder": false}}'
            )

        with self._timed(f"Regenerating {section_name}"):
            raw = await chat_complete(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.35,
                max_tokens=2048,
            )

        data = self._parse_json(raw)
        valid_nums = {p.ref_number for p in literature.papers}

        if is_abstract:
            new_abs = (data.get("abstract") or "").strip()
            if not new_abs and data.get("sections"):
                new_abs = str(data["sections"][0].get("content", "")).strip()
            if not new_abs:
                raise RuntimeError("Section regeneration returned an empty abstract.")
            temp = WriterOutput(abstract=new_abs, index_terms=[], sections=[])
            temp = self._sanitize_citations(temp, valid_nums)
            temp = self._enforce_grounding(temp, input_data, literature=literature)
            return temp.abstract, None

        content = (data.get("content") or "").strip()
        is_ph = bool(data.get("is_placeholder", False))
        if not content and data.get("sections"):
            sec0 = data["sections"][0]
            content = str(sec0.get("content", "")).strip()
            is_ph = bool(sec0.get("is_placeholder", is_ph))
        if not content:
            raise RuntimeError(f"Regenerating '{section_name}' returned empty content.")

        temp_sec = DraftSection(section_name=section_name, content=content, is_placeholder=is_ph, user_edited=False)
        temp = WriterOutput(abstract="", index_terms=[], sections=[temp_sec])
        temp = self._sanitize_citations(temp, valid_nums)
        temp = self._enforce_grounding(temp, input_data, literature=literature)
        if "methodology" in section_name.lower():
            temp = self._ensure_figure_citation(temp)
        out_sec = temp.sections[0]
        out_sec.user_edited = False
        return None, out_sec

    async def paraphrase_sentence(
        self,
        sentence: str,
        input_data: ResearchPaperInput,
        literature: LiteratureOutput,
        section_name: str = "",
    ) -> str:
        """
        Rewrite a single flagged sentence in fresh academic phrasing using only
        the Approved Fact Sheet, preserving its original [n] citation markers
        and enforcing grounding on the rewritten sentence.
        """
        fact_sheet_text = format_fact_sheet_for_prompt(extract_fact_sheet(input_data))
        sys_prompt = (
            "You are revising a single sentence in an IEEE research paper draft to eliminate verbatim overlap. "
            "Rewrite ONLY the given sentence in clear, original third-person academic prose.\n"
            "STRICT RULES:\n"
            "1. Keep the factual meaning anchored to the Approved Fact Sheet.\n"
            "2. Preserve any existing citation numbers [n] present in the input sentence.\n"
            "3. NEVER invent metrics, numbers, dataset names, libraries, tools, or outcomes not in the Fact Sheet or original sentence.\n"
            "4. Output ONLY the single rewritten sentence (plain text, no quotes, no JSON, no preamble)."
        )
        user_prompt = (
            f"{fact_sheet_text}\n\n"
            f"Section: {section_name or 'Body'}\n"
            f"Original sentence to paraphrase:\n{sentence.strip()}\n\n"
            "Return ONLY the paraphrased single sentence:"
        )
        raw = await chat_complete(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            temperature=0.35,
            max_tokens=512,
        )
        rewritten = (raw or "").strip().strip('"').strip("'").strip()
        rewritten = re.sub(r"\s+", " ", rewritten)
        if not rewritten:
            return sentence

        valid_nums = {p.ref_number for p in literature.papers}
        safe_sec_name = "II. Related Work" if "related" in (section_name or "").lower() else "III. Body"
        temp = WriterOutput(
            abstract="",
            index_terms=[],
            sections=[DraftSection(section_name=safe_sec_name, content=rewritten, is_placeholder=False)],
        )
        temp = self._sanitize_citations(temp, valid_nums)
        temp = self._enforce_grounding(temp, input_data, literature=literature)
        cleaned = (temp.sections[0].content or "").strip() if temp.sections else ""
        return cleaned or rewritten

    # ── helpers ───────────────────────────────────────────────────────────────

    def _build_batch_prompt(
        self,
        d: ResearchPaperInput,
        target_sections: List[Any],
        lit: LiteratureOutput,
        existing: Optional[List[DraftSection]] = None,
    ) -> str:
        fact_sheet = extract_fact_sheet(d)
        fact_sheet_text = format_fact_sheet_for_prompt(fact_sheet)

        pool_text = self._format_pool_text(lit, max_refs=8, max_abstract_chars=80)

        plan_lines = []
        for s in target_sections:
            flag = " [PLACEHOLDER]" if getattr(s, "placeholder", False) else ""
            plan_lines.append(f"  - {s.section_name}{flag}")
        plan_text = "\n".join(plan_lines)

        done_block = ""
        if existing:
            done_names = ", ".join(s.section_name for s in existing)
            done_block = f"\nAlready drafted sections: {done_names}\n"

        return f"""{fact_sheet_text}
{done_block}
=== SECTIONS TO DRAFT ===
{plan_text}
(Formatting: use `### Subsection Title` subheadings for multi-part sections; in Methodology include 1 grounded `$$...$$` equation referenced as `(1)` and cite `Fig. 1`; include at least 1 compact grounded Markdown pipe table preceded by `Table: <Short Title>` using ONLY Approved Fact Sheet items or `[TO BE FILLED: ...]` placeholders. For Implementation: keep it generic using ONLY Approved Technologies in the Fact Sheet.)

=== CITATION POOL ===
(Cite [n] ONLY when reference [n]'s title/abstract supports the claim in that sentence.)
{pool_text}

=== FIGURE AVAILABLE ===
Fig. 1: Proposed system architecture and workflow for {d.title}
(If Methodology is in this batch, cite "Fig. 1" once in Methodology.)

Draft these sections strictly from the Approved Fact Sheet and Citation Pool. Return only the JSON object (escape LaTeX backslashes as \\\\)."""

    def _build_prompt(
        self,
        d: ResearchPaperInput,
        plan: PlannerOutput,
        lit: LiteratureOutput,
    ) -> str:
        return self._build_batch_prompt(d, plan.sections, lit)

    def _check_writer_budget(self, writer_start: float) -> None:
        if (time.monotonic() - writer_start) >= self.MAX_WRITER_TOTAL_SECONDS:
            raise RuntimeError(
                f"Paper generation exceeded the {int(self.MAX_WRITER_TOTAL_SECONDS)}s writer time cap. "
                "Please click Retry."
            )

    async def _draft_single_section_plain_text(
        self,
        section_name: str,
        input_data: ResearchPaperInput,
        literature: LiteratureOutput,
        existing_sections: List[DraftSection],
        *,
        is_abstract: bool = False,
        placeholder: bool = False,
    ) -> str:
        """
        Draft one section (or Abstract) requesting plain text only (no JSON, no code fences).
        Handles JSON responses gracefully if a mocked LLM returns JSON instead of plain text,
        rejecting malformed/unmatched payloads so callers retry cleanly.
        """
        fact_sheet_text = format_fact_sheet_for_prompt(extract_fact_sheet(input_data))
        pool_text = self._format_pool_text(literature, max_refs=6, max_abstract_chars=80)
        outline = ", ".join(s.section_name for s in existing_sections) or "Standard IEEE sections"
        has_results = bool(input_data.results and input_data.results.strip())

        sys_prompt = (
            "You are drafting one section of an IEEE conference paper using ONLY the Approved Fact Sheet and Citation Pool.\n"
            "STRICT RULES:\n"
            "1. Output ONLY clean IEEE section body content — NO JSON, NO repeating the main section heading, NO code fences.\n"
            "2. You may use `### Subsection Title`, `$$...$$` display math (Methodology), and compact `Table: <Title>` Markdown pipe tables built strictly from Fact Sheet items.\n"
            "3. Cite references ONLY using bracketed numbers [n] from the Citation Pool.\n"
            "4. NEVER invent metrics, dataset details, sample sizes, hardware, libraries, or results.\n"
            "5. Use [TO BE FILLED: ...] markers for missing details instead of inventing values."
        )
        if is_abstract:
            task_note = (
                "Write ONLY the IEEE Abstract in 170 to 220 words (single cohesive paragraph). "
                + ("Include real evaluation results from the Fact Sheet." if has_results else "Use [TO BE FILLED: evaluation metrics] placeholders where data is missing and NEVER invent numbers to pad length.")
            )
        else:
            extra_fig = " Mention Fig. 1 once naturally in prose." if "methodology" in section_name.lower() else ""
            ph_note = " Include [TO BE FILLED: evaluation results] placeholders cleanly." if (placeholder or ("result" in section_name.lower() and not has_results)) else ""
            task_note = f"Write ONLY the body paragraphs for IEEE section '{section_name}' (without repeating the heading).{extra_fig}{ph_note}"

        user_prompt = (
            f"{fact_sheet_text}\n\n"
            f"=== OUTLINE CONTEXT ===\n{outline}\n\n"
            f"=== CITATION POOL ===\n{pool_text}\n\n"
            f"=== TASK ===\n{task_note}\n"
            "Output plain text paragraphs now:"
        )
        try:
            raw = await chat_complete(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=1800,
                json_mode=False,
            )
        except Exception as exc:
            self.logger.warning("Plain-text draft call failed for '%s': %s", section_name, exc)
            return ""

        cleaned = re.sub(r"```(?:json|markdown|text)?", "", (raw or "")).strip().rstrip("`").strip()
        if not cleaned:
            return ""

        # If a test/provider still returned JSON, extract only matching content (never return raw JSON syntax)
        if cleaned.startswith("{") or cleaned.startswith("["):
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    if is_abstract:
                        val = str(obj.get("abstract") or "").strip()
                        return "" if "generation failed" in val.lower() else val
                    target_key = _norm_section_key(section_name)
                    for item in obj.get("sections", []):
                        if isinstance(item, dict) and _norm_section_key(str(item.get("section_name", ""))) == target_key:
                            return str(item.get("content") or "").strip()
                    if obj.get("section_name") and _norm_section_key(str(obj.get("section_name"))) == target_key:
                        return str(obj.get("content") or "").strip()
            except Exception:
                pass
            return ""

        # Strip accidental leading Markdown/Roman heading if model echoed section title on line 1
        lines = cleaned.splitlines()
        if lines and _norm_section_key(lines[0].lstrip("#").strip()) == _norm_section_key(section_name):
            cleaned = "\n".join(lines[1:]).strip()

        if not cleaned or "generation error" in cleaned.lower() or "writer agent output was truncated" in cleaned.lower():
            return ""
        # Reject truncated/malformed JSON fragments echoed outside {...} wrappers (allow LaTeX braces like \frac{1}{N} or x_{i})
        outside_math = re.sub(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\[A-Za-z]+\{[^}]*\}", "", cleaned)
        if (
            outside_math.count("{") != outside_math.count("}")
            or re.search(r'"(?:abstract|sections|section_name|content|is_placeholder)"\s*:', cleaned)
            or re.search(r'\{\s*"[A-Za-z_][A-Za-z0-9_]*"\s*:', cleaned)
        ):
            return ""
        if len(re.findall(r"[A-Za-z]{2,}", cleaned)) < 4:
            return ""
        return cleaned

    async def _draft_abstract_from_sections(
        self,
        input_data: ResearchPaperInput,
        literature: LiteratureOutput,
        body_sections: List[DraftSection],
        valid_nums: set,
        writer_start: float,
    ) -> str:
        """
        Draft the IEEE Abstract LAST from the Approved Fact Sheet and finished
        body sections targeting 170–220 words. Counts words in code, enforces
        grounding before checking word count, and retries up to
        MAX_SECTION_RETRIES times with explicit length feedback before failing
        loudly if still outside 150–250 words.
        """
        fact_sheet_text = format_fact_sheet_for_prompt(extract_fact_sheet(input_data))
        pool_text = self._format_pool_text(literature, max_refs=6, max_abstract_chars=80)
        section_summaries = "\n".join(
            f"- {sec.section_name}: {sec.content[:220].strip()}"
            for sec in body_sections
        ) or "(No body sections available)"
        has_results = bool(input_data.results and input_data.results.strip())

        sys_prompt = (
            "You are drafting ONLY the Abstract of an IEEE research paper AFTER all body sections are written.\n"
            "STRICT RULES:\n"
            "1. Output ONLY plain academic prose in ONE cohesive paragraph — NO headings, NO JSON, NO code fences.\n"
            "2. Length target: 170 to 220 words (strictly between 150 and 250 words).\n"
            "3. Summarize problem statement, objective, methodology, architecture/technologies, and evaluation status "
            "strictly from the Approved Fact Sheet and the Finished Sections below.\n"
            "4. NEVER invent numbers, metrics, dataset details, sample sizes, hardware, libraries, or outcomes to pad word count.\n"
            "5. If Results were not provided, explicitly include [TO BE FILLED: evaluation metrics] placeholder(s)."
        )
        results_rule = (
            "Include ONLY the real results from the Fact Sheet."
            if has_results
            else "Results are blank: describe what was built and use [TO BE FILLED: evaluation metrics] placeholders; do NOT invent findings."
        )

        feedback_note = ""
        last_wc = 0
        max_attempts = 1 + self.MAX_SECTION_RETRIES
        for attempt in range(1, max_attempts + 1):
            self._check_writer_budget(writer_start)
            user_prompt = (
                f"{fact_sheet_text}\n\n"
                f"=== FINISHED BODY SECTIONS ===\n{section_summaries}\n\n"
                f"=== CITATION POOL ===\n{pool_text}\n\n"
                f"=== TASK ===\n"
                f"Write a single cohesive IEEE Abstract of 170 to 220 words covering problem context, "
                f"methodology workflow, stack/design, and planned or observed outcomes. {results_rule}"
                f"{feedback_note}\n\n"
                f"Output ONLY the Abstract paragraph:"
            )
            try:
                raw = await chat_complete(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temperature=0.3,
                    max_tokens=2048,
                    json_mode=False,
                )
            except Exception as exc:
                self.logger.warning("Abstract generation attempt %d/%d failed: %s", attempt, max_attempts, exc)
                raw = ""

            cleaned = re.sub(r"```(?:json|markdown|text)?", "", (raw or "")).strip().rstrip("`").strip()
            candidate = ""
            if cleaned.startswith("{"):
                try:
                    obj = json.loads(cleaned)
                    if isinstance(obj, dict):
                        candidate = str(obj.get("abstract") or "").strip()
                except Exception:
                    candidate = ""
            else:
                lines = cleaned.splitlines()
                if lines and lines[0].lstrip("#").strip().lower().rstrip(":") == "abstract":
                    cleaned = "\n".join(lines[1:]).strip()
                candidate = cleaned

            # Enforce citations + grounding BEFORE counting words so placeholders & stripping are final
            abs_only = WriterOutput(abstract=candidate, index_terms=[], sections=[])
            abs_only = self._sanitize_citations(abs_only, valid_nums)
            abs_only = self._enforce_grounding(abs_only, input_data, literature=literature)
            grounded_abs = re.sub(r"\s+", " ", (abs_only.abstract or "").strip())

            wc = len(grounded_abs.split())
            last_wc = wc
            if grounded_abs and "generation failed" not in grounded_abs.lower() and 150 <= wc <= 250:
                return grounded_abs

            if not grounded_abs or "generation failed" in grounded_abs.lower():
                feedback_note = (
                    "\n\n=== FEEDBACK ===\nPrevious draft was empty or invalid. "
                    "Write 170–220 words strictly from the Approved Fact Sheet and finished sections."
                )
            elif wc < 150:
                feedback_note = (
                    f"\n\n=== FEEDBACK ===\nPrevious draft was too short: {wc} words (IEEE requires >= 150). "
                    "Expand to 170–220 words by clearly explaining the problem motivation, methodology pipeline, "
                    "and component roles strictly from the Approved Fact Sheet and finished sections. "
                    "Keep [TO BE FILLED: ...] for missing data and NEVER invent numbers or specifics."
                )
            else:
                feedback_note = (
                    f"\n\n=== FEEDBACK ===\nPrevious draft was too long: {wc} words (IEEE recommends <= 250). "
                    "Condense to 170–220 words while keeping all grounded facts and placeholders."
                )
            self.logger.warning(
                "Abstract attempt %d/%d outside 150–250 words (%d words); retrying with feedback.",
                attempt,
                max_attempts,
                wc,
            )

        raise RuntimeError(
            f"Paper generation incomplete: Abstract failed length check ({last_wc} words; needs 150–250) "
            f"after {self.MAX_SECTION_RETRIES} retries. Please click Retry."
        )

    @staticmethod
    def _restore_latex_controls_in_obj(obj: Any) -> Any:
        """
        Restore JSON control escapes (e.g. \\f -> formfeed inside \\frac, \\t -> tab inside \\theta)
        across strings, fix bare LaTeX macro names inside math spans, and wrap bare parenthesized
        LaTeX math such as (\\theta) or (w_m, w_t, w_h) cleanly in $...$.
        """
        def _fix_math_match(m: re.Match) -> str:
            s = m.group(0)
            s = re.sub(r"(?<![\\a-zA-Z{])(cdot|tilde|theta|frac|sum|alpha|beta|gamma|sigma|lambda|mu|rho|tau|hat|bar|sqrt)(?=[{\s_^(]|$)", r"\\\1", s)
            return s

        def _fix_str(val: str) -> str:
            # 1. Recover accidental JSON control characters produced when LLM forgot double-backslash
            # (Note: \f/\b/\t/\r/\n consume the command's initial letter, leaving 'rac', 'heta', 'ilde', etc.)
            s = re.sub(r"\x0c(?=[a-zA-Z])", r"\\f", val)
            s = re.sub(r"\x08(?=(?:eta\b|ar\b|ar\{|old|inom|ig))", r"\\b", s)
            s = re.sub(r"\t(?=(?:heta\b|ilde\b|ilde\{|au\b|imes\b|ext\b|ext\{|op\b|riangle))", r"\\t", s)
            s = re.sub(r"\r(?=(?:ho\b|ight))", r"\\r", s)
            s = re.sub(r"\n(?=(?:abla\b|eq\b|ot\b|u\b))", r"\\n", s)

            # 2. Repair missing backslashes inside existing math spans
            s = re.sub(
                r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\begin\{equation\*?\}[\s\S]*?\\end\{equation\*?\}|(?<!\$)\$(?!\$)[^$\n]{1,120}(?<!\$)\$(?!\$)",
                _fix_math_match,
                s,
            )

            # 3. Convert un-delimited parenthesized LaTeX expressions outside $...$ into $...$
            math_split = re.split(
                r"(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\begin\{equation\*?\}[\s\S]*?\\end\{equation\*?\}|(?<!\$)\$(?!\$)[^$\n]{1,120}(?<!\$)\$(?!\$))",
                s,
            )
            for idx in range(0, len(math_split), 2):
                seg = math_split[idx]
                if not seg:
                    continue
                # Parentheses containing a LaTeX macro like (\theta), (\tilde{m}_t, \tilde{T}_t), (I_t > \theta)
                seg = re.sub(
                    r"\(([^()\n]{0,90}\\[a-zA-Z]{2,}[^()\n]{0,90})\)",
                    lambda m: f"${m.group(1).strip()}$",
                    seg,
                )
                # Parenthesized subscripted variable lists like (w_m, w_t, w_h) or (I_t)
                seg = re.sub(
                    r"\(([A-Za-z]_[A-Za-z0-9]+(?:\s*,\s*[A-Za-z]_[A-Za-z0-9]+)*)\)",
                    lambda m: f"${m.group(1).strip()}$",
                    seg,
                )
                math_split[idx] = seg
            return "".join(math_split)

        if isinstance(obj, str):
            return _fix_str(obj)
        if isinstance(obj, list):
            return [WriterAgent._restore_latex_controls_in_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {k: WriterAgent._restore_latex_controls_in_obj(v) for k, v in obj.items()}
        return obj

    def _parse_json(self, raw: str) -> dict:
        # Strip markdown fences
        cleaned = re.sub(r"```(?:json)?", "", raw or "").strip().rstrip("`").strip()

        def _try_loads(text: str) -> Optional[dict]:
            for candidate in (text, re.sub(r'(?<!\\)\\(?![\\"/bfnrtu])', r"\\\\", text)):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return self._restore_latex_controls_in_obj(parsed)
                except json.JSONDecodeError:
                    continue
            return None

        # Try clean parse first (with invalid-backslash repair fallback)
        direct = _try_loads(cleaned)
        if direct is not None:
            return direct
        self.logger.warning("Writer JSON parse failed — attempting slice/repair…")

        # Try outermost JSON object slice if prose surrounded it
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            sliced = _try_loads(cleaned[start : end + 1])
            if sliced is not None:
                return sliced

        # ── Repair strategy: truncated JSON ──────────────────────────────────
        # The model cut off mid-string. Try to recover what was parsed so far.
        repaired = self._repair_truncated_json(cleaned)
        if repaired:
            repaired = self._restore_latex_controls_in_obj(repaired)
            self.logger.info("Writer JSON repaired successfully — recovered %d sections.", len(repaired.get("sections", [])))
            return repaired

        # ── Empty fallback (caller triggers plain-text per-section retries or fails loudly) ──
        self.logger.warning("Writer JSON repair failed — marking parse failure for per-section plain-text retries.")
        return {
            "abstract": "",
            "index_terms": [],
            "sections": [],
            "_parse_failed": True,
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
        fact_sheet_text = format_fact_sheet_for_prompt(extract_fact_sheet(d))
        pool_text = self._format_pool_text(lit)
        miss_text = "\n".join(f"  - {s.section_name}" for s in missing_sections)
        done_names = ", ".join(s.section_name for s in existing) or "None"
        return f"""The previous draft completed only: {done_names}.
Now draft ONLY these remaining IEEE sections concisely so the JSON completes cleanly:
{miss_text}

{fact_sheet_text}

=== CITATION POOL ===
(Cite [n] ONLY when reference [n]'s title/abstract matches the claim in that sentence.)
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
    def _format_pool_text(
        lit: LiteratureOutput,
        *,
        max_refs: int = 8,
        max_abstract_chars: int = 80,
    ) -> str:
        if not lit.papers:
            return "  (No papers retrieved)"
        pool_lines = []
        for p in lit.papers[:max_refs]:
            first_author = p.authors[0] if p.authors else "Unknown"
            year = p.year or "n.d."
            line = f"  [{p.ref_number}] {first_author}, \"{p.title[:80]}\", {year}."
            if p.abstract:
                line += f" Topic: {p.abstract[:max_abstract_chars]}"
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
        literature: Optional[LiteratureOutput] = None,
    ) -> WriterOutput:
        """
        Domain-independent allow-list-first grounding enforcement:
          - Keeps exact phrasing fixes (chunk size/overlap, top-k, dims, lr) and
            blocklist rules (PDF parsers, unlisted tools, comparative/outcome claims)
          - Runs extract_concrete_specifics() per sentence as the primary mechanism
            against BOTH user input allow-list AND [n] cited reference metadata
          - Records (before, after) sentence rewrites on self.last_grounding_changes
        """
        self.last_grounding_changes: List[Tuple[str, str]] = []
        allowed_norm, allowed_compact = build_user_allowlist(input_data)
        ref_surnames = reference_author_surnames(literature)
        results_norm = _norm_for_grounding(input_data.results or "")
        has_results = bool(results_norm)

        # Ordered phrasing-preserving & backup blocklist rules applied per sentence
        phrasing_and_backup_rules: List[Tuple[str, str | Callable[[str, re.Match], str], int]] = [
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
                r"\btop[-\u2010-\u2012\u2212\s]*k\s*\(\s*k\s*=\s*\d+\s*\)",
                "top-k ([TO BE FILLED: top-k value])",
                re.IGNORECASE,
            ),
            (
                r"\bdimensions?\s*(?:of|=|:)?\s*\d+\b",
                "dimension [TO BE FILLED: embedding dimension]",
                re.IGNORECASE,
            ),
            (
                r"\b(?:IndexFlatL2|IndexFlatIP|IndexIVFFlat|flat\s+index|IVF(?:PQ|Flat)?\s+index|HNSW\s+index|Annoy\s+index)\b",
                "vector index",
                re.IGNORECASE,
            ),
            (
                r"(?:learning\s+rate(?:\s+of)?|lr)\s*(?:is|=|:)?\s*(?:\d+(?:\.\d+)?\s*[eE][\-–\u2010-\u2012\u2212+]?\d+|0\.\d+)",
                "learning rate [TO BE FILLED: learning rate]",
                re.IGNORECASE,
            ),
            (
                r"\bbatch\s+size(?:\s+of)?\s*(?:is|=|:)?\s*\d+\b",
                "batch size [TO BE FILLED: batch size]",
                re.IGNORECASE,
            ),
            # Version strings: keep user-supplied tool name while stripping invented version (e.g. Python 3.10 -> Python)
            (
                r"\b([A-Za-z][A-Za-z0-9+#._-]{1,24})\s+(?:v?\d+\.\d+(?:\.\d+)?|v?\d+\.x)\b(?!\s*(?:%|MB|GB|KB|MiB|GiB|TB|kB|ms|msec|Hz|kHz|MHz|GHz))",
                lambda _t, m: (
                    m.group(0)
                    if m.group(1).lower() in _VERSION_STOPWORDS
                    else (m.group(1) if is_token_grounded(m.group(1), allowed_norm, allowed_compact) else "[TO BE FILLED: tool name]")
                ),
                re.IGNORECASE,
            ),
            # Explicit backup blocklists (for lowercase libraries/tools missed by casing rules)
            (
                r"\b(?:PyMuPDF|fitz|PyPDF2|pypdf|pdfplumber|pdfminer|Tesseract)\b",
                "a PDF parser",
                re.IGNORECASE,
            ),
            (
                r"\b(?:Docker|Kubernetes|Podman|Redis|PostgreSQL|MySQL|SQLite|MongoDB|Nginx|Gunicorn|Uvicorn|ChromaDB|Pinecone|Weaviate|Milvus|Qdrant|Streamlit|Gradio|Flask|Django|Celery|Kafka|Raspbian|TensorRT|ONNX|PyTorch|Keras|scikit-learn|SciPy|Pandas|NumPy|HuggingFace|MLflow)\b",
                "[TO BE FILLED: tool name]",
                re.IGNORECASE,
            ),
        ]

        comparative_patterns = [
            r"\b(?:significantly\s+)?outperform(?:s|ed|ing)?\b",
            r"\bstate[-\u2010-\u2012\u2212\s]+of[-\u2010-\u2012\u2212\s]+the[-\u2010-\u2012\u2212\s]+art\b",
            r"\bcompetitive\s+(?:accuracy|performance|results)\b",
            r"\bsuperior\s+(?:accuracy|performance|results)\b",
        ]

        def _replace_specifics_primary(
            sent: str,
            cited_norm: str,
            cited_compact: str,
            *,
            allow_title_case: bool = False,
        ) -> str:
            specifics = extract_concrete_specifics(sent, allow_title_case=allow_title_case)
            if not specifics:
                return sent
            out_sent = sent
            for item in reversed(specifics):
                if is_specific_allowed(
                    item,
                    allowed_norm,
                    allowed_compact,
                    cited_norm,
                    cited_compact,
                    reference_surnames=ref_surnames,
                ):
                    continue
                out_sent = out_sent[:item.start] + item.placeholder + out_sent[item.end:]
            # Unwrap quotes left directly around replaced identifiers like '[TO BE FILLED: model name]'
            out_sent = re.sub(r"['\"](\[TO BE FILLED: [^\]]+\])['\"]", r"\1", out_sent)
            return out_sent

        def _ground_sentence(
            orig_sent: str,
            section_role: str,
            eval_note_state: List[bool],
            ph_map: Optional[Dict[str, str]] = None,
            *,
            allow_title_case: bool = False,
        ) -> Optional[str]:
            orig_visible = restore_placeholders(orig_sent, ph_map or {})
            cited_norm, cited_compact = build_sentence_citation_allowlist(orig_visible, literature)

            def _is_grounded(tok: str) -> bool:
                return is_token_grounded(tok, allowed_norm, allowed_compact) or (
                    bool(cited_norm) and is_token_grounded(tok, cited_norm, cited_compact)
                )

            s = normalize_unicode_text(orig_sent)
            # 1. Phrasing-preserving & backup blocklist rules
            for pattern, repl, fl in phrasing_and_backup_rules:
                def _sub(m: re.Match) -> str:
                    if _is_grounded(m.group(0)):
                        return m.group(0)
                    return repl(s, m) if callable(repl) else repl
                s = re.sub(pattern, _sub, s, flags=fl)

            # 2. Primary domain-independent allow-list replacement (with [n] citation exception)
            s = _replace_specifics_primary(s, cited_norm, cited_compact, allow_title_case=allow_title_case)

            # 3. Backup comparative claim guard when Results is blank (unless cited in Related Work)
            if not has_results:
                for comp_pat in comparative_patterns:
                    def _comp_sub(m: re.Match) -> str:
                        tok = m.group(0)
                        if section_role == "related_work" and cited_norm and is_token_grounded(tok, cited_norm, cited_compact):
                            return tok
                        return "[TO BE FILLED: comparative evaluation]"
                    s = re.sub(comp_pat, _comp_sub, s, flags=re.IGNORECASE)

            # 4. Outcome claim stripping when Results is blank (keep cited Related Work prior studies)
            if not has_results and section_role != "related_work":
                is_outcome = any(re.search(p, s, re.IGNORECASE) for p in _OUTCOME_CLAIM_PATTERNS)
                if is_outcome:
                    replacement_note: Optional[str] = None
                    if not eval_note_state[0]:
                        eval_note_state[0] = True
                        if section_role == "abstract":
                            replacement_note = "Experimental evaluation of system latency and accuracy remains [TO BE FILLED: experimental evaluation]."
                        elif section_role == "conclusion":
                            replacement_note = "Quantitative evaluation of the proposed architecture remains [TO BE FILLED: experimental evaluation]."
                        elif section_role == "results":
                            replacement_note = "Experimental evaluation is pending ([TO BE FILLED: quantitative evaluation])."
                    if replacement_note and replacement_note != orig_visible:
                        self.last_grounding_changes.append((orig_visible, replacement_note))
                    elif replacement_note is None:
                        self.last_grounding_changes.append((orig_visible, "[REMOVED: ungrounded outcome claim]"))
                    return replacement_note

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
                if not re.search(r"\b(?:lack|struggle|fail|cannot|without|difficult)\b", s, re.IGNORECASE):
                    if not is_token_grounded("effective", allowed_norm, allowed_compact):
                        s = re.sub(r"\beffective\b", "intended", s, flags=re.IGNORECASE)
                    if not is_token_grounded("accurate", allowed_norm, allowed_compact):
                        s = re.sub(r"\baccurate\s+and\s+", "", s, flags=re.IGNORECASE)
                        s = re.sub(r"\baccurate\s*,?\s*", "", s, flags=re.IGNORECASE)

            # 5. Uncited Related Work claims guard
            if section_role == "related_work" and _sentence_has_uncited_rw_claim(s):
                prefix_m = re.match(
                    r"^([^,]+),\s*(?:a\s+technique\s+|which\s+has\s+been\s+|as\s+)?(?:validated|demonstrated|shown)\b.*$",
                    s,
                    re.IGNORECASE,
                )
                if prefix_m and len(prefix_m.group(1).split()) >= 5:
                    s = prefix_m.group(1).rstrip() + "."
                else:
                    self.last_grounding_changes.append((orig_visible, "[REMOVED: uncited Related Work claim]"))
                    return None

            # Restore masked placeholders, sanitize nesting, and merge adjacent placeholders cleanly
            s = restore_placeholders(s, ph_map or {})
            s = sanitize_malformed_placeholders(s)
            s = merge_adjacent_placeholders(s)
            cleaned = _clean_sentence_readability(s)
            if not cleaned:
                self.last_grounding_changes.append((orig_visible, "[REMOVED]"))
                return None
            if cleaned != orig_visible:
                self.last_grounding_changes.append((orig_visible, cleaned))
            return cleaned

        def _split_structured_blocks(masked_src: str) -> List[Tuple[str, Any]]:
            """Split section body into ('heading'|'equation'|'table'|'prose', payload) while keeping structure."""
            src = masked_src.replace("\r\n", "\n").strip()
            if not src:
                return []
            lines = src.split("\n")
            blocks: List[Tuple[str, Any]] = []
            i = 0
            n = len(lines)

            def _is_table_sep(ln: str) -> bool:
                return bool(re.match(r"^\s*\|[\s:\-|]+\|\s*$", ln))

            def _is_table_row(ln: str) -> bool:
                st = ln.strip()
                return st.startswith("|") and st.endswith("|") and st.count("|") >= 2

            while i < n:
                raw_ln = lines[i]
                st = raw_ln.strip()
                if not st:
                    i += 1
                    continue

                # 1. Display equation block ($$...$$, \[...\], \begin{equation}...\end{equation})
                if st.startswith("$$"):
                    if len(st) > 2 and st.endswith("$$") and st.count("$$") >= 2:
                        blocks.append(("equation", st))
                        i += 1
                    else:
                        buf = [raw_ln]
                        i += 1
                        while i < n:
                            buf.append(lines[i])
                            if "$$" in lines[i]:
                                i += 1
                                break
                            i += 1
                        blocks.append(("equation", "\n".join(buf).strip()))
                    continue
                if st.startswith(r"\["):
                    if st.endswith(r"\]") and len(st) > 4:
                        blocks.append(("equation", st))
                        i += 1
                    else:
                        buf = [raw_ln]
                        i += 1
                        while i < n:
                            buf.append(lines[i])
                            if r"\]" in lines[i]:
                                i += 1
                                break
                            i += 1
                        blocks.append(("equation", "\n".join(buf).strip()))
                    continue
                if st.startswith(r"\begin{equation"):
                    buf = [raw_ln]
                    i += 1
                    while i < n:
                        buf.append(lines[i])
                        if r"\end{equation" in lines[i]:
                            i += 1
                            break
                        i += 1
                    blocks.append(("equation", "\n".join(buf).strip()))
                    continue

                # 2. Markdown headings (###, ####, ##)
                if re.match(r"^\s*#{2,4}\s+\S", raw_ln):
                    blocks.append(("heading", st))
                    i += 1
                    continue

                # 3. Markdown pipe table (header row + separator row + >=0 data rows)
                if _is_table_row(raw_ln) and i + 1 < n and _is_table_sep(lines[i + 1]):
                    caption_line = None
                    if (
                        blocks
                        and blocks[-1][0] == "prose"
                        and re.match(
                            r"^(?:\*\*)?Table(?:\s+[IVXLCDM\d]+)?\s*[:.\-–]\s*\S",
                            blocks[-1][1].strip(),
                            re.IGNORECASE,
                        )
                    ):
                        _, caption_line = blocks.pop()
                    tbl_rows = [st, lines[i + 1].strip()]
                    i += 2
                    while i < n and _is_table_row(lines[i]):
                        tbl_rows.append(lines[i].strip())
                        i += 1
                    blocks.append(("table", (caption_line, tbl_rows)))
                    continue

                # 4. Table caption line standing immediately before a table
                if re.match(
                    r"^(?:\*\*)?Table(?:\s+[IVXLCDM\d]+)?\s*[:.\-–]\s*\S",
                    st,
                    re.IGNORECASE,
                ) and i + 1 < n and _is_table_row(lines[i + 1]):
                    blocks.append(("prose", st))
                    i += 1
                    continue

                # 5. Prose paragraph lines until blank line or structural block
                prose_buf: List[str] = []
                while i < n:
                    cur = lines[i]
                    cst = cur.strip()
                    if not cst:
                        i += 1
                        break
                    if (
                        cst.startswith("$$")
                        or cst.startswith(r"\[")
                        or cst.startswith(r"\begin{equation")
                        or re.match(r"^\s*#{2,4}\s+\S", cur)
                        or (_is_table_row(cur) and i + 1 < n and _is_table_sep(lines[i + 1]))
                        or (
                            re.match(r"^(?:\*\*)?Table(?:\s+[IVXLCDM\d]+)?\s*[:.\-–]\s*\S", cst, re.IGNORECASE)
                            and i + 1 < n
                            and _is_table_row(lines[i + 1])
                        )
                    ):
                        break
                    prose_buf.append(cst)
                    i += 1
                if prose_buf:
                    blocks.append(("prose", " ".join(prose_buf)))
            return blocks

        def _ground_table_cell(cell: str, section_role: str, eval_note_state: List[bool], ph_map: Dict[str, str]) -> str:
            orig_c = restore_placeholders(cell, ph_map).strip()
            if not orig_c:
                return ""
            rew = _ground_sentence(
                cell.strip(), section_role, eval_note_state, ph_map=ph_map, allow_title_case=True
            )
            if not rew:
                return "[TO BE FILLED: value]"
            if orig_c and orig_c[0].islower() and rew[0].isupper():
                rew = rew[0].lower() + rew[1:]
            if not orig_c.endswith(".") and rew.endswith("."):
                rew = rew[:-1]
            return rew

        def _ground_text(text: str, section_role: str = "body") -> str:
            precleaned = sanitize_malformed_placeholders(text)
            masked_text, ph_map = mask_placeholders(precleaned)
            eval_note_state = [False]
            blocks = _split_structured_blocks(masked_text)
            rendered_blocks: List[str] = []
            for kind, payload in blocks:
                if kind == "heading":
                    h = sanitize_malformed_placeholders(restore_placeholders(payload, ph_map)).strip()
                    if h:
                        rendered_blocks.append(h)
                elif kind == "equation":
                    eq = restore_placeholders(payload, ph_map).strip()
                    if eq:
                        rendered_blocks.append(eq)
                elif kind == "table":
                    cap_line, tbl_rows = payload
                    cap_out = ""
                    if cap_line:
                        g_cap = _ground_sentence(
                            cap_line.strip(), section_role, eval_note_state, ph_map=ph_map, allow_title_case=True
                        )
                        if g_cap:
                            if not cap_line.strip().endswith(".") and g_cap.endswith("."):
                                g_cap = g_cap[:-1]
                            cap_out = g_cap
                    ground_rows: List[str] = []
                    for r_idx, row in enumerate(tbl_rows):
                        if r_idx == 1 and re.match(r"^\s*\|[\s:\-|]+\|\s*$", row):
                            ground_rows.append(row)
                            continue
                        raw_cells = row.strip()[1:-1].split("|")
                        g_cells = [
                            _ground_table_cell(c, section_role, eval_note_state, ph_map)
                            for c in raw_cells
                        ]
                        ground_rows.append("| " + " | ".join(g_cells) + " |")
                    tbl_str = "\n".join(ground_rows)
                    if cap_out:
                        tbl_str = f"{cap_out}\n{tbl_str}"
                    rendered_blocks.append(sanitize_malformed_placeholders(tbl_str))
                else:
                    kept: List[str] = []
                    for orig_sent in _split_sentences(payload):
                        if not orig_sent.strip():
                            continue
                        rewritten = _ground_sentence(orig_sent.strip(), section_role, eval_note_state, ph_map=ph_map)
                        if rewritten:
                            kept.append(rewritten)
                    cleaned_para = sanitize_malformed_placeholders(_clean_sentence_readability(" ".join(kept)))
                    if cleaned_para:
                        rendered_blocks.append(cleaned_para)
            return "\n\n".join(rendered_blocks)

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
        # Remove leading comma or dangling conjunction left by stripped clauses
        s = re.sub(r"^(?:(?:And|But|Or|Nor|Yet|So)(?:[,;]\s*|\s+)|,\s*)", "", s)
        # Drop sentence that collapsed to just a bare conjunction
        if re.fullmatch(r"(?:And|But|Or|Nor|Yet|So)\.?", s, re.IGNORECASE):
            continue
        if s and s[0].islower():
            s = s[0].upper() + s[1:]
        kept.append(s)

    return " ".join(kept)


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
        # Clean extra horizontal space left if invalid bracket dropped before punctuation
        return re.sub(r"[ \t]+([.,;:])", r"\1", rewritten)

    new_abstract = _rewrite_text(writer_output.abstract)
    new_sections = [
        DraftSection(
            section_name=sec.section_name,
            content=_rewrite_text(sec.content),
            is_placeholder=sec.is_placeholder,
            user_edited=getattr(sec, "user_edited", False),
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
