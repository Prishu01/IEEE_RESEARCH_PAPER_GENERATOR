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
2. You may ONLY cite papers from the provided citation pool using [1], [2], etc. Match each citation to the sentence topic using the reference title/abstract.
3. Do NOT invent any citation numbers beyond what is in the pool.
4. GROUNDING RULE (CRITICAL): Any number, percentage, metric (accuracy, F1, precision, recall, MB, ms, FPS), hyperparameter (epochs, learning rate, batch size, train/val/test split), hardware model/version (e.g. Raspberry Pi 4, RTX 3090), or dataset size MUST come explicitly from the user's input fields.
   - If a value is NOT in the user's input, NEVER invent it — write an explicit placeholder such as [TO BE FILLED: accuracy], [TO BE FILLED: latency], [TO BE FILLED: model size], [TO BE FILLED: epochs], or [TO BE FILLED: hardware].
5. COMPARATIVE CLAIMS RULE: NEVER write comparative claims ("outperforms", "state-of-the-art", "competitive accuracy", "superior") unless the user's Results field explicitly provides those comparison findings.
6. When Results is blank / "Not provided", BOTH the Abstract and the Results and Discussion section MUST use [TO BE FILLED: ...] placeholders and set "is_placeholder": true on Results and Discussion.
7. A system architecture diagram exists as "Fig. 1: <caption>". You MUST cite it once in the Methodology section as "Fig. 1" (e.g., "The proposed architecture is illustrated in Fig. 1.").
8. Return ONLY a valid JSON object — no text before or after. Schema:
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
                "placeholders in BOTH Abstract and Results and Discussion, and do NOT invent "
                "any metrics, hyperparameters, hardware versions, or comparative claims."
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
        Deterministically strip/replace ungrounded numbers, metrics,
        hyperparameters, hardware versions, dataset sizes, and unsupported
        comparative claims with [TO BE FILLED: ...] placeholders.
        """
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
        has_results = bool(input_data.results and input_data.results.strip())

        def _is_grounded(token: str) -> bool:
            norm = _norm_for_grounding(token)
            return bool(norm) and (norm in allowed_norm or norm.replace(" ", "") in allowed_compact)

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

        # Ordered rules: specific multi-word metrics/hyperparameters before standalone units
        rules: List[Tuple[str, str | Callable[[str, re.Match], str]]] = [
            # Learning rates (labeled or scientific notation like 1e-4 / 1e‑4)
            (
                r"(?:learning\s+rate(?:\s+of)?|lr)\s*(?:is|=|:)?\s*(?:\d+(?:\.\d+)?\s*[eE][\-–\u2010-\u2012\u2212+]?\d+|0\.\d+)",
                "learning rate [TO BE FILLED: learning rate]",
            ),
            (
                r"(?<![A-Za-z0-9])\d+(?:\.\d+)?[eE][\-–\u2010-\u2012\u2212]\d+\b",
                "[TO BE FILLED: learning rate]",
            ),
            # Named metrics without % (F1, mAP, AUC)
            (
                r"\bF1(?:[-\s]*score)?\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?%?",
                "[TO BE FILLED: F1 score]",
            ),
            (
                r"\b(?:mAP|AUC)\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?%?",
                "[TO BE FILLED: accuracy]",
            ),
            # Percentages (e.g. 94.3%, ±20 %, 99 %)
            (
                r"(?:(?:sub[-\u2010-\u2012\u2212\s]*|~|±|around|approximately|up\s+to)\s*)?\d+(?:\.\d+)?\s*%",
                _pct_placeholder,
            ),
            # Memory / model sizes
            (
                r"\b\d+(?:\.\d+)?\s*(?:MB|GB|KB|MiB|GiB|TB)\b",
                "[TO BE FILLED: model size]",
            ),
            # Inference latency / runtime in ms
            (
                r"(?:(?:\b(?:sub|under|below)[-\u2010-\u2012\u2212\s]*)|~)?\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?)\b",
                "[TO BE FILLED: latency]",
            ),
            # Epochs & batch size
            (
                r"\b\d+\s+epochs?\b",
                "[TO BE FILLED: epochs]",
            ),
            (
                r"\bbatch\s+size(?:\s+of)?\s*(?:is|=|:)?\s*\d+\b",
                "batch size [TO BE FILLED: batch size]",
            ),
            # Hardware models with invented version/series numbers
            (
                r"\bRaspberry\s+Pi\s+\d+(?:\s*B\+?)?\b",
                "[TO BE FILLED: hardware]",
            ),
            (
                r"\bNVIDIA\s+(?:Jetson\s+[A-Za-z0-9]+|(?:RTX|GTX|Tesla)\s+\d+[A-Za-z]*)\b|\b(?:Jetson\s+(?:Nano|Xavier|Orin|TX\d)|(?:RTX|GTX)\s+\d{3,4}(?:\s*Ti)?|Tesla\s+[VTPA]\d+|A100|H100)\b",
                "[TO BE FILLED: hardware]",
            ),
            # Dataset splits & counts not present in input
            (
                r"\b\d{1,2}/\d{1,2}/\d{1,2}\s+(?:train/validation/test|train/val/test|split)\b",
                "[TO BE FILLED: dataset split]",
            ),
            (
                r"\b\d[\d,]*\s*(?:images|samples|classes|instances)\b",
                "[TO BE FILLED: dataset size]",
            ),
        ]

        comparative_patterns = [
            r"\b(?:significantly\s+)?outperform(?:s|ed|ing)?\b",
            r"\bstate[-\u2010-\u2012\u2212\s]+of[-\u2010-\u2012\u2212\s]+the[-\u2010-\u2012\u2212\s]+art\b",
            r"\bcompetitive\s+(?:accuracy|performance|results)\b",
            r"\bsuperior\s+(?:accuracy|performance|results)\b",
        ]

        def _ground_text(text: str) -> str:
            out = text
            for pattern, repl in rules:
                out = _replace_if_ungrounded(out, pattern, repl)
            if not has_results:
                for comp_pat in comparative_patterns:
                    out = re.sub(
                        comp_pat,
                        "[TO BE FILLED: comparative evaluation]",
                        out,
                        flags=re.IGNORECASE,
                    )
            return out

        clean_abstract = _ground_text(writer_output.abstract)
        if not has_results and "[TO BE FILLED:" not in clean_abstract:
            clean_abstract = (
                clean_abstract.rstrip()
                + " Experimental results remain [TO BE FILLED: evaluation metrics]."
            )

        clean_sections: List[DraftSection] = []
        for sec in writer_output.sections:
            content = _ground_text(sec.content)
            is_ph = sec.is_placeholder
            if not has_results and "result" in sec.section_name.lower():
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
