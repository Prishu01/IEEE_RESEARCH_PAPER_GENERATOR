"""
Writer Agent
────────────
Drafts each IEEE section using ONLY the user's input and the verified
citation pool. Never invents references or experimental results.
"""

from __future__ import annotations

import json
import re
from typing import List

from app.agents.base import BaseAgent
from app.agents.llm_client import chat_complete
from app.schemas.paper import (
    ResearchPaperInput,
    PlannerOutput,
    LiteratureOutput,
    WriterOutput,
    DraftSection,
)

_SYSTEM_PROMPT = """
You are the Writer Agent in a multi-agent IEEE research paper generator.

RULES (strictly enforced):
1. Draft each IEEE section in formal academic English. Keep sections SHORT and focused:
   - Abstract: exactly 120-150 words
   - Introduction: 100-130 words
   - Related Work: 100-130 words (cite 3-5 references)
   - Methodology: 130-160 words
   - Implementation: 100-130 words
   - Results and Discussion: 120-150 words
   - Conclusion: 80-100 words
   - Future Work: 60-80 words
2. You may ONLY cite papers from the provided citation pool using [1], [2], etc.
3. Do NOT invent any citation numbers beyond what is in the pool.
4. If results data is missing, write "[Insert experimental results here]" as placeholder.
5. Do NOT fabricate accuracy scores or performance metrics not given by the user.
6. A system architecture diagram exists as "Fig. 1: <caption>". You MUST cite it once in the Methodology section as "Fig. 1" (e.g., "The proposed architecture is illustrated in Fig. 1.").
7. Return ONLY a valid JSON object — no text before or after. Schema:
{
  "abstract": "<120-150 word abstract>",
  "index_terms": ["term1", "term2", "term3", "term4"],
  "sections": [
    {"section_name": "<name>", "content": "<text>", "is_placeholder": false}
  ]
}
"""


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
                max_tokens=6000,  # enough for complete JSON without truncation
            )

        data = self._parse_json(raw)
        sections = [DraftSection(**s) for s in data.get("sections", [])]
        output = WriterOutput(
            sections=sections,
            abstract=data.get("abstract", ""),
            index_terms=data.get("index_terms", plan.index_terms),
        )

        # ── Strip hallucinated citations not in the verified pool ─────────────
        valid_nums = {p.ref_number for p in literature.papers}
        output = self._sanitize_citations(output, valid_nums)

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

        # Citation pool — keep brief (title + year only) to save tokens
        pool_lines = []
        for p in lit.papers:
            first_author = p.authors[0] if p.authors else "Unknown"
            year = p.year or "n.d."
            pool_lines.append(f"  [{p.ref_number}] {first_author}, \"{p.title[:80]}\", {year}.")
        pool_text = "\n".join(pool_lines) if pool_lines else "  (No papers retrieved)"

        # Section plan — section name + placeholder flag only (skip verbose guidance)
        plan_lines = []
        for s in plan.sections:
            flag = " [PLACEHOLDER]" if s.placeholder else ""
            plan_lines.append(f"  - {s.section_name}{flag}")
        plan_text = "\n".join(plan_lines)

        return f"""=== PROJECT INFO ===
Title: {d.title}
Problem: {d.problem_statement[:300]}
Description: {d.description[:300]}
Technologies: {techs}
Dataset: {d.dataset or "Not provided"}
Methodology: {d.methodology[:300]}
Results: {d.results or "Not provided"}
Venue: {d.target_venue or "Not specified"}

=== SECTIONS TO DRAFT ===
{plan_text}

=== CITATION POOL ===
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
            self.logger.debug("Citation sanitizer: all citations are within pool.")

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
