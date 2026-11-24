"""
Planner Agent
─────────────
Maps user input onto the IEEE paper structure and generates search queries
for the Literature Agent.
"""

from __future__ import annotations

import json
import re
from typing import List
from app.agents.base import BaseAgent
from app.agents.llm_client import chat_complete
from app.schemas.paper import ResearchPaperInput, PlannerOutput, IEEESectionPlan

_IEEE_SECTIONS = [
    "Title",
    "Abstract",
    "Index Terms",
    "I. Introduction",
    "II. Related Work",
    "III. Methodology",
    "IV. Implementation",
    "V. Results and Discussion",
    "VI. Conclusion",
    "VII. Future Work",
    "References",
]

_SYSTEM_PROMPT = """
You are the Planner Agent in a multi-agent IEEE research paper generator.

Your tasks:
1. Map the user's project information onto the standard IEEE paper sections listed.
2. For each section, write a short guidance note (2-4 sentences) describing what content
   the Writer Agent should include, based on the user's input.
3. Mark a section as requiring a placeholder (placeholder=true) if the user has NOT provided
   the necessary information (e.g. no results given → Results section needs a placeholder).
4. Generate 5-8 precise academic search queries to find relevant prior work.
5. Suggest 4-6 IEEE-style index terms.
6. List any missing information flags.

Return a valid JSON object matching this schema exactly:
{
  "sections": [
    {"section_name": "<name>", "guidance": "<guidance text>", "placeholder": false}
  ],
  "search_queries": ["<query 1>", ...],
  "index_terms": ["<term 1>", ...],
  "missing_info_flags": ["<flag 1>", ...]
}

Do NOT add any text outside the JSON object.
"""


class PlannerAgent(BaseAgent):
    name = "PlannerAgent"

    async def run(self, input_data: ResearchPaperInput) -> PlannerOutput:
        self.log("Starting planning phase...")
        self._input_data = input_data  # keep for fallback use

        user_prompt = self._build_prompt(input_data)
        with self._timed("LLM call"):
            raw = await chat_complete(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.2,
                max_tokens=3000,   # 11 sections × ~200 tokens each needs headroom
            )

        data = self._parse_json(raw, input_data)
        output = PlannerOutput(
            sections=[IEEESectionPlan(**s) for s in data["sections"]],
            search_queries=data.get("search_queries", []),
            index_terms=data.get("index_terms", []),
            missing_info_flags=data.get("missing_info_flags", []),
        )
        self.log(
            f"Planned {len(output.sections)} sections, "
            f"{len(output.search_queries)} queries, "
            f"{len(output.missing_info_flags)} missing-info flags."
        )
        return output

    # ── helpers ────────────────────────────────────────────────────────────────

    def _build_prompt(self, d: ResearchPaperInput) -> str:
        techs = ", ".join(d.technologies)
        lines = [
            f"Paper Title: {d.title}",
            f"Problem Statement: {d.problem_statement}",
            f"Description: {d.description}",
            f"Technologies: {techs}",
            f"Dataset: {d.dataset or 'Not provided'}",
            f"Methodology: {d.methodology}",
            f"Results: {d.results or 'Not provided'}",
            f"Target Venue: {d.target_venue or 'Not specified'}",
            "",
            f"IEEE Sections required: {', '.join(_IEEE_SECTIONS)}",
        ]
        return "\n".join(lines)

    def _parse_json(self, raw: str, input_data: ResearchPaperInput) -> dict:
        # Strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            # Sanitise the snippet: encode to ASCII with backslash-escapes so
            # Windows cp1252 console handlers don't raise UnicodeEncodeError.
            safe_snippet = raw[:500].encode("ascii", errors="backslashreplace").decode("ascii")
            self.logger.error("Failed to parse Planner JSON: %s\nRaw: %s", exc, safe_snippet)
            # Build meaningful fallback queries from user data instead of raw LLM output
            title_words = input_data.title.split()[:6]
            techs = input_data.technologies[:3]
            fallback_queries = [
                input_data.title,
                " ".join(title_words[:4]),
                " ".join(techs),
                f"{input_data.title} survey",
                f"{' '.join(techs)} deep learning",
            ]
            return {
                "sections": [
                    {"section_name": s, "guidance": "Write this section based on the user input.", "placeholder": False}
                    for s in _IEEE_SECTIONS
                ],
                "search_queries": [q for q in fallback_queries if q.strip()],
                "index_terms": techs,
                "missing_info_flags": ["Planner JSON parse error – using fallback plan"],
            }
