"""
Literature Agent
────────────────
Queries Semantic Scholar, arXiv, CrossRef, and OpenAlex for real papers
and returns a deduplicated, ranked citation pool.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import httpx
from typing import Optional, List

from app.agents.base import BaseAgent
from app.core.config import settings
from app.schemas.paper import PaperReference, LiteratureOutput

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(20.0)
_MAX_PER_QUERY = 3      # papers per query per API
_MAX_TOTAL = 15         # hard cap on total references


class LiteratureAgent(BaseAgent):
    name = "LiteratureAgent"

    async def run(self, queries: List[str]) -> LiteratureOutput:
        self.log(f"Searching {len(queries)} queries across 4 APIs…")

        async with httpx.AsyncClient(timeout=_TIMEOUT, follow_redirects=True) as client:
            tasks = []
            for q in queries:
                tasks.append(self._search_semantic_scholar(client, q))
                tasks.append(self._search_arxiv(client, q))
                tasks.append(self._search_crossref(client, q))
                tasks.append(self._search_openalex(client, q))

            results = await asyncio.gather(*tasks, return_exceptions=True)

        raw: List[PaperReference] = []
        for r in results:
            if isinstance(r, Exception):
                logger.warning("Literature API error: %s", r)
            elif isinstance(r, list):
                raw.extend(r)

        deduplicated = self._deduplicate(raw)
        ranked = self._rank(deduplicated)[: _MAX_TOTAL]

        # Assign sequential reference numbers
        for i, p in enumerate(ranked, start=1):
            p.ref_number = i

        self.log(f"Retrieved {len(ranked)} unique references.")
        return LiteratureOutput(papers=ranked, query_used=queries)

    # ── Semantic Scholar ───────────────────────────────────────────────────────

    async def _search_semantic_scholar(
        self, client: httpx.AsyncClient, query: str
    ) -> List[PaperReference]:
        params = {
            "query": query,
            "limit": _MAX_PER_QUERY,
            "fields": "title,authors,year,venue,externalIds,url,abstract",
        }
        headers = {}
        if settings.semantic_scholar_api_key:
            headers["x-api-key"] = settings.semantic_scholar_api_key
        try:
            resp = await client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params=params,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            return [self._ss_to_ref(p) for p in data if p.get("title")]
        except Exception as exc:
            logger.debug("Semantic Scholar error for '%s': %s", query, exc)
            return []

    def _ss_to_ref(self, p: dict) -> PaperReference:
        authors = [a.get("name", "") for a in p.get("authors", [])]
        doi = p.get("externalIds", {}).get("DOI")
        return PaperReference(
            ref_number=0,
            title=p.get("title", "Unknown Title"),
            authors=authors,
            venue=p.get("venue") or None,
            year=p.get("year"),
            doi=doi,
            url=p.get("url"),
            abstract=self._clean_abstract(p.get("abstract")),
            source_api="semantic_scholar",
        )

    # ── arXiv ─────────────────────────────────────────────────────────────────

    async def _search_arxiv(
        self, client: httpx.AsyncClient, query: str
    ) -> List[PaperReference]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": _MAX_PER_QUERY,
        }
        try:
            resp = await client.get(
                "https://export.arxiv.org/api/query", params=params
            )
            resp.raise_for_status()
            return self._parse_arxiv(resp.text)
        except Exception as exc:
            logger.debug("arXiv error for '%s': %s", query, exc)
            return []

    def _parse_arxiv(self, xml_text: str) -> List[PaperReference]:
        import xml.etree.ElementTree as ET

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []

        refs = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            if title_el is None:
                continue
            title = title_el.text.strip().replace("\n", " ")

            authors = [
                a.find("atom:name", ns).text
                for a in entry.findall("atom:author", ns)
                if a.find("atom:name", ns) is not None
            ]
            published = entry.find("atom:published", ns)
            year: Optional[int] = None
            if published is not None and published.text:
                try:
                    year = int(published.text[:4])
                except ValueError:
                    pass
            link_el = entry.find("atom:id", ns)
            url = link_el.text.strip() if link_el is not None else None
            summary_el = entry.find("atom:summary", ns)
            abstract = self._clean_abstract(summary_el.text if summary_el is not None else None)

            refs.append(
                PaperReference(
                    ref_number=0,
                    title=title,
                    authors=authors,
                    venue="arXiv",
                    year=year,
                    doi=None,
                    url=url,
                    abstract=abstract,
                    source_api="arxiv",
                )
            )
        return refs

    # ── CrossRef ──────────────────────────────────────────────────────────────

    async def _search_crossref(
        self, client: httpx.AsyncClient, query: str
    ) -> List[PaperReference]:
        params = {
            "query": query,
            "rows": _MAX_PER_QUERY,
            "select": "title,author,published-print,DOI,URL,container-title",
            "mailto": settings.crossref_email,
        }
        try:
            resp = await client.get(
                "https://api.crossref.org/works", params=params
            )
            resp.raise_for_status()
            items = resp.json().get("message", {}).get("items", [])
            return [self._cr_to_ref(it) for it in items if it.get("title")]
        except Exception as exc:
            logger.debug("CrossRef error for '%s': %s", query, exc)
            return []

    def _cr_to_ref(self, it: dict) -> PaperReference:
        titles = it.get("title", ["Unknown"])
        title = titles[0] if titles else "Unknown"
        authors = [
            f"{a.get('given','')} {a.get('family','')}".strip()
            for a in it.get("author", [])
        ]
        year: Optional[int] = None
        pp = it.get("published-print", {}).get("date-parts", [[]])
        if pp and pp[0]:
            try:
                year = int(pp[0][0])
            except (TypeError, ValueError):
                pass
        venue_list = it.get("container-title", [])
        venue = venue_list[0] if venue_list else None
        return PaperReference(
            ref_number=0,
            title=title,
            authors=authors,
            venue=venue,
            year=year,
            doi=it.get("DOI"),
            url=it.get("URL"),
            source_api="crossref",
        )

    # ── OpenAlex ──────────────────────────────────────────────────────────────

    async def _search_openalex(
        self, client: httpx.AsyncClient, query: str
    ) -> List[PaperReference]:
        params = {
            "search": query,
            "per-page": _MAX_PER_QUERY,
            "select": "title,authorships,publication_year,primary_location,doi,id,abstract_inverted_index",
        }
        try:
            resp = await client.get(
                "https://api.openalex.org/works", params=params
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return [self._oa_to_ref(r) for r in results if r.get("title")]
        except Exception as exc:
            logger.debug("OpenAlex error for '%s': %s", query, exc)
            return []

    def _oa_to_ref(self, r: dict) -> PaperReference:
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in r.get("authorships", [])
        ]
        venue: Optional[str] = None
        loc = r.get("primary_location", {})
        if loc and loc.get("source"):
            venue = loc["source"].get("display_name")
        doi = r.get("doi")
        if doi and doi.startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        abstract = self._reconstruct_openalex_abstract(r.get("abstract_inverted_index"))
        return PaperReference(
            ref_number=0,
            title=r.get("title", "Unknown Title"),
            authors=authors,
            venue=venue,
            year=r.get("publication_year"),
            doi=doi,
            url=r.get("id"),
            abstract=abstract,
            source_api="openalex",
        )

    @staticmethod
    def _clean_abstract(raw: Optional[str], limit: int = 240) -> Optional[str]:
        if not raw or not isinstance(raw, str):
            return None
        cleaned = re.sub(r"\s+", " ", raw).strip()
        if not cleaned:
            return None
        return cleaned[:limit].rstrip() + ("..." if len(cleaned) > limit else "")

    @classmethod
    def _reconstruct_openalex_abstract(cls, inv_index: Optional[dict]) -> Optional[str]:
        if not isinstance(inv_index, dict) or not inv_index:
            return None
        pairs = []
        for word, positions in inv_index.items():
            if not isinstance(positions, list):
                continue
            for pos in positions:
                if isinstance(pos, int) and pos < 60:
                    pairs.append((pos, word))
        if not pairs:
            return None
        pairs.sort(key=lambda item: item[0])
        return cls._clean_abstract(" ".join(word for _, word in pairs))

    # ── Deduplication & ranking ───────────────────────────────────────────────

    def _dedup_key(self, p: PaperReference) -> str:
        if p.doi:
            return f"doi:{p.doi.lower()}"
        # Fallback: hash of normalised title
        norm = re.sub(r"\W+", "", p.title.lower())
        return f"title:{hashlib.md5(norm.encode()).hexdigest()}"

    def _deduplicate(self, papers: List[PaperReference]) -> List[PaperReference]:
        seen: set = set()
        out: List[PaperReference] = []
        for p in papers:
            key = self._dedup_key(p)
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    def _rank(self, papers: List[PaperReference]) -> List[PaperReference]:
        """Prefer papers with DOI, recent year, and complete metadata."""
        def score(p: PaperReference) -> float:
            s = 0.0
            if p.doi:
                s += 3
            if p.year and p.year >= 2018:
                s += 2
            if p.authors:
                s += 1
            if p.venue:
                s += 1
            return s

        return sorted(papers, key=score, reverse=True)
