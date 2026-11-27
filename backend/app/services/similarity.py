"""
Similarity Checker Service (Phase G)
────────────────────────────────────
Compares each generated section (and Abstract) against retrieved reference titles
and abstracts using:
  1. Word 6-gram overlap (primary, completely offline).
  2. Semantic cosine similarity:
     - Google Gemini embeddings when GEMINI_API_KEY is configured and allowed, or
     - Stopword-filtered TF-IDF cosine fallback (offline, zero extra dependencies).

This is a basic internal similarity check — NOT a dedicated plagiarism checker and
gives no guarantee of originality.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from app.agents.grounding import split_sentences
from app.agents.llm_client import _is_real_key
from app.core.config import settings
from app.schemas.paper import (
    DraftSection,
    FlaggedSentence,
    PaperReference,
    SectionSimilarityReport,
    SimilarityReport,
)

logger = logging.getLogger(__name__)

SIMILARITY_DISCLAIMER = (
    "Basic internal similarity check. It does not replace a dedicated plagiarism "
    "checker and gives no guarantee of originality."
)

NGRAM_N = 6
_NGRAM_OVERLAP_THRESHOLD = 0.25
_NGRAM_COUNT_THRESHOLD = 3
# Calibration-derived thresholds (v2 calibration over 60 sentences: 12 copied + 12 paraphrased
# from real reference abstracts + 36 live-generated paper sentences; gating TF-IDF high_overlap
# on abstract 6-gram support yields Precision=1.0, Recall=1.0, FP=0):
# - TF-IDF + abstract 6-gram support required for Tier 1 High Overlap; TF-IDF alone -> Tier 2 only
# - Gemini thresholds below are UNCALIBRATED (daily free-tier embedding quota exhausted)
_TFIDF_THRESHOLD = 0.35
_TFIDF_TOPIC_THRESHOLD = 0.12
_GEMINI_THRESHOLD = 0.90  # UNCALIBRATED (quota exhausted during calibration)
_GEMINI_TOPIC_THRESHOLD = 0.78  # UNCALIBRATED (quota exhausted during calibration)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "while", "of", "in", "on", "at",
    "to", "for", "from", "by", "with", "as", "is", "are", "was", "were", "be",
    "been", "being", "this", "that", "these", "those", "it", "its", "they",
    "their", "them", "we", "our", "us", "he", "she", "his", "her", "which",
    "who", "whom", "whose", "what", "where", "when", "why", "how", "can",
    "could", "may", "might", "shall", "should", "will", "would", "do", "does",
    "did", "have", "has", "had", "not", "no", "nor", "so", "than", "too",
    "very", "also", "only", "such", "into", "over", "under", "between",
    "through", "during", "before", "after", "above", "below", "up", "down",
    "out", "off", "about", "against", "all", "each", "every", "both", "few",
    "more", "most", "other", "some", "any", "own", "same", "then",
}

_PLACEHOLDER_RE = re.compile(r"\[(?:TO BE FILLED|Insert)[^\]]*\]", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")


def _strip_artifacts(text: str) -> str:
    cleaned = _PLACEHOLDER_RE.sub(" ", text or "")
    cleaned = _CITATION_RE.sub(" ", cleaned)
    return cleaned


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", _strip_artifacts(text).lower())


def _ngrams(tokens: Sequence[str], n: int = NGRAM_N) -> set[Tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _cosine_vec(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (math.sqrt(na) * math.sqrt(nb))))


def _tfidf_cosine_matrix(
    sent_texts: List[str],
    ref_texts: List[str],
) -> List[List[float]]:
    if not sent_texts or not ref_texts:
        return [[0.0] * len(ref_texts) for _ in sent_texts]

    sent_docs = [[t for t in _tokenize(s) if t not in _STOPWORDS] for s in sent_texts]
    ref_docs = [[t for t in _tokenize(r) if t not in _STOPWORDS] for r in ref_texts]
    all_docs = sent_docs + ref_docs
    total_docs = len(all_docs)

    df: Counter[str] = Counter()
    for doc in all_docs:
        for term in set(doc):
            df[term] += 1

    idf: Dict[str, float] = {
        term: math.log((1.0 + total_docs) / (1.0 + freq)) + 1.0
        for term, freq in df.items()
    }

    def _to_vec(doc: List[str]) -> Tuple[Dict[str, float], float]:
        if not doc:
            return {}, 0.0
        tf = Counter(doc)
        total = float(len(doc))
        vec = {t: (cnt / total) * idf[t] for t, cnt in tf.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return vec, norm

    sent_vecs = [_to_vec(d) for d in sent_docs]
    ref_vecs = [_to_vec(d) for d in ref_docs]

    matrix: List[List[float]] = []
    for s_vec, s_norm in sent_vecs:
        row: List[float] = []
        for r_vec, r_norm in ref_vecs:
            if s_norm <= 0.0 or r_norm <= 0.0:
                row.append(0.0)
                continue
            dot = sum(w * r_vec.get(t, 0.0) for t, w in s_vec.items())
            row.append(max(0.0, min(1.0, dot / (s_norm * r_norm))))
        matrix.append(row)
    return matrix


_GEMINI_EMBED_MODEL = "gemini-embedding-001"


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "rate limit", "too many requests", "quota"))


async def _gemini_embedding_matrix(
    sent_texts: List[str],
    ref_texts: List[str],
) -> Tuple[List[List[float]], str]:
    """
    Compute Gemini embeddings via google-genai async client using `gemini-embedding-001`
    with exponential backoff on 429/rate-limit errors (up to 3 attempts).
    Raises on persistent error/timeout so caller falls back to TF-IDF cosine.
    """
    from google import genai

    client = genai.Client(api_key=settings.gemini_api_key)
    all_texts = [t if t.strip() else "empty" for t in (sent_texts + ref_texts)]

    max_attempts = 3
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            vectors: List[List[float]] = []
            batch_size = 90
            for start in range(0, len(all_texts), batch_size):
                chunk = all_texts[start : start + batch_size]
                resp = await asyncio.wait_for(
                    client.aio.models.embed_content(model=_GEMINI_EMBED_MODEL, contents=chunk),
                    timeout=10.0,
                )
                embs = getattr(resp, "embeddings", None) or []
                for e in embs:
                    vals = getattr(e, "values", None)
                    if vals is None and isinstance(e, dict):
                        vals = e.get("values")
                    vectors.append(list(vals or []))

            if len(vectors) != len(all_texts) or any(not v for v in vectors):
                raise ValueError("Incomplete embedding vectors returned by Gemini.")

            sent_vecs = vectors[: len(sent_texts)]
            ref_vecs = vectors[len(sent_texts) :]
            matrix = [
                [_cosine_vec(sv, rv) for rv in ref_vecs]
                for sv in sent_vecs
            ]
            return matrix, _GEMINI_EMBED_MODEL
        except Exception as exc:
            last_exc = exc
            msg_lower = str(exc).lower()
            if "perday" in msg_lower or "per day" in msg_lower:
                logger.warning(
                    "Gemini embeddings daily quota exhausted (%s); falling back to TF-IDF immediately.",
                    type(exc).__name__,
                )
                break
            if _is_rate_limit_error(exc) and attempt < max_attempts:
                delay = float(2 ** (attempt - 1))
                logger.warning(
                    "Gemini embeddings rate-limited on attempt %d/%d; backing off %.1fs…",
                    attempt,
                    max_attempts,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            break

    raise last_exc or RuntimeError("Gemini embedding call failed.")


async def compute_similarity_report(
    abstract: str,
    sections: List[DraftSection],
    references: List[PaperReference],
    *,
    allow_embeddings: bool = True,
) -> SimilarityReport:
    """
    Compare Abstract + every generated section against retrieved reference titles
    and abstracts using 6-gram overlap (primary) and Gemini or TF-IDF cosine similarity.
    """
    blocks: List[Tuple[str, str]] = [("Abstract", abstract or "")] + [
        (s.section_name, s.content or "") for s in sections
    ]

    flat_entries: List[Tuple[str, str, List[str], set[Tuple[str, ...]]]] = []
    sec_order: List[str] = []
    seen_secs: set[str] = set()
    for sec_name, block_text in blocks:
        if sec_name not in seen_secs:
            seen_secs.add(sec_name)
            sec_order.append(sec_name)
        for sent in split_sentences(block_text):
            toks = _tokenize(sent)
            flat_entries.append((sec_name, sent, toks, _ngrams(toks, NGRAM_N)))

    ref_records: List[Tuple[int, str, str, set[Tuple[str, ...]]]] = []
    for ref in references:
        r_text = f"{ref.title or ''} {ref.abstract or ''}".strip()
        # Exclude reference titles from 6-gram overlap checks (citing a title is normal);
        # only 6-grams found inside ref.abstract can trigger lexical overlap.
        r_abs_toks = _tokenize(ref.abstract or "")
        ref_records.append((ref.ref_number, ref.title, r_text, _ngrams(r_abs_toks, NGRAM_N)))

    use_gemini = bool(
        allow_embeddings
        and _is_real_key(settings.gemini_api_key)
        and flat_entries
        and ref_records
    )

    sem_matrix: List[List[float]] = []
    used_gemini_model: Optional[str] = None
    if use_gemini:
        try:
            sem_matrix, used_gemini_model = await _gemini_embedding_matrix(
                [e[1] for e in flat_entries],
                [r[2] for r in ref_records],
            )
        except Exception as exc:
            logger.debug("Gemini embeddings unavailable (%s); falling back to TF-IDF cosine.", type(exc).__name__)
            sem_matrix = []
            used_gemini_model = None

    if used_gemini_model:
        method_used = f"6-gram overlap (primary, offline) + Gemini embeddings cosine topic similarity ({used_gemini_model})"
        sem_threshold = _GEMINI_THRESHOLD
        topic_threshold = _GEMINI_TOPIC_THRESHOLD
    else:
        method_used = "6-gram overlap (primary, offline) + TF-IDF cosine topic similarity (offline fallback)"
        sem_threshold = _TFIDF_THRESHOLD
        topic_threshold = _TFIDF_TOPIC_THRESHOLD
        if flat_entries and ref_records:
            sem_matrix = _tfidf_cosine_matrix(
                [e[1] for e in flat_entries],
                [r[2] for r in ref_records],
            )
        else:
            sem_matrix = [[0.0] * len(ref_records) for _ in flat_entries]

    sec_buckets: Dict[str, Dict[str, object]] = {
        name: {
            "total": 0,
            "max_ngram": 0.0,
            "max_sem": 0.0,
            "flagged": [],
            "similar_topic": [],
        }
        for name in sec_order
    }
    all_flagged: List[FlaggedSentence] = []
    all_similar_topic: List[FlaggedSentence] = []

    for s_idx, (sec_name, sent_text, s_toks, s_grams) in enumerate(flat_entries):
        bucket = sec_buckets[sec_name]
        bucket["total"] = int(bucket["total"]) + 1
        if not ref_records or len(s_toks) < NGRAM_N:
            continue

        best_ngram_ratio = 0.0
        best_matched_cnt = 0
        best_sem = 0.0
        best_ref_num: Optional[int] = None
        best_ref_title = ""
        best_score = -1.0

        sem_row = sem_matrix[s_idx] if s_idx < len(sem_matrix) else []
        for r_idx, (ref_num, ref_title, _, r_grams) in enumerate(ref_records):
            matched_cnt = len(s_grams & r_grams) if (s_grams and r_grams) else 0
            overlap_ratio = (matched_cnt / len(s_grams)) if s_grams else 0.0
            sem_score = float(sem_row[r_idx]) if r_idx < len(sem_row) else 0.0

            combined = overlap_ratio * 2.0 + sem_score
            if combined > best_score:
                best_score = combined
                best_ngram_ratio = overlap_ratio
                best_matched_cnt = matched_cnt
                best_sem = sem_score
                best_ref_num = ref_num
                best_ref_title = ref_title

        if best_ngram_ratio > float(bucket["max_ngram"]):
            bucket["max_ngram"] = round(best_ngram_ratio, 4)
        if best_sem > float(bucket["max_sem"]):
            bucket["max_sem"] = round(best_sem, 4)

        ngram_flag = best_matched_cnt >= 1 and (
            best_ngram_ratio >= _NGRAM_OVERLAP_THRESHOLD
            or best_matched_cnt >= _NGRAM_COUNT_THRESHOLD
        )
        # TF-IDF cosine alone NEVER triggers Tier 1 high_overlap; it requires 6-gram support in ref.abstract.
        sem_flag = (
            (best_sem >= sem_threshold)
            if used_gemini_model
            else (best_matched_cnt >= 1 and best_sem >= sem_threshold)
        )
        topic_flag = (not ngram_flag) and (not sem_flag) and (best_sem >= topic_threshold)

        if ngram_flag or sem_flag:
            reasons: List[str] = []
            if ngram_flag:
                reasons.append(
                    f"{best_matched_cnt} matching 6-gram(s) ({best_ngram_ratio * 100:.0f}% overlap)"
                )
            if sem_flag:
                reasons.append(f"topic similarity {best_sem:.2f}")
            flagged = FlaggedSentence(
                section_name=sec_name,
                sentence=sent_text,
                tier="high_overlap",
                ngram_overlap=round(best_ngram_ratio, 4),
                matched_ngrams=best_matched_cnt,
                semantic_score=round(best_sem, 4),
                matched_ref_number=best_ref_num,
                matched_ref_title=best_ref_title,
                reason="; ".join(reasons),
            )
            bucket_flagged: List[FlaggedSentence] = bucket["flagged"]  # type: ignore[assignment]
            bucket_flagged.append(flagged)
            all_flagged.append(flagged)
        elif topic_flag:
            topic_item = FlaggedSentence(
                section_name=sec_name,
                sentence=sent_text,
                tier="similar_topic",
                ngram_overlap=round(best_ngram_ratio, 4),
                matched_ngrams=best_matched_cnt,
                semantic_score=round(best_sem, 4),
                matched_ref_number=best_ref_num,
                matched_ref_title=best_ref_title,
                reason=f"topic similarity {best_sem:.2f} (informational only)",
            )
            bucket_topic: List[FlaggedSentence] = bucket["similar_topic"]  # type: ignore[assignment]
            bucket_topic.append(topic_item)
            all_similar_topic.append(topic_item)

    section_reports: List[SectionSimilarityReport] = []
    for name in sec_order:
        b = sec_buckets[name]
        f_list: List[FlaggedSentence] = b["flagged"]  # type: ignore[assignment]
        t_list: List[FlaggedSentence] = b["similar_topic"]  # type: ignore[assignment]
        section_reports.append(
            SectionSimilarityReport(
                section_name=name,
                total_sentences=int(b["total"]),
                flagged_count=len(f_list),
                similar_topic_count=len(t_list),
                max_ngram_overlap=float(b["max_ngram"]),
                max_semantic_score=float(b["max_sem"]),
                flagged_sentences=f_list,
                similar_topic_sentences=t_list,
            )
        )

    return SimilarityReport(
        method_used=method_used,
        disclaimer=SIMILARITY_DISCLAIMER,
        total_flagged=len(all_flagged),
        total_similar_topic=len(all_similar_topic),
        sections=section_reports,
        flagged_sentences=all_flagged,
        similar_topic_sentences=all_similar_topic,
    )
