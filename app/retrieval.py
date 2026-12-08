"""
Hybrid retrieval: vector search + keyword search, merged with reciprocal rank fusion (RRF),
then reranked by a cross-encoder.

    question ─┬─ embed (Gemini) ── vector search (top SEARCH_K) ─┐
              └─ keyword search (top SEARCH_K) ──────────────────┴─ RRF ─ top RERANK_CANDIDATES (15)
                                                                         ─ cross-encoder ─ sorted

Embedding (a network call) and keyword search (a database query) don't depend on each other,
so they run at the same time. Both searches filter by role inside the SQL (db.py).

Why both searches: vectors find text with the same MEANING in other words ("time off" ~
"leave"), but are weak on exact codes like CFG-ENG-01. Keyword search finds exact words and
codes, but misses paraphrases. RRF combines the two lists by rank alone, so their very
different score scales (cosine similarity vs ts_rank_cd) never need to be compared.
"""

import asyncio
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app import db

SEARCH_K = int(os.getenv("RAG_SEARCH_K", "20"))                  # per search
# Kept after fusion and scored by the cross-encoder. 15: same recall@5 as 20 on the Step 5
# golden set (0.94; 10 drops to 0.92, losing cross-document pages) at ~25% less rerank time.
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "15"))
RRF_K = 60     # the constant from the original RRF paper (Cormack et al., 2009)

# A word or a code: letters/digits, optionally joined by inner hyphens (LV-CL, CFG-ENG-01).
_TERM = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def keyword_query(question: str) -> str:
    """The question's words joined with "or", in websearch_to_tsquery syntax.

    Passed as is, websearch_to_tsquery would require EVERY word of the question to occur in
    a chunk, which almost never happens for a full question. With "or", a chunk matching any
    word is found, and ts_rank_cd ranks chunks matching more words higher. Postgres drops
    stop words ("how", "do", "i") itself.

    Only letters, digits and inner hyphens are kept, so websearch syntax characters (quotes,
    a leading "-" meaning NOT) can never reach the query. The word "or" itself is dropped:
    it would be read as the operator.
    """
    terms = []
    for term in _TERM.findall(question):
        if term.lower() != "or" and term.lower() not in (t.lower() for t in terms):
            terms.append(term)
    return " or ".join(terms)


@dataclass
class Candidate:
    chunk_id: int
    content: str
    filename: str
    page: int
    vector_rank: Optional[int] = None          # 1 = best; None = not in the vector top-k
    vector_similarity: Optional[float] = None
    keyword_rank: Optional[int] = None         # 1 = best; None = no keyword match
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None       # cross-encoder logit; higher = more relevant


def rrf(vector_hits: Sequence[db.Hit], keyword_hits: Sequence[db.Hit],
        k: int = RRF_K, limit: int = RERANK_CANDIDATES) -> List[Candidate]:
    """Reciprocal rank fusion: score = sum over the lists a chunk is in of 1 / (k + rank).

    Rank 1 in one list scores 1/61; rank 1 in both scores 2/61. k = 60 flattens the curve,
    so being found by both searches counts for more than being first in only one of them.
    """
    by_id: Dict[int, Candidate] = {}

    def candidate(hit: db.Hit) -> Candidate:
        return by_id.setdefault(hit.chunk_id, Candidate(hit.chunk_id, hit.content,
                                                        hit.filename, hit.page))

    for rank, hit in enumerate(vector_hits, start=1):
        c = candidate(hit)
        c.vector_rank, c.vector_similarity = rank, hit.score
        c.rrf_score += 1 / (k + rank)
    for rank, hit in enumerate(keyword_hits, start=1):
        c = candidate(hit)
        c.keyword_rank = rank
        c.rrf_score += 1 / (k + rank)
    # chunk_id breaks ties, so the same input always gives the same order.
    return sorted(by_id.values(), key=lambda c: (-c.rrf_score, c.chunk_id))[:limit]


@dataclass
class Retrieval:
    candidates: List[Candidate]                 # reranked: best first
    timings_ms: Dict[str, float] = field(default_factory=dict)
    # Best cosine similarity in the vector search (before fusion); None if it found nothing.
    # One side of the not-found gate (answer.prepare).
    top_vector_similarity: Optional[float] = None

    def candidates_as_dicts(self) -> List[dict]:
        return [asdict(c) for c in self.candidates]


async def retrieve(session: AsyncSession, question: str, tags: Sequence[str], *,
                   embed_query: Callable[[str], np.ndarray],
                   rerank: Callable[[str, List[str]], List[float]],
                   search_k: int = SEARCH_K,
                   n_candidates: int = RERANK_CANDIDATES) -> Retrieval:
    """Hybrid search + rerank for one question. Timings are recorded per stage, in ms.

    embed_query and rerank are blocking (Gemini call / CPU model), so they run in worker
    threads; the event loop keeps serving other requests meanwhile.
    """
    timings: Dict[str, float] = {}

    async def timed(name, awaitable):
        start = time.perf_counter()
        result = await awaitable
        timings[name] = round((time.perf_counter() - start) * 1000, 1)
        return result

    # Concurrent: the network call and the database query overlap.
    # return_exceptions=True: if the embedding fails, still wait for the keyword query to
    # finish before raising. A plain gather raises at once, and the request would then close
    # the session while the query is still running on it (IllegalStateChangeError).
    query_vector, keyword_hits = await asyncio.gather(
        timed("embed", asyncio.to_thread(embed_query, question)),
        timed("keyword", db.keyword_search(session, keyword_query(question), search_k, tags)),
        return_exceptions=True)
    for outcome in (query_vector, keyword_hits):
        if isinstance(outcome, BaseException):
            raise outcome
    vector_hits = await timed("vector", db.vector_search(session, query_vector, search_k, tags))

    candidates = rrf(vector_hits, keyword_hits, limit=n_candidates)
    if candidates:
        scores = await timed("rerank", asyncio.to_thread(
            rerank, question, [c.content for c in candidates]))
        for c, score in zip(candidates, scores, strict=True):
            c.rerank_score = float(score)
        candidates.sort(key=lambda c: -c.rerank_score)
    else:
        timings["rerank"] = 0.0
    top_similarity = vector_hits[0].score if vector_hits else None
    return Retrieval(candidates, timings, top_similarity)
