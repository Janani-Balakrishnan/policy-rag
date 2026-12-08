"""
Retrieval metrics. Pure functions over ranked lists of (filename, page), so they are easy
to test and to explain.

Expected pages are ALTERNATIVES: when the same fact appears on two pages, finding either
counts. The exception is a cross_doc question, which needs facts from several documents:
it is fully recalled only when at least one expected page from EACH expected document is
in the top k.

    hit@k     1 if any expected page is in the top k, else 0.
    recall@k  single-document questions: same as hit@k.
              cross_doc: share of expected documents with an expected page in the top k
              (2 of 3 documents found -> 0.67).
    RR        1 / rank of the first expected page, 0 if none is in the list.
              MRR is its mean. Computed over the top MRR_DEPTH only, so a long list
              (vector search returns 20) is not favoured over a short one.
"""

import statistics
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from eval.golden import Page, Question

K = 5
MRR_DEPTH = 10


def hit_at_k(ranked: Sequence[Page], expected: Iterable[Page], k: int = K) -> float:
    expected = set(expected)
    return float(any(p in expected for p in ranked[:k]))


def recall_at_k(ranked: Sequence[Page], expected: Iterable[Page], cross_doc: bool,
                k: int = K) -> float:
    expected = set(expected)
    if not cross_doc:
        return hit_at_k(ranked, expected, k)
    documents = {f for f, _ in expected}
    found = {f for f, page in ranked[:k] if (f, page) in expected}
    return len(found) / len(documents)


def reciprocal_rank(ranked: Sequence[Page], expected: Iterable[Page],
                    depth: int = MRR_DEPTH) -> float:
    expected = set(expected)
    for rank, page in enumerate(ranked[:depth], start=1):
        if page in expected:
            return 1 / rank
    return 0.0


def leaked(ranked_filenames: Iterable[str], role_tags: Sequence[str],
           document_tags: Mapping[str, Sequence[str]]) -> int:
    """How many returned chunks come from a document the role may not read.

    Checked against the tags stored in the database, independently of the SQL filter
    that should already have removed them: this must always be 0.
    """
    return sum(1 for f in ranked_filenames if not set(document_tags[f]) & set(role_tags))


def score_question(q: Question, ranked: Sequence[Page]) -> Dict[str, float]:
    """The three metrics for one answerable question."""
    return {"hit": hit_at_k(ranked, q.expected_pages),
            "recall": recall_at_k(ranked, q.expected_pages, q.type == "cross_doc"),
            "rr": reciprocal_rank(ranked, q.expected_pages)}


def summarise(rows: Sequence[Tuple[Question, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """Mean hit@k / recall@k / MRR, overall and per question type: {group: {metric: mean, n}}."""
    groups: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for q, scores in rows:
        groups["overall"].append(scores)
        groups[q.type].append(scores)
    return {name: {**{m: statistics.fmean(s[m] for s in scores) for m in ("hit", "recall", "rr")},
                   "n": len(scores)}
            for name, scores in groups.items()}


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0..100): an actual observed value, no interpolation."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    rank = max(1, -(-len(ordered) * pct // 100))       # ceil without importing math
    return ordered[int(rank) - 1]


def cap_per_document(ranked: Sequence, cap: Optional[int], filename=lambda item: item[0]) -> List:
    """Reorder so no document has more than `cap` items before every document has had its
    turn: walk the ranked list, keep an item if its document is still under the cap, and
    move the rest to the end in their original order. None = no cap (unchanged).

    The top k of the result is what the LLM would see with MAX_CHUNKS_PER_DOC = cap: other
    documents get the places that a 3rd or 4th chunk of one document would have taken.
    """
    if cap is None:
        return list(ranked)
    counts: Dict[str, int] = defaultdict(int)
    kept, overflow = [], []
    for item in ranked:
        doc = filename(item)
        if counts[doc] < cap:
            counts[doc] += 1
            kept.append(item)
        else:
            overflow.append(item)
    return kept + overflow
