"""
Not-found gate calibration (stage C). No LLM calls: works on the saved retrieval results.

A gate decides, before the LLM, whether to answer or to say "not found". Three are compared:

    rerank  (a)  current design: keep the top-k reranked chunks scoring >= T_rerank; none
                 left -> not found. The filter is per chunk, so a weak but correct chunk
                 can be dropped from the context even when the question is answered.
    vector  (b)  answer if the best vector (cosine) similarity >= T_vector; the context is
                 the top-k reranked chunks, unfiltered (the reranker only orders).
    either  (c)  answer if (a) or (b) would; the context is the top-k reranked chunks,
                 unfiltered.

Outcomes, per question:
    answerable    correct if the gate answers AND the context holds an expected page.
                  Else a "false not-found": reason "gate" (it said not found) or
                  "retrieval" (it answered from a context without an expected page).
    unanswerable  a "false answer" if the gate answers at all. (The LLM may still say
                  NOT_FOUND itself; stage D measures that separately.)

Choosing (the rule agreed for Step 5): among thresholds with false-not-found <= 10%, take
the lowest false-answer rate; ties -> the lowest false-not-found rate; still tied -> the
middle of the tied range, so the threshold sits as far as possible from the observed
scores on either side.
"""

import math
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from eval.golden import Page, Question

TOP_K = 5                    # = RAG_TOP_K: chunks the LLM sees
MAX_FALSE_NOT_FOUND = 0.10
GATES = ("rerank", "vector", "either")


@dataclass(frozen=True)
class Case:
    id: str
    type: str
    answerable: bool
    expected: FrozenSet[Page]
    reranked: Tuple[Tuple[Page, float], ...]      # best first
    vector_top: float                             # best cosine similarity (role-filtered)

    @property
    def rerank_top(self) -> float:
        return self.reranked[0][1] if self.reranked else -math.inf

    def best_correct_rerank(self, top_k: int = TOP_K) -> float:
        """Best rerank score of an expected page within the top k (-inf if none is there)."""
        return max((s for p, s in self.reranked[:top_k] if p in self.expected),
                   default=-math.inf)


def cases_from_results(questions: Sequence[Question], results: Sequence[dict],
                       mode: str) -> List[Case]:
    by_id = {q.id: q for q in questions}
    cases = []
    for r in results:
        q = by_id[r["id"]]
        reranked = tuple(((h["filename"], h["page"]), h["score"]) for h in r["modes"][mode])
        vector = r["modes"]["vector"]
        cases.append(Case(q.id, q.type, q.answerable, frozenset(q.expected_pages), reranked,
                          vector[0]["score"] if vector else -math.inf))
    return cases


def context(case: Case, gate: str, t_rerank: float, t_vector: float,
            top_k: int = TOP_K) -> Optional[List[Page]]:
    """The pages the LLM would see, or None for "not found"."""
    top = case.reranked[:top_k]
    if gate == "rerank":
        kept = [p for p, s in top if s >= t_rerank]
        return kept or None
    if gate == "vector":
        passes = case.vector_top >= t_vector
    elif gate == "either":
        passes = case.rerank_top >= t_rerank or case.vector_top >= t_vector
    else:
        raise ValueError(f"unknown gate {gate!r}")
    return [p for p, _ in top] if passes and top else None


@dataclass(frozen=True)
class Outcome:
    id: str
    ok: bool
    reason: str = ""                   # "gate" | "retrieval" | "answered" (unanswerable)
    documents_covered: str = ""        # cross_doc: "2/3" expected documents in the context


def outcome(case: Case, pages: Optional[List[Page]]) -> Outcome:
    if not case.answerable:
        return Outcome(case.id, pages is None, "" if pages is None else "answered")
    if pages is None:
        return Outcome(case.id, False, "gate", _coverage(case, []))
    if not set(pages) & case.expected:
        return Outcome(case.id, False, "retrieval", _coverage(case, pages))
    return Outcome(case.id, True, "", _coverage(case, pages))


def _coverage(case: Case, pages: Sequence[Page]) -> str:
    if case.type != "cross_doc":
        return ""
    documents = {f for f, _ in case.expected}
    found = {f for f, p in pages if (f, p) in case.expected}
    return f"{len(found)}/{len(documents)}"


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a proportion k/n. Unlike the normal approximation it
    stays inside [0, 1] and is sensible at k = 0 or k = n, which small samples hit often."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Evaluation:
    t_rerank: float
    t_vector: float
    false_not_found: Tuple[str, ...]         # ids
    false_answer: Tuple[str, ...]
    n_answerable: int
    n_unanswerable: int

    @property
    def fnf_rate(self) -> float:
        return len(self.false_not_found) / self.n_answerable

    @property
    def fa_rate(self) -> float:
        return len(self.false_answer) / self.n_unanswerable


def evaluate(cases: Sequence[Case], gate: str, t_rerank: float, t_vector: float) -> Evaluation:
    fnf, fa = [], []
    for case in cases:
        result = outcome(case, context(case, gate, t_rerank, t_vector))
        if not result.ok:
            (fnf if case.answerable else fa).append(case.id)
    return Evaluation(t_rerank, t_vector, tuple(fnf), tuple(fa),
                      sum(c.answerable for c in cases), sum(not c.answerable for c in cases))


def candidate_thresholds(values: Iterable[float]) -> List[float]:
    """One threshold per gap between observed values (its midpoint), plus one below all
    and one above all. Any other threshold behaves exactly like one of these."""
    finite = sorted({v for v in values if math.isfinite(v)})
    if not finite:
        return [0.0]
    mids = [(a + b) / 2 for a, b in zip(finite, finite[1:])]
    return [finite[0] - 1, *mids, finite[-1] + 1]


def choose(evaluations: Sequence[Evaluation],
           max_fnf: float = MAX_FALSE_NOT_FOUND) -> Optional[Evaluation]:
    """The agreed rule; None if no threshold keeps false-not-found within max_fnf."""
    feasible = [e for e in evaluations if e.fnf_rate <= max_fnf + 1e-12]
    if not feasible:
        return None
    best = min((e.fa_rate, e.fnf_rate) for e in feasible)
    tied = [e for e in feasible if (e.fa_rate, e.fnf_rate) == best]
    return tied[len(tied) // 2]          # input is in threshold order: the middle one


def sweep(cases: Sequence[Case], gate: str, top_k: int = TOP_K) -> List[Evaluation]:
    """Every distinct threshold (pair, for "either"), in threshold order."""
    rerank_values = candidate_thresholds(s for c in cases for _, s in c.reranked[:top_k])
    vector_values = candidate_thresholds(c.vector_top for c in cases)
    if gate == "rerank":
        return [evaluate(cases, gate, t, math.inf) for t in rerank_values]
    if gate == "vector":
        return [evaluate(cases, gate, math.inf, t) for t in vector_values]
    return [evaluate(cases, gate, tr, tv) for tr in rerank_values for tv in vector_values]


def change_points(evaluations: Sequence[Evaluation], key) -> List[Tuple[float, float, Evaluation]]:
    """Collapse runs of thresholds with the same outcome: (lowest, highest, evaluation)."""
    rows: List[Tuple[float, float, Evaluation]] = []
    for e in evaluations:
        t = key(e)
        if rows and (rows[-1][2].false_not_found, rows[-1][2].false_answer) == \
                (e.false_not_found, e.false_answer):
            rows[-1] = (rows[-1][0], t, rows[-1][2])
        else:
            rows.append((t, t, e))
    return rows


def pareto(evaluations: Sequence[Evaluation]) -> List[Evaluation]:
    """For the 2-D "either" sweep: the best (lowest false-answer) evaluation for each
    false-not-found count, keeping only those that improve on every lower count."""
    best: Dict[int, Evaluation] = {}
    for e in evaluations:
        k = len(e.false_not_found)
        if k not in best or len(e.false_answer) < len(best[k].false_answer):
            best[k] = e
    front, lowest_fa = [], math.inf
    for k in sorted(best):
        if len(best[k].false_answer) < lowest_fa:
            front.append(best[k])
            lowest_fa = len(best[k].false_answer)
    return front
