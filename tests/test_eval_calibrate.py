"""Not-found gate calibration (eval/calibrate.py). Pure functions: no database, no API."""

import math

import pytest

from eval import calibrate as cal
from eval.calibrate import Case, Evaluation

A, B = "Leave.pdf", "Insurance.pdf"


def case(id_="q", answerable=True, expected=((A, 1),), reranked=(((A, 1), 3.0),),
         vector_top=0.7, type_="single"):
    return Case(id_, type_, answerable, frozenset(expected), tuple(reranked), vector_top)


# ---------------------------------------------------------------- Wilson interval
def test_wilson_known_values():
    lo, hi = cal.wilson(5, 10)
    assert (lo, hi) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))
    # 0 of 9: the lower bound is 0 and the upper is z²/(n + z²), not 0 as a naive p̂ says
    assert cal.wilson(0, 9) == (0.0, pytest.approx(3.8416 / 12.8416, abs=1e-4))
    assert cal.wilson(9, 9)[1] == 1.0
    assert cal.wilson(0, 0) == (0.0, 1.0)


# ---------------------------------------------------------------- gates
def test_rerank_gate_filters_each_chunk():
    c = case(reranked=(((B, 9), 2.0), ((A, 1), -3.0)))
    assert cal.context(c, "rerank", 0.0, math.inf) == [(B, 9)]          # weak correct chunk dropped
    assert cal.context(c, "rerank", -5.0, math.inf) == [(B, 9), (A, 1)]
    assert cal.context(c, "rerank", 5.0, math.inf) is None


def test_vector_gate_keeps_the_reranked_top_k_unfiltered():
    c = case(reranked=(((B, 9), 2.0), ((A, 1), -3.0)), vector_top=0.70)
    assert cal.context(c, "vector", math.inf, 0.69) == [(B, 9), (A, 1)]
    assert cal.context(c, "vector", math.inf, 0.71) is None


def test_either_gate_answers_when_one_side_passes():
    c = case(reranked=(((A, 1), -3.0),), vector_top=0.70)
    assert cal.context(c, "either", 0.0, 0.69) == [(A, 1)]               # vector side
    assert cal.context(c, "either", -4.0, 0.80) == [(A, 1)]              # rerank side
    assert cal.context(c, "either", 0.0, 0.80) is None


def test_context_is_limited_to_top_k():
    c = case(reranked=tuple(((A, p), 1.0) for p in range(1, 9)))
    assert len(cal.context(c, "vector", math.inf, 0.0)) == cal.TOP_K


def test_unknown_gate_is_an_error():
    with pytest.raises(ValueError):
        cal.context(case(), "magic", 0.0, 0.0)


# ---------------------------------------------------------------- outcomes
def test_outcome_reasons():
    answerable = case(expected=((A, 1),))
    assert cal.outcome(answerable, [(A, 1)]).ok
    assert cal.outcome(answerable, None).reason == "gate"
    assert cal.outcome(answerable, [(B, 2)]).reason == "retrieval"
    unanswerable = case(answerable=False, expected=())
    assert cal.outcome(unanswerable, None).ok
    assert cal.outcome(unanswerable, [(B, 2)]).reason == "answered"


def test_cross_doc_coverage_is_reported():
    c = case(type_="cross_doc", expected=((A, 4), (B, 11), (B, 12)))
    assert cal.outcome(c, [(A, 4), (A, 2)]).documents_covered == "1/2"
    assert cal.outcome(c, [(B, 12), (A, 4)]).documents_covered == "2/2"


def test_best_correct_rerank_only_looks_at_top_k():
    ranked = tuple(((B, p), 9.0 - p) for p in range(1, 6)) + (((A, 1), 1.0),)
    c = case(reranked=ranked)
    assert c.best_correct_rerank() == -math.inf          # (A, 1) is 6th
    assert c.best_correct_rerank(top_k=6) == 1.0


# ---------------------------------------------------------------- sweeping and choosing
def test_candidate_thresholds_are_gap_midpoints_plus_both_ends():
    assert cal.candidate_thresholds([2.0, 0.0, 1.0, 1.0, -math.inf]) == [-1.0, 0.5, 1.5, 3.0]
    assert cal.candidate_thresholds([]) == [0.0]


def evaluation(t, fnf, fa, n_ans=20, n_un=10):
    return Evaluation(t, math.inf, tuple(f"a{i}" for i in range(fnf)),
                      tuple(f"u{i}" for i in range(fa)), n_ans, n_un)


def test_choose_applies_the_agreed_rule():
    evaluations = [evaluation(0, 0, 8), evaluation(1, 1, 5), evaluation(2, 2, 3),
                   evaluation(3, 3, 1)]                  # 3/20 = 15% false not-found: too many
    assert cal.choose(evaluations).t_rerank == 2


def test_choose_breaks_ties_by_false_not_found_then_the_middle():
    evaluations = [evaluation(0, 2, 3), evaluation(1, 1, 3), evaluation(2, 1, 3),
                   evaluation(3, 1, 3), evaluation(4, 2, 3)]
    assert cal.choose(evaluations).t_rerank == 2


def test_choose_returns_none_when_nothing_is_feasible():
    assert cal.choose([evaluation(0, 5, 0)]) is None


def test_ten_percent_is_inclusive():
    assert cal.choose([evaluation(0, 2, 0)]) is not None        # 2/20 = exactly 10%


def test_change_points_collapse_equal_outcomes():
    evaluations = [evaluation(0, 0, 3), evaluation(1, 0, 3), evaluation(2, 1, 3),
                   evaluation(3, 1, 3), evaluation(4, 1, 3)]
    rows = cal.change_points(evaluations, key=lambda e: e.t_rerank)
    assert [(lo, hi) for lo, hi, _ in rows] == [(0, 1), (2, 4)]


def test_pareto_keeps_only_improvements():
    evaluations = [evaluation(0, 0, 5), evaluation(1, 0, 6), evaluation(2, 1, 5),
                   evaluation(3, 2, 2), evaluation(4, 3, 2)]
    front = cal.pareto(evaluations)
    assert [(len(e.false_not_found), len(e.false_answer)) for e in front] == [(0, 5), (2, 2)]


def test_sweep_end_to_end_on_a_separable_toy_set():
    """Answerable questions score high, unanswerable low: a perfect threshold exists."""
    cases = [case(f"a{i}", reranked=(((A, 1), 5.0 + i),), vector_top=0.8) for i in range(3)]
    cases += [case(f"u{i}", answerable=False, expected=(), reranked=(((B, 2), -5.0 - i),),
                   vector_top=0.6) for i in range(2)]
    best = cal.choose(cal.sweep(cases, "rerank"))
    assert best.false_not_found == () and best.false_answer == ()
    assert -5.0 < best.t_rerank <= 5.0
    best = cal.choose(cal.sweep(cases, "vector"))
    assert best.false_answer == () and 0.6 < best.t_vector <= 0.8
