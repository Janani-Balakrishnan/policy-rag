"""Retrieval metrics (eval/metrics.py) and the golden-set loader (eval/golden.py)."""

import json

import pytest

from eval import golden, metrics
from eval.golden import Question

A, B, C = "Leave.pdf", "Insurance.pdf", "IT.pdf"


def question(pages, type_="single", answerable=True):
    return Question("q", "?", "all", answerable, type_, False, False, "", tuple(pages))


# ---------------------------------------------------------------- hit / recall / RR
def test_hit_counts_any_expected_page_in_top_k():
    ranked = [(C, 1), (C, 2), (A, 3)]
    assert metrics.hit_at_k(ranked, [(A, 3)], k=3) == 1.0
    assert metrics.hit_at_k(ranked, [(A, 3)], k=2) == 0.0


def test_repeated_pages_are_alternatives_for_recall():
    """The same fact on two pages: finding either one is full recall."""
    expected = [(B, 3), (B, 6)]
    assert metrics.recall_at_k([(B, 6)], expected, cross_doc=False) == 1.0
    assert metrics.recall_at_k([(C, 1)], expected, cross_doc=False) == 0.0


def test_cross_doc_recall_needs_one_page_per_document():
    expected = [(A, 4), (B, 11), (B, 12), (C, 4)]
    # one page of each of the 3 documents (B via either alternative)
    assert metrics.recall_at_k([(A, 4), (B, 12), (C, 4)], expected, cross_doc=True) == 1.0
    # two of three documents
    assert metrics.recall_at_k([(A, 4), (B, 11), (B, 12)], expected,
                               cross_doc=True) == pytest.approx(2 / 3)
    # a page of an expected document that is NOT an expected page does not count
    assert metrics.recall_at_k([(A, 1), (B, 11), (C, 4)], expected,
                               cross_doc=True) == pytest.approx(2 / 3)


def test_cross_doc_recall_respects_k():
    expected = [(A, 4), (C, 4)]
    ranked = [(A, 4), (B, 1), (B, 2), (B, 3), (B, 4), (C, 4)]
    assert metrics.recall_at_k(ranked, expected, cross_doc=True, k=5) == 0.5
    assert metrics.recall_at_k(ranked, expected, cross_doc=True, k=6) == 1.0


def test_reciprocal_rank_uses_first_expected_page_and_depth():
    ranked = [(C, 1), (A, 2), (A, 3)]
    assert metrics.reciprocal_rank(ranked, [(A, 3), (A, 2)]) == 0.5
    assert metrics.reciprocal_rank(ranked, [(B, 9)]) == 0.0
    assert metrics.reciprocal_rank(ranked, [(A, 3)], depth=2) == 0.0


def test_empty_result_list_scores_zero():
    assert metrics.score_question(question([(A, 1)]), []) == {"hit": 0.0, "recall": 0.0,
                                                               "rr": 0.0}


# ---------------------------------------------------------------- leakage
def test_leaked_counts_chunks_from_documents_the_role_cannot_read():
    tags = {"Comp.pdf": ["hr"], A: ["all"]}
    assert metrics.leaked([A, A], ("all",), tags) == 0
    assert metrics.leaked([A, "Comp.pdf", "Comp.pdf"], ("all",), tags) == 2
    assert metrics.leaked([A, "Comp.pdf"], ("all", "hr"), tags) == 0


# ---------------------------------------------------------------- aggregation
def test_summarise_means_overall_and_per_type():
    rows = [(question([(A, 1)], "single"), {"hit": 1.0, "recall": 1.0, "rr": 1.0}),
            (question([(A, 1)], "single"), {"hit": 0.0, "recall": 0.0, "rr": 0.0}),
            (question([(A, 1), (B, 1)], "cross_doc"), {"hit": 1.0, "recall": 0.5, "rr": 0.5})]
    s = metrics.summarise(rows)
    assert s["single"] == {"hit": 0.5, "recall": 0.5, "rr": 0.5, "n": 2}
    assert s["cross_doc"]["recall"] == 0.5
    assert s["overall"]["n"] == 3
    assert s["overall"]["hit"] == pytest.approx(2 / 3)


def test_percentile_is_nearest_rank():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert metrics.percentile(values, 50) == 50
    assert metrics.percentile(values, 95) == 100
    assert metrics.percentile([7], 95) == 7
    with pytest.raises(ValueError):
        metrics.percentile([], 50)


# ---------------------------------------------------------------- golden set
def test_the_real_golden_set_loads_with_the_agreed_counts():
    questions = golden.load()
    assert len(questions) == 32
    assert sum(q.answerable for q in questions) == 23
    subset = [q for q in questions if q.flash_subset]
    assert len(subset) == 15 and sum(q.answerable for q in subset) == 11
    assert {q.id for q in questions if q.accept_partial} == {"g28", "g29", "g31"}
    # A question asked as "all" never expects an HR-only document.
    hr_only = {"Nexora_Compensation_Guidelines_HR_Only.pdf", "Nexora_Onboarding_Form_PII_Test.pdf"}
    assert not any(f in hr_only for q in questions if q.role == "all"
                   for f in q.expected_documents)
    # cross_doc questions really span documents.
    assert all(len(q.expected_documents) >= 2 for q in questions if q.type == "cross_doc")


def _row(**changes):
    row = {"id": "x", "question": "?", "role": "all", "answerable": True, "type": "single",
           "flash_subset": False, "accept_partial": False, "expected_answer": "",
           "expected_sources": [{"filename": A, "page": 1}]}
    row.update(changes)
    return json.dumps(row)


@pytest.mark.parametrize("changes, message", [
    ({"type": "singel"}, "unknown type"),
    ({"role": "admin"}, "unknown role"),
    ({"expected_sources": []}, "need sources"),
    ({"answerable": False}, "need sources"),
    ({"extra": 1}, "fields differ"),
])
def test_golden_parse_rejects_typos(changes, message):
    with pytest.raises(ValueError, match=message):
        golden.parse(_row(**changes))


def test_golden_load_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text(_row() + "\n" + _row() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        golden.load(path)


# ---------------------------------------------------------------- per-document cap
def test_cap_per_document_moves_overflow_to_the_end_in_order():
    ranked = [(A, 1), (A, 2), (A, 3), (B, 1), (A, 4), (C, 1)]
    assert metrics.cap_per_document(ranked, 2) == [(A, 1), (A, 2), (B, 1), (C, 1), (A, 3), (A, 4)]
    assert metrics.cap_per_document(ranked, None) == ranked
    assert metrics.cap_per_document(ranked, 10) == ranked


def test_cap_per_document_with_scored_items():
    ranked = [((A, 1), 5.0), ((A, 2), 4.0), ((B, 1), 1.0)]
    capped = metrics.cap_per_document(ranked, 1, filename=lambda item: item[0][0])
    assert capped == [((A, 1), 5.0), ((B, 1), 1.0), ((A, 2), 4.0)]
