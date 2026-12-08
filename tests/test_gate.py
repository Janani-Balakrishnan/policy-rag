"""The not-found gate (app/answer.py gate_decision / prepare): rerank OR vector."""

import pytest

from app.answer import AskTrace, gate_decision, prepare
from app.retrieval import Candidate, Retrieval


def result(scores, similarity):
    candidates = [Candidate(i, f"chunk {i}", "doc.pdf", 1, rerank_score=s)
                  for i, s in enumerate(scores)]
    return Retrieval(candidates, {}, similarity)


@pytest.mark.parametrize("scores, similarity, expected", [
    ([1.0, -3.0], 0.70, "both"),
    ([1.0, -3.0], 0.60, "rerank"),
    ([-3.0], 0.70, "vector"),
    ([-3.0], 0.60, "both_failed"),
    ([0.0], 0.674, "both"),                  # thresholds are inclusive (>=)
    ([-3.0], None, "both_failed"),           # vector search found nothing
    ([1.0], None, "rerank"),
    ([], 0.99, "both_failed"),               # nothing to send: never "answer"
])
def test_gate_decision(scores, similarity, expected):
    assert gate_decision(result(scores, similarity), 5, 0.0, 0.674) == expected


def test_only_the_top_k_rerank_score_counts():
    """The best score sits at position 1 (candidates are sorted); a top_k of 1 still sees it."""
    assert gate_decision(result([2.0, 1.0], 0.1), 1, 0.0, 0.674) == "rerank"


def test_prepare_sends_the_top_k_unfiltered_when_the_gate_passes():
    trace = AskTrace()
    prepared = prepare(result([3.0, -2.0, -9.0], 0.5), 2, 0.0, 0.674, trace)
    assert [c.rerank_score for c in prepared.hits] == [3.0, -2.0]
    assert [s["id"] for s in prepared.sources] == ["S1", "S2"]
    assert (prepared.gate, trace.gate, trace.passed, trace.candidates) == ("rerank", "rerank", 2, 3)


def test_prepare_sends_nothing_when_both_sides_fail():
    trace = AskTrace()
    prepared = prepare(result([-3.0], 0.5), 5, 0.0, 0.674, trace)
    assert (prepared.hits, prepared.sources, prepared.gate) == ([], [], "both_failed")
    assert prepared.scores == [-3.0]


def test_the_ask_log_line_names_the_gate(client, monkeypatch, caplog, use_llm):
    from app import main as rag
    from tests.fakes import LEAVE
    use_llm(reply=lambda p: "24 days [S1].")
    monkeypatch.setattr(rag, "MIN_RERANK_SCORE", 5.0)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")

    client.post("/ask", json={"question": "How many annual leave days?"})

    (record,) = [r for r in caplog.records if r.name == "policy_rag.ask"]
    assert " gate=vector " in record.getMessage()
