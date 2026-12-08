"""Selection of answers for human labelling (eval/labels.py)."""

from eval import labels


def cand(run, id_, type_, f):
    return {"run": run, "id": id_, "type": type_, "faithfulness": f}


def test_mixed_selection_distinct_questions():
    cands = [cand("A", "g01", "code", 1.0), cand("B", "g01", "code", 0.5),
             cand("A", "g02", "single", 0.8), cand("A", "g31", "role", None),
             cand("B", "g03", "single", 1.0), cand("A", "g04", "paraphrase", 1.0),
             cand("B", "g05", "cross_doc", 1.0), cand("A", "g06", "role", 1.0)]
    chosen = labels.select(cands, n=6, max_low=5)
    ids = [c["id"] for c in chosen]
    assert len(ids) == len(set(ids)) == 6
    assert ids[:3] == ["g01", "g02", "g31"]        # low faithfulness first, then a no-claim one
    assert chosen[0]["run"] == "B"                  # the unfaithful version of g01 was picked


def test_low_faithfulness_is_capped():
    cands = [cand("A", f"g{i:02}", "single", 0.5) for i in range(8)] + \
            [cand("A", f"h{i:02}", "single", 1.0) for i in range(8)]
    chosen = labels.select(cands, n=10, max_low=5)
    assert sum(c["faithfulness"] < 1 for c in chosen) == 5 and len(chosen) == 10


def test_fewer_candidates_than_n():
    assert len(labels.select([cand("A", "g01", "code", 1.0)], n=10)) == 1
