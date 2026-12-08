"""Judge vs human agreement (eval/agreement.py). Pure functions, no API calls."""

from eval import agreement


def row(label, faithful=True, relevancy=5, notes=""):
    return {"label_id": label, "question_id": "g" + label[1:], "faithful": faithful,
            "relevancy": relevancy, "notes": notes}


def key(faith, rel):
    return {"run": "r", "judge_faithfulness": faith, "judge_relevancy": rel}


def test_validate_accepts_a_good_file():
    assert agreement.validate([row(f"h{i}") for i in range(10)]) == []


def test_validate_reports_each_problem():
    rows = [row("h1", faithful=None), row("h2", relevancy=6), row("h3", relevancy=True),
            row("h4", relevancy="4"), row("h4")]
    problems = agreement.validate(rows, expected=10)
    assert "5 rows, expected 10" in problems
    assert any(p.startswith("h1: faithful") for p in problems)
    assert any(p.startswith("h2: relevancy") for p in problems)
    assert any(p.startswith("h3: relevancy") for p in problems)   # True is not a score
    assert any(p.startswith("h4: relevancy") for p in problems)   # "4" is a string
    assert "h4: duplicate label_id" in problems


def test_judge_fraction_maps_to_true_false_or_no_verdict():
    assert agreement.judge_faithful(1.0) is True
    assert agreement.judge_faithful(0.8) is False
    assert agreement.judge_faithful(None) is None


def test_compare_counts_and_lists_disagreements():
    rows = [row("h1", True, 5), row("h2", True, 4), row("h3", False, 2, "invented date"),
            row("h4", True, 5, "no claims")]
    keys = {"h1": key(1.0, 5), "h2": key(1.0, 5), "h3": key(1.0, 4), "h4": key(None, 3)}
    result = agreement.compare(rows, keys)

    assert (result["faithfulness_agree"], result["faithfulness_compared"]) == (2, 3)
    assert result["faithfulness_no_verdict"] == ["h4"]
    assert result["relevancy_exact"] == 1          # only h1
    assert result["relevancy_within_1"] == 2       # h1, h2 (h3 and h4 are 2 apart)
    by_label = {d["label_id"]: d for d in result["disagreements"]}
    assert set(by_label) == {"h2", "h3", "h4"}
    assert by_label["h3"]["on"] == ["faithfulness", "relevancy"]
    assert by_label["h3"]["notes"] == "invented date"
    assert by_label["h4"]["on"] == ["relevancy"]   # no faithfulness verdict to disagree with
