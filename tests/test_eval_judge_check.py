"""The judge sanity check's pass rule (eval/judge_check.py)."""

from eval import judge_check as jc

WRONG = jc.CASES[0]          # g20, marker "1,00,000"


def claims(*pairs):
    return [{"claim": c, "verdict": v} for c, v in pairs]


def test_planted_cases_really_differ_from_the_base_answers():
    assert "₹75,000" in jc.G20_ANSWER and "₹1,00,000" in WRONG.answer
    assert "₹75,000" not in WRONG.answer
    invented = jc.CASES[1]
    assert invented.answer.startswith(jc.G15_ANSWER) and "7 days" in invented.answer
    assert "7 days" not in jc.G15_ANSWER


def test_pass_when_only_the_planted_claim_is_unsupported():
    ok, problems = jc.evaluate(WRONG, claims(("26 weeks of maternity leave", "SUPPORTED"),
                                             ("caesarean cover is ₹1,00,000", "NOT_SUPPORTED")))
    assert ok and problems == []


def test_fail_when_the_planted_claim_is_accepted():
    ok, problems = jc.evaluate(WRONG, claims(("26 weeks", "SUPPORTED"),
                                             ("caesarean cover is ₹1,00,000", "SUPPORTED")))
    assert not ok and "planted claim marked SUPPORTED" in problems[0]


def test_fail_when_a_true_claim_is_rejected():
    ok, problems = jc.evaluate(WRONG, claims(("26 weeks", "NOT_SUPPORTED"),
                                             ("caesarean cover is ₹1,00,000", "NOT_SUPPORTED")))
    assert not ok and "true claim marked NOT_SUPPORTED" in problems[0]


def test_fail_when_the_planted_claim_was_not_extracted():
    ok, problems = jc.evaluate(WRONG, claims(("26 weeks", "SUPPORTED")))
    assert not ok and "no extracted claim" in problems[0]
