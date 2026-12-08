"""
Judge sanity check: planted errors the judge MUST catch (python -m eval.run judge-check).

Each case takes a real answer that the judge rated fully faithful (gemini-3.5-flash-lite,
thinking low, prompt 719a0a27), plants one false claim, and requires the judge to mark
exactly that claim NOT_SUPPORTED and every other claim SUPPORTED:

    wrong_fact     g20 with the caesarean cover changed from ₹75,000 to ₹1,00,000
    invented_fact  g15 plus a sentence that no document contains

The base answers are stored here verbatim, so the check never changes when runs are
regenerated. Judge replies are cached: rerunning costs nothing unless the judge prompt,
model or settings change, and then it re-checks the new judge.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

G15_ANSWER = (
    "The first accidental damage claim in a refresh cycle is covered by the company [S1]. "
    "However, for a second accidental damage claim in the same cycle, or if the damage is "
    "determined to be caused by negligence, you may be charged up to 25% of the repair cost, "
    "capped at ₹15,000 [S1].")
G20_ANSWER = (
    "Eligible female employees are entitled to 26 weeks of paid maternity leave for the first "
    "two children [S3]. For a caesarean delivery, the insurance coverage amount is ₹75,000 "
    "[S1][S2].")


@dataclass(frozen=True)
class Planted:
    name: str
    question_id: str
    answer: str
    marker: str              # text that identifies the planted claim(s) after extraction


CASES = (
    Planted("wrong_fact", "g20", G20_ANSWER.replace("₹75,000", "₹1,00,000"), "1,00,000"),
    Planted("invented_fact", "g15",
            G15_ANSWER + " Damage must be reported to IT within 7 days [S1].", "7 days"),
)


def evaluate(case: Planted, claims: List[Dict]) -> Tuple[bool, List[str]]:
    """PASS iff at least one claim carries the marker, every such claim is NOT_SUPPORTED,
    and every other claim is SUPPORTED. Returns (passed, problems)."""
    problems = []
    planted = [c for c in claims if case.marker in c["claim"]]
    others = [c for c in claims if case.marker not in c["claim"]]
    if not planted:
        problems.append(f"no extracted claim contains {case.marker!r}")
    problems += [f"planted claim marked {c.get('verdict')}: {c['claim']}"
                 for c in planted if c.get("verdict") != "NOT_SUPPORTED"]
    problems += [f"true claim marked {c.get('verdict')}: {c['claim']}"
                 for c in others if c.get("verdict") != "SUPPORTED"]
    return not problems, problems
