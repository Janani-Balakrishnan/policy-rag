"""
Picking answers for human labelling (eval/human_labels.jsonl), to check the judge.

The file the human fills in has NO judge scores in it: seeing them would anchor the labels.
The judge's scores for the same answers go to eval/results/human_label_keys.json, and
agreement is computed only after the labels are filled in.

Selection (deterministic, so it can be re-run): mixed faithfulness, not just easy cases.
    1. every answer the judge found not fully faithful (lowest first), up to max_low
    2. one answer with no checkable claims (e.g. "this information is not available")
    3. fill up with fully faithful answers, alternating runs and question types
Each question id appears at most once, so ten labels cover ten different questions.
"""

from typing import Dict, List


def select(candidates: List[Dict], n: int = 10, max_low: int = 5) -> List[Dict]:
    """candidates: {"run", "id", "type", "faithfulness" (float | None), ...}."""
    chosen: List[Dict] = []
    used = set()

    def take(c):
        if len(chosen) < n and c["id"] not in used:
            chosen.append(c)
            used.add(c["id"])

    low = sorted((c for c in candidates if c["faithfulness"] is not None
                  and c["faithfulness"] < 1), key=lambda c: (c["faithfulness"], c["run"], c["id"]))
    for c in low:
        if sum(1 for x in chosen if x["faithfulness"] is not None and x["faithfulness"] < 1) < max_low:
            take(c)
    for c in sorted((c for c in candidates if c["faithfulness"] is None),
                    key=lambda c: (c["run"], c["id"]))[:1]:
        take(c)

    full = [c for c in candidates if c["faithfulness"] == 1]
    runs = sorted({c["run"] for c in full})
    types = sorted({c["type"] for c in full})
    turn = 0
    while len(chosen) < n and any(c["id"] not in used for c in full):
        run, type_ = runs[turn % len(runs)], types[(turn // len(runs)) % len(types)]
        pick = next((c for c in sorted(full, key=lambda c: c["id"])
                     if c["run"] == run and c["type"] == type_ and c["id"] not in used), None)
        if pick:
            take(pick)
        turn += 1
        if turn > 10 * len(runs) * len(types):          # nothing left that fits: any order
            for c in sorted(full, key=lambda c: (c["id"], c["run"])):
                take(c)
            break
    return chosen
