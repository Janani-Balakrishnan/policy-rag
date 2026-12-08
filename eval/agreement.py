"""
Judge vs human agreement on eval/human_labels.jsonl.

The human labels faithfulness as true/false (is every claim backed by the sources?). The judge
gives a fraction of supported claims, or None when the answer has no checkable claims. To compare:
    judge 1.0        -> faithful
    judge below 1.0  -> not faithful (at least one claim unsupported)
    judge None       -> no verdict; that row is left out of the faithfulness count and listed
Relevancy is 1-5 on both sides: counted as exact matches and as within one point.
"""

from typing import Dict, List, Optional


def validate(rows: List[Dict], expected: int = 10) -> List[str]:
    """Problems with the filled-in labels file; an empty list means it is usable."""
    problems = []
    if len(rows) != expected:
        problems.append(f"{len(rows)} rows, expected {expected}")
    seen = set()
    for r in rows:
        label = r.get("label_id", "?")
        if label in seen:
            problems.append(f"{label}: duplicate label_id")
        seen.add(label)
        if not isinstance(r.get("faithful"), bool):
            problems.append(f"{label}: faithful must be true or false, got {r.get('faithful')!r}")
        rel = r.get("relevancy")
        # bool is a subclass of int in Python, so exclude it explicitly
        if isinstance(rel, bool) or not isinstance(rel, int) or not 1 <= rel <= 5:
            problems.append(f"{label}: relevancy must be an integer 1-5, got {rel!r}")
    return problems


def judge_faithful(score: Optional[float]) -> Optional[bool]:
    return None if score is None else score >= 1.0


def compare(rows: List[Dict], keys: Dict[str, Dict]) -> Dict:
    """rows: the human labels; keys: label_id -> judge scores (human_label_keys.json)."""
    faith_agree = faith_total = rel_exact = rel_within1 = 0
    no_verdict, disagreements = [], []
    for r in rows:
        k = keys[r["label_id"]]
        judge_f = judge_faithful(k["judge_faithfulness"])
        diff = []
        if judge_f is None:
            no_verdict.append(r["label_id"])
        else:
            faith_total += 1
            if judge_f == r["faithful"]:
                faith_agree += 1
            else:
                diff.append("faithfulness")
        gap = abs(k["judge_relevancy"] - r["relevancy"])
        rel_exact += gap == 0
        rel_within1 += gap <= 1
        if gap:
            diff.append("relevancy")
        if diff:
            disagreements.append({
                "label_id": r["label_id"], "question_id": r["question_id"], "run": k["run"],
                "on": diff,
                "judge_faithfulness": k["judge_faithfulness"], "human_faithful": r["faithful"],
                "judge_relevancy": k["judge_relevancy"], "human_relevancy": r["relevancy"],
                "notes": r.get("notes", "")})
    return {"n": len(rows),
            "faithfulness_agree": faith_agree, "faithfulness_compared": faith_total,
            "faithfulness_no_verdict": no_verdict,
            "relevancy_exact": rel_exact, "relevancy_within_1": rel_within1,
            "disagreements": disagreements}
