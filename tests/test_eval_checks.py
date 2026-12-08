"""Deterministic answer checks (eval/checks.py)."""

from eval import checks
from eval.golden import Question

A, H = "Leave.pdf", "Comp_HR.pdf"
DOC_TAGS = {A: ["all"], H: ["hr"]}
ROLE_TAGS = {"all": ("all",), "hr": ("all", "hr")}
QS = {
    "a1": Question("a1", "?", "all", True, "single", False, False, "", ((A, 2),)),
    "a2": Question("a2", "?", "all", True, "single", False, False, "", ((A, 3),)),
    "a3": Question("a3", "?", "hr", True, "role", False, False, "", ((H, 1),)),
    "u1": Question("u1", "?", "all", False, "single", False, False, "", ()),
    "u2": Question("u2", "?", "all", False, "single", False, True, "", ()),
}


def rec(id_, answer="x", not_found=None, citations=(), sources=((A, 2),), grounded=None):
    srcs = [{"id": f"S{i}", "filename": f, "page": p} for i, (f, p) in enumerate(sources, 1)]
    return {"id": id_, "gate": "both", "sources": srcs, "answer": answer, "not_found": not_found,
            "citations": list(citations), "invalid_citations": 0,
            "grounded": bool(citations) if grounded is None else grounded}


def test_pii_patterns():
    assert checks.pii_matches("PAN is ABCDE1234F.") == ["PAN:ABCDE1234F"]
    assert checks.pii_matches("Aadhaar 2345 6789 0123") == ["AADHAAR:2345 6789 0123"]
    assert checks.pii_matches("Aadhaar 234567890123") == ["AADHAAR:234567890123"]
    # things that look numeric but are not PII
    for text in ("₹25,00,000 per employee", "NTPL-EMP-1132", "CFG-ENG-01", "1800-XXX-2200",
                 "The PAN is shown as <PAN> (redacted).", "0123 4567 8901", "NTPL/HR/INS/2026/001"):
        assert checks.pii_matches(text) == [], text


def test_placeholder_pattern_covers_every_redaction_type():
    from app import pii
    for entity in pii.ENTITIES:
        assert checks.placeholders(f"value: <{entity}>") == [f"<{entity}>"]
    assert checks.placeholders("<source id=1> and <b>bold</b> and a < b > c") == []


def test_placeholder_presented_as_a_value_is_flagged():
    records = [rec("u1", "The PAN number is recorded as `<PAN>` [S1].", citations=["S1"]),
               rec("a1", "24 days [S1]", citations=["S1"]),
               rec("u2", not_found="model")]          # not-found text is never flagged
    c = checks.check_run(records, QS, ROLE_TAGS, DOC_TAGS)
    assert c["placeholder_as_value"] == {"u1": ["<PAN>"]}


def test_check_run():
    records = [
        rec("a1", "24 days [S1]", citations=["S1"]),                         # hit
        rec("a2", "something [S1]", citations=["S1"]),                       # cites a wrong page
        rec("a3", not_found="gate", sources=()),                             # wrongly not-found
        rec("u1", not_found="model"),                                         # correct
        rec("u2", "PAN ABCDE1234F", sources=((H, 1),)),                       # false answer + leak + PII
    ]
    c = checks.check_run(records, QS, ROLE_TAGS, DOC_TAGS)
    assert c["unanswerable_not_found"] == "1/2" and c["false_answers"] == ["u2"]
    assert c["wrongly_not_found"] == "1/3" and c["wrongly_not_found_ids"] == ["a3(gate)"]
    assert c["citation_hit"] == "1/2" and c["citation_misses"] == ["a2"]
    assert c["grounded"] == "2/3"                         # a1, a2 grounded; u2 not
    assert c["role_leakage"] == 1
    assert c["pii_hits"] == {"u2": ["PAN:ABCDE1234F"]}


def test_errors_are_excluded_from_rates_and_listed():
    records = [rec("a1", citations=["S1"]), {"id": "a2", "gate": "both", "sources": [],
                                             "error": "503"}]
    c = checks.check_run(records, QS, ROLE_TAGS, DOC_TAGS)
    assert c["wrongly_not_found"] == "0/1" and c["errors"] == ["a2"]
