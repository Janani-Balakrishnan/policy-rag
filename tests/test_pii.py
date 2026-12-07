"""PII redaction tests: real Presidio + spaCy (the thing under test), no Gemini, no database.

All values are fictional, taken from or styled after the sample onboarding form.
"""

import json
import logging

import pytest

from app import pii


@pytest.fixture(scope="module", autouse=True)
def analyzer():
    return pii.get_analyzer()          # loads en_core_web_lg once for this module


def redact(text):
    return pii.redact(text)


@pytest.mark.parametrize("text, secret, placeholder", [
    ("PAN ABCPK1234F", "ABCPK1234F", "<PAN>"),
    ("Aadhaar Number 2345 6789 0123", "2345 6789 0123", "<AADHAAR>"),
    ("Aadhaar Number 234567890123", "234567890123", "<AADHAAR>"),
    ("Passport Number Z1234567", "Z1234567", "<PASSPORT>"),
    ("Account Number 001234567890 IFSC EXMP0001234", "001234567890", "<BANK_ACCOUNT>"),
    ("Mobile Number +91 98765 43210", "98765 43210", "<PHONE_NUMBER>"),
    ("Personal Email ravi.kumar.s@example.com", "ravi.kumar.s@example.com", "<EMAIL_ADDRESS>"),
    ("Date of Birth 14 March 1994 Gender Male", "14 March 1994", "<DATE_OF_BIRTH>"),
])
def test_each_entity_is_replaced_with_typed_placeholder(text, secret, placeholder):
    out = redact(text)
    assert secret not in out.text
    assert placeholder in out.text


def test_person_names_are_redacted():
    out = redact("I, Ravi Kumar Shanmugam, confirm that the information above is true.")
    assert "Ravi" not in out.text and "Shanmugam" not in out.text
    assert "<PERSON>" in out.text


def test_name_in_a_form_field_is_redacted_and_next_field_kept():
    """spaCy alone misses this table row (found in the Insurance policy, p.8)."""
    out = redact("Field Sample information Employee Name Arjun Raman Employee ID NTPL-EMP-1045 "
                 "Designation Senior Software Engineer")
    assert "Arjun" not in out.text and "Raman" not in out.text
    assert "Employee Name <PERSON> Employee ID NTPL-EMP-1045" in out.text


@pytest.mark.parametrize("text", [
    "Policy Name Leave Policy Policy Reference Number NTPL/HR/LV/2026/002",
    "Bank Name Example Bank Limited Account Number",
    "Level Contact person Email Target response time",
])
def test_labelled_name_recognizer_ignores_non_person_fields(text):
    from app.pii import LabelledNameRecognizer
    assert LabelledNameRecognizer().analyze(text, ["PERSON"]) == []


def test_street_address_is_redacted_but_city_words_elsewhere_stay():
    out = redact("Current Address Flat 4B, Lotus Residency, 12 Gandhi Road, "
                 "Tiruchirappalli, Tamil Nadu 620001 PAN ABCPK1234F. "
                 "Work Location Chennai (Hybrid, 3 days in office)")
    assert "Lotus Residency" not in out.text and "620001" not in out.text
    assert "<ADDRESS>" in out.text
    assert "Work Location Chennai" in out.text          # business info may remain


def test_twelve_digits_starting_with_zero_are_not_called_aadhaar():
    out = redact("Account Number 001234567890")
    assert "<AADHAAR>" not in out.text
    assert "<BANK_ACCOUNT>" in out.text


def test_long_number_without_account_context_is_kept():
    out = redact("Group Health Insurance Policy reference 123456789 applies.")
    assert "123456789" in out.text


def test_policy_dates_without_birth_label_are_kept():
    out = redact("Effective Date 01 January 2027. Leave year runs to 31 December.")
    assert "01 January 2027" in out.text


def test_dependants_table_dates_under_date_of_birth_header_are_redacted():
    out = redact("Name Relationship Date of Birth Lakshmi Ravi Spouse 22 August 1996 "
                 "Anika Ravi Daughter 05 June 2022")
    assert "22 August 1996" not in out.text and "05 June 2022" not in out.text


def test_allowlisted_escalation_contacts_survive():
    out = redact("Level 3 Meera Krishnan – HR Manager hrmanager@nexora.example 3 working days")
    assert "Meera Krishnan" in out.text
    assert "hrmanager@nexora.example" in out.text


def test_personal_email_on_company_domain_is_still_redacted():
    out = redact("Employee Email arjun.raman@nexora.example")
    assert "arjun.raman@nexora.example" not in out.text


@pytest.mark.parametrize("text, value", [
    ("Contact hrmanager@nexora.example", "hrmanager@nexora.example"),
    ("Level 3 Meera Krishnan – HR Manager", "Meera Krishnan"),
    ("Registered Office: No. 125, Orion Business Park, Rajiv Gandhi Salai, Perungudi, "
     "Chennai, Tamil Nadu – 600096, India.", "Orion Business Park"),
])
def test_allowlisted_values_are_detected_when_allowlist_is_empty(monkeypatch, text, value):
    """Guards the allow-list tests: they only mean something if the value IS detected."""
    monkeypatch.setattr(pii, "_allowlist", pii.AllowList())
    assert value not in redact(text).text


def test_name_not_on_allowlist_is_redacted_next_to_one_that_is():
    out = redact("Prepared By Meera Krishnan. Reviewed By – Finance Head Suresh Iyer.")
    assert "Meera Krishnan" in out.text
    assert "Suresh Iyer" not in out.text


def test_allowlisted_business_address_survives():
    out = redact("Registered Office: No. 125, Orion Business Park, Rajiv Gandhi Salai, "
                 "Perungudi, Chennai, Tamil Nadu – 600096, India.")
    assert "Orion Business Park" in out.text and "600096" in out.text


def test_counts_are_per_type_and_contain_no_values():
    out = redact("PAN ABCPK1234F and PAN ABCDE5678G, Mobile Number +91 98765 43210")
    assert out.counts["PAN"] == 2
    assert out.counts["PHONE_NUMBER"] == 1
    assert all(isinstance(k, str) and isinstance(v, int) for k, v in out.counts.items())
    assert "ABCPK1234F" not in repr(out.counts)


def test_line_breaks_from_pdf_tables_do_not_hide_pii():
    out = redact("Current Address Flat 4B, Lotus Residency, 12 Gandhi\nRoad, Tiruchirappalli, "
                 "Tamil Nadu\n620001")
    assert "620001" not in out.text


def test_allowlist_is_loaded_from_config(tmp_path):
    path = tmp_path / "allow.json"
    path.write_text(json.dumps({"emails": ["a@x.example"], "names": ["A  B"], "addresses": []}))
    allow = pii.load_allowlist(path)
    assert allow.names == ["A B"]                     # whitespace normalised like the text


def test_malformed_allowlist_fails_loudly(tmp_path):
    path = tmp_path / "allow.json"
    path.write_text(json.dumps({"emails": "not-a-list", "names": [], "addresses": []}))
    with pytest.raises(ValueError, match="emails"):
        pii.load_allowlist(path)


def test_analyzer_is_built_once():
    assert pii.get_analyzer() is pii.get_analyzer()
    assert pii.is_loaded()


# ---------------------------------------------------------------- spaCy label noise
def test_every_spacy_label_is_mapped_or_ignored():
    """A new model version with a new label should fail here, not flood the logs."""
    from presidio_analyzer.nlp_engine.ner_model_configuration import (
        MODEL_TO_PRESIDIO_ENTITY_MAPPING)
    labels = set(pii.get_analyzer().nlp_engine.nlp["en"].get_pipe("ner").labels)
    assert labels - set(MODEL_TO_PRESIDIO_ENTITY_MAPPING) - set(pii.SPACY_LABELS_TO_IGNORE) == set()


def test_unmapped_label_warnings_are_gone(caplog):
    caplog.set_level(logging.WARNING)
    # CARDINAL ("24", "three"), MONEY, PERCENT and LAW all occur in this sentence.
    pii.redact("Employees get 24 days and three bonuses of Rs 5,000, about 10 percent, "
               "under the Payment of Gratuity Act, 1972.")
    assert not [r for r in caplog.records if "is not mapped" in r.getMessage()]


def test_presidio_loggers_stay_pinned_to_warning():
    for name in ("presidio-analyzer", "presidio-anonymizer"):
        assert logging.getLogger(name).level == logging.WARNING
