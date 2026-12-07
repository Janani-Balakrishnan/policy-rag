"""
PII redaction with Microsoft Presidio, run BEFORE chunking and embedding.

    text --normalise whitespace--> Presidio analyzer (spaCy NER + pattern recognizers)
         --drop allow-listed hits--> Presidio anonymizer (replace with <ENTITY_TYPE>)

Only the redacted text and per-type counts leave this module. Matched values are never
logged or returned.

Loading spaCy's en_core_web_lg takes seconds and ~1 GB RAM, so the analyzer is built
once per process (get_analyzer) and shared by every request and CLI run.
"""

import json
import logging
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from presidio_analyzer import (AnalyzerEngine, EntityRecognizer, Pattern, PatternRecognizer,
                               RecognizerResult)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# Presidio logs the text around each match at DEBUG level, i.e. raw PII. Pin its loggers to
# WARNING so no logging configuration (e.g. a global DEBUG switch) can ever emit that.
for _name in ("presidio-analyzer", "presidio-anonymizer"):
    logging.getLogger(_name).setLevel(logging.WARNING)

SPACY_MODEL = "en_core_web_lg"
ALLOWLIST_PATH = Path(__file__).with_name("pii_allowlist.json")

# What we redact. Anything else Presidio can detect (dates, locations, URLs...) is left alone.
ENTITIES = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "PAN", "AADHAAR", "PASSPORT",
            "BANK_ACCOUNT", "ADDRESS", "DATE_OF_BIRTH"]

# spaCy labels that Presidio has no entity for (amounts, numbers, laws, products...). None of
# them is PII we redact; without this list Presidio logs a "not mapped" WARNING for every one.
SPACY_LABELS_TO_IGNORE = ["CARDINAL", "EVENT", "FAC", "LANGUAGE", "LAW", "MONEY", "ORDINAL",
                          "PERCENT", "PRODUCT", "QUANTITY", "WORK_OF_ART"]

# Below this, a detection is ignored. Weak patterns (passport, bank account) start low and
# only pass when Presidio's context enhancer finds a word like "passport" nearby (+0.35).
SCORE_THRESHOLD = 0.4


# ---------------------------------------------------------------- custom recognizers
def _custom_recognizers() -> List[EntityRecognizer]:
    pan = PatternRecognizer(
        supported_entity="PAN",
        # 5 letters, 4 digits, 1 letter, e.g. ABCPK1234F. The format alone is distinctive.
        patterns=[Pattern("pan", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", 0.8)],
        context=["pan", "permanent account"],
    )
    aadhaar = PatternRecognizer(
        supported_entity="AADHAAR",
        # 12 digits, optionally in groups of 4. Real Aadhaar numbers never start with 0 or 1,
        # which keeps e.g. a 12-digit bank account number like 001234567890 out of this type.
        # No checksum check on purpose: the fictional test numbers wouldn't pass one.
        patterns=[Pattern("aadhaar", r"\b[2-9][0-9]{3} ?[0-9]{4} ?[0-9]{4}\b", 0.5)],
        context=["aadhaar", "uid", "uidai"],
    )
    passport = PatternRecognizer(
        supported_entity="PASSPORT",
        # Indian passport: 1 letter + 7 digits. Too generic alone, so it needs context.
        patterns=[Pattern("in_passport", r"\b[A-Z][0-9]{7}\b", 0.1)],
        context=["passport"],
    )
    bank = PatternRecognizer(
        supported_entity="BANK_ACCOUNT",
        # 9-18 digits is any long number; only "account"/"a/c" nearby makes it an account.
        patterns=[Pattern("bank_account", r"\b[0-9]{9,18}\b", 0.05)],
        context=["account", "a/c", "acct"],
    )
    address = PatternRecognizer(
        supported_entity="ADDRESS",
        # Indian street address: a house marker (Flat 4B / House 12 / No. 125,) ... up to 150
        # characters ... a 6-digit PIN code. Presidio has no address recognizer of its own.
        patterns=[Pattern(
            "in_street_address",
            r"\b(?:(?:Flat|House|Door|Plot)\s+[\w/-]+|No\.\s*[0-9]+[A-Za-z]?),[^@]{5,150}?\b[1-9][0-9]{5}\b",
            0.6)],
        context=["address", "residence"],
    )
    email = PatternRecognizer(
        supported_entity="EMAIL_ADDRESS",
        # Presidio's own email recognizer only accepts public domain endings (.com, .in...),
        # so addresses on reserved/internal domains like nexora.example were never detected.
        # This pattern accepts any domain; the allow-list decides which mailboxes stay.
        patterns=[Pattern("any_domain_email", r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", 0.9)],
    )
    return [pan, aadhaar, passport, bank, address, email, DateOfBirthRecognizer(),
            LabelledNameRecognizer()]


class LabelledNameRecognizer(EntityRecognizer):
    """A person's name written as a form field: "Employee Name Arjun Raman Employee ID ...".

    spaCy's NER is statistical and misses names in table rows with no sentence around them.
    After a person-specific label, take the next 1-3 capitalised words, stopping at words
    that start the next field. The bare label "Name" is NOT used: it would also catch
    "Policy Name Leave Policy" or "Bank Name Example Bank Limited".
    """
    LABEL = re.compile(
        r"\b(?:full name|employee name|spouse name|patient name|account holder|"
        r"registered nominee|dependent child|contact person|reporting manager|"
        r"relationship manager|data protection officer|signed)\s*:?\s+", re.IGNORECASE)
    # Up to 3 capitalised words separated by single spaces, ending at a word boundary.
    FOLLOWING = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}\b")
    STOP = {"Employee", "Designation", "Department", "Date", "Relationship", "Email", "Mobile",
            "Gender", "Insurance", "Health", "Sum", "Spouse", "Dependent", "Registered",
            "Nominee", "Coverage", "Bank", "Account", "Name", "Phone", "Office", "Hospital",
            "Claim", "Claims", "Patient", "Total", "Level", "Field", "Details", "Target",
            "Customer", "Website", "Address", "Cashless", "Emergency", "Support", "Toll"}

    def __init__(self):
        super().__init__(supported_entities=["PERSON"], name="LabelledNameRecognizer")

    def load(self) -> None:
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        results = []
        for label in self.LABEL.finditer(text):
            following = self.FOLLOWING.match(text, label.end())
            if not following:
                continue
            name_words = []
            for word in following.group().split(" "):
                if word in self.STOP:                   # the next field's label starts here
                    break
                name_words.append(word)
            if name_words:
                end = label.end() + len(" ".join(name_words))
                results.append(RecognizerResult("PERSON", label.end(), end, 0.7))
        return results


class DateOfBirthRecognizer(EntityRecognizer):
    """A date within WINDOW characters after a "Date of Birth" / "DOB" / "born on" label.

    Redacting every date would wipe out policy dates (effective dates, deadlines), so only
    dates that follow a birth label count. The window also covers a small table whose
    header is "Date of Birth" (e.g. a dependants list with two rows).
    """
    WINDOW = 120
    LABEL = re.compile(r"\b(?:date\s+of\s+birth|d\.?o\.?b\.?|born\s+on)\b", re.IGNORECASE)
    DATE = re.compile(
        r"\b(?:[0-9]{1,2}\s+(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+[0-9]{4}|[0-9]{1,2}[/.-][0-9]{1,2}[/.-][0-9]{2,4})\b",
        re.IGNORECASE)

    def __init__(self):
        super().__init__(supported_entities=["DATE_OF_BIRTH"], name="DateOfBirthRecognizer")

    def load(self) -> None:
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        results = []
        for label in self.LABEL.finditer(text):
            window_end = label.end() + self.WINDOW
            for date in self.DATE.finditer(text, label.end(), window_end):
                results.append(RecognizerResult("DATE_OF_BIRTH", date.start(), date.end(), 0.85))
        return results


# ---------------------------------------------------------------- allow-list
@dataclass(frozen=True)
class AllowList:
    emails: List[str] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    addresses: List[str] = field(default_factory=list)

    @property
    def entries(self) -> List[str]:
        return [*self.emails, *self.names, *self.addresses]


def load_allowlist(path: Path = ALLOWLIST_PATH) -> AllowList:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("emails", "names", "addresses"):
        if not isinstance(data.get(key), list) or not all(isinstance(x, str) for x in data[key]):
            raise ValueError(f"{path.name}: '{key}' must be a list of strings")
    # Normalise whitespace the same way the text is normalised, so entries always line up.
    return AllowList(**{k: [normalise_whitespace(x) for x in data[k]]
                        for k in ("emails", "names", "addresses")})


def _protected_spans(text: str, allow: AllowList) -> List[tuple]:
    spans = []
    for entry in allow.entries:
        for m in re.finditer(re.escape(entry), text, re.IGNORECASE):
            spans.append((m.start(), m.end()))
    return spans


def _overlaps(r: RecognizerResult, spans) -> bool:
    return any(r.start < end and start < r.end for start, end in spans)


# ---------------------------------------------------------------- engine (built once)
_lock = threading.Lock()
_analyzer: Optional[AnalyzerEngine] = None
_anonymizer: Optional[AnonymizerEngine] = None
_allowlist: Optional[AllowList] = None


def get_analyzer() -> AnalyzerEngine:
    """Build the analyzer on first use; later calls return the same object.

    The lock makes concurrent first calls wait for one load instead of loading twice.
    """
    global _analyzer, _anonymizer, _allowlist
    if _analyzer is None:
        with _lock:
            if _analyzer is None:                       # re-check: another thread may have won
                nlp = NlpEngineProvider(nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
                    # Only this key is set; Presidio keeps its defaults for the rest.
                    "ner_model_configuration": {"labels_to_ignore": SPACY_LABELS_TO_IGNORE},
                }).create_engine()
                analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
                for recognizer in _custom_recognizers():
                    analyzer.registry.add_recognizer(recognizer)
                _allowlist = load_allowlist()
                _anonymizer = AnonymizerEngine()
                _analyzer = analyzer                    # set last: "loaded" means fully ready
    return _analyzer


def is_loaded() -> bool:
    return _analyzer is not None


# ---------------------------------------------------------------- public API
def normalise_whitespace(text: str) -> str:
    """PDF extraction breaks table cells over lines; one space everywhere lets patterns match."""
    return " ".join(text.split())


@dataclass
class Redacted:
    text: str
    counts: Counter          # entity type -> number of replacements (never the values)


def redact(text: str) -> Redacted:
    analyzer = get_analyzer()
    text = normalise_whitespace(text)
    results = analyzer.analyze(text=text, language="en", entities=ENTITIES,
                               score_threshold=SCORE_THRESHOLD)
    spans = _protected_spans(text, _allowlist)
    results = [r for r in results if not _overlaps(r, spans)]
    anonymized = _anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators={e: OperatorConfig("replace", {"new_value": f"<{e}>"}) for e in ENTITIES},
    )
    # Count what was actually replaced (the anonymizer resolves overlapping detections).
    return Redacted(anonymized.text, Counter(item.entity_type for item in anonymized.items))
