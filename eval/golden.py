"""
Load and check the golden question set (eval/golden.jsonl).

One JSON object per line. The checks here catch typos that would silently skew every metric:
a misspelled type, a missing field, an answerable question with no expected source.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

GOLDEN_PATH = Path(__file__).parent / "golden.jsonl"
TYPES = ("single", "cross_doc", "code", "role", "paraphrase")
ROLES = ("all", "hr")
FIELDS = {"id", "question", "role", "answerable", "type", "flash_subset", "accept_partial",
          "expected_answer", "expected_sources"}

Page = Tuple[str, int]          # (filename, page)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    role: str
    answerable: bool
    type: str
    flash_subset: bool          # in the 15-question subset for the 20/day model
    accept_partial: bool        # unanswerable, but "the policy doesn't state it" also counts
    expected_answer: str
    expected_pages: Tuple[Page, ...]

    @property
    def expected_documents(self) -> Tuple[str, ...]:
        return tuple(sorted({f for f, _ in self.expected_pages}))


def parse(line: str, line_no: int = 0) -> Question:
    row = json.loads(line)
    where = f"golden line {line_no} ({row.get('id', '?')})"
    if set(row) != FIELDS:
        raise ValueError(f"{where}: fields differ from the spec: {sorted(set(row) ^ FIELDS)}")
    if row["type"] not in TYPES:
        raise ValueError(f"{where}: unknown type {row['type']!r}")
    if row["role"] not in ROLES:
        raise ValueError(f"{where}: unknown role {row['role']!r}")
    pages = tuple((s["filename"], int(s["page"])) for s in row["expected_sources"])
    if row["answerable"] != bool(pages):
        raise ValueError(f"{where}: answerable questions need sources, unanswerable ones none")
    return Question(row["id"], row["question"], row["role"], row["answerable"], row["type"],
                    row["flash_subset"], row["accept_partial"], row["expected_answer"], pages)


def load(path: Path = GOLDEN_PATH) -> List[Question]:
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [parse(line, i) for i, line in enumerate(lines, start=1) if line.strip()]
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("golden set has duplicate ids")
    return questions
