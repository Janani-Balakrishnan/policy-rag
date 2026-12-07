"""Per-model embedding rules: prefixes for gemini-embedding-2, task_type for gemini-embedding-001."""

import zlib

import numpy as np
import pytest

from app import embedding_rules
from app.embedding_rules import rules_for


def test_gemini_embedding_2_prefixes_chunks_with_the_filename():
    rules = rules_for("gemini-embedding-2")
    assert rules.document("Nexora_Leave_Policy.pdf", "Employees get 24 days.") == \
        "title: Nexora_Leave_Policy.pdf | text: Employees get 24 days."
    assert rules.send_task_type is False


def test_gemini_embedding_2_prefixes_questions_as_search_queries():
    assert rules_for("gemini-embedding-2").query("How many leave days?") == \
        "task: search result | query: How many leave days?"


def test_gemini_embedding_001_sends_text_unchanged_and_uses_task_type():
    rules = rules_for("gemini-embedding-001")
    assert rules.document("leave.pdf", "Employees get 24 days.") == "Employees get 24 days."
    assert rules.query("How many leave days?") == "How many leave days?"
    assert rules.send_task_type is True


def test_unknown_model_fails_with_a_clear_message():
    with pytest.raises(ValueError, match=r"'made-up-model' has no embedding rules.*"
                                         r"gemini-embedding-001.*gemini-embedding-2"):
        rules_for("made-up-model")


def test_current_follows_the_configured_model(monkeypatch):
    monkeypatch.setattr(embedding_rules, "EMBED_MODEL", "gemini-embedding-001")
    assert embedding_rules.current() is rules_for("gemini-embedding-001")


def test_braces_in_document_text_are_kept_as_is():
    """str.format only fills the template's own placeholders, never ones inside the text."""
    assert rules_for("gemini-embedding-2").query("what is {salary}?") == \
        "task: search result | query: what is {salary}?"


def fake_embed(text: str) -> np.ndarray:
    """Deterministic stand-in for a model: the vector depends on the exact text sent."""
    rng = np.random.default_rng(zlib.crc32(text.encode()))
    v = rng.normal(size=16)
    return v / np.linalg.norm(v)


def test_query_and_document_of_the_same_text_now_get_different_vectors():
    """gemini-embedding-2 ignores task_type, so before the prefixes a question and an identical
    chunk produced the same vector. The prefixes make the model see two different inputs."""
    text = "annual leave carry forward"
    rules = rules_for("gemini-embedding-2")
    as_query = fake_embed(rules.query(text))
    as_document = fake_embed(rules.document("leave.pdf", text))
    assert not np.allclose(as_query, as_document)

    # Without prefixes (gemini-embedding-001 rules) the text alone can't tell them apart;
    # that model relies on task_type in the request instead.
    plain = rules_for("gemini-embedding-001")
    assert np.allclose(fake_embed(plain.query(text)), fake_embed(plain.document("leave.pdf", text)))
