"""
How each embedding model wants to be told what a text is for. The one place for these rules.

Retrieval works best when the model knows a text is a question or a document. Models say
this in different ways:

  gemini-embedding-001  the `task_type` request field (RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT);
                        the text is sent as is.
  gemini-embedding-2    ignores `task_type` (measured: identical vectors for every type, and
                        Google documents it as unsupported). The task goes INTO the text:
                          question: "task: search result | query: {question}"
                          chunk:    "title: {filename} | text: {chunk}"
                        The real filename (not "none") gives each chunk document context.

The prefixed text is only what gets embedded. Stored chunk content stays unprefixed, so
prompts and citations show the original text.

Changing the model or these templates changes every vector: re-ingest with --force and
re-calibrate RAG_MIN_RERANK_SCORE.
"""

import os
from dataclasses import dataclass

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")


@dataclass(frozen=True)
class EmbeddingRules:
    document_template: str          # placeholders: {title}, {text}
    query_template: str             # placeholder:  {text}
    send_task_type: bool            # pass task_type in the request?

    def document(self, title: str, text: str) -> str:
        return self.document_template.format(title=title, text=text)

    def query(self, text: str) -> str:
        return self.query_template.format(text=text)


RULES = {
    "gemini-embedding-2": EmbeddingRules(
        document_template="title: {title} | text: {text}",
        query_template="task: search result | query: {text}",
        send_task_type=False),
    "gemini-embedding-001": EmbeddingRules(
        document_template="{text}",
        query_template="{text}",
        send_task_type=True),
}


def rules_for(model: str) -> EmbeddingRules:
    """The rules for `model`. An unknown model is an error, never a silent default:
    guessing wrong would quietly degrade every search."""
    try:
        return RULES[model]
    except KeyError:
        raise ValueError(f"EMBED_MODEL={model!r} has no embedding rules. Known models: "
                         f"{sorted(RULES)}. Add it to RULES in app/embedding_rules.py.") from None


def current() -> EmbeddingRules:
    """The rules for the configured EMBED_MODEL (read at call time, so tests can patch it)."""
    return rules_for(EMBED_MODEL)
