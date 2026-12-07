"""
Tests run WITHOUT a Gemini key: embed() and generate() are replaced with fakes.
The fake embedding is a bag-of-words over a small vocabulary, so related text
gets high cosine similarity and unrelated text gets ~0.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as rag
from app import db

VOCAB = ["leave", "annual", "days", "sick", "salary", "laptop", "policy", "holiday", "travel"]


def fake_embed(texts, task_type):
    """Word counts over VOCAB, zero-padded to the pgvector column length."""
    rows = np.zeros((len(texts), db.EMBED_DIM), dtype=np.float32)
    for r, t in enumerate(texts):
        words = [w.strip(".,?") for w in t.lower().split()]
        rows[r, :len(VOCAB)] = [words.count(v) for v in VOCAB]
    return rows


@pytest.fixture
def client(db_url, monkeypatch):
    """API client on an empty test database. `with` runs the app's startup/shutdown."""
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    with TestClient(rag.app) as c:
        yield c


def test_chunking_overlaps():
    text = " ".join(f"w{i}" for i in range(450))
    chunks = rag.chunk_text(text, size=200, overlap=30)
    assert len(chunks) == 3
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]   # 30-word overlap
    assert chunks[-1].split()[-1] == "w449"                     # nothing lost at the end


def test_not_found_skips_llm(client, monkeypatch):
    calls = []
    monkeypatch.setattr(rag, "generate", lambda p: calls.append(p) or "should not be used")
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    r = client.post("/ask", json={"question": "What laptop do I get?"})

    assert r.json()["answer"] == rag.NOT_FOUND_MESSAGE
    assert r.json()["grounded"] is False
    assert calls == []          # LLM never called


def test_empty_store_returns_not_found(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p: pytest.fail("LLM must not be called"))
    r = client.post("/ask", json={"question": "How many leave days?"})
    assert r.json()["answer"] == rag.NOT_FOUND_MESSAGE


def test_found_answer_with_sources(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p: "You get 24 annual leave days [Source 1].")
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    r = client.post("/ask", json={"question": "How many annual leave days?"})
    body = r.json()

    assert body["grounded"] is True
    assert body["sources"] == ["leave-policy.pdf"]
    assert "24" in body["answer"]


def test_model_not_found_token_is_converted(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p: "NOT_FOUND")
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    r = client.post("/ask", json={"question": "Is annual leave paid at double salary?"})

    assert r.json()["answer"] == rag.NOT_FOUND_MESSAGE
    assert r.json()["grounded"] is False


def _overloaded():
    return rag.genai_errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


def test_reason_and_scores_on_not_found(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p: pytest.fail("LLM must not be called"))
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})
    body = client.post("/ask", json={"question": "What laptop do I get?"}).json()
    assert body["reason"] == "below_threshold"
    assert body["scores"] == [0.0]          # scores shown even when nothing passes


def test_fallback_model_used_when_main_model_overloaded(monkeypatch):
    used = []

    def fake_generate_with(model, prompt):
        used.append(model)
        if model == rag.CHAT_MODEL:
            raise _overloaded()
        return "answer from fallback"

    monkeypatch.setattr(rag, "_generate_with", fake_generate_with)
    assert rag.generate("prompt") == "answer from fallback"
    assert used == [rag.CHAT_MODEL, rag.CHAT_FALLBACK_MODEL]


def test_gemini_outage_returns_503_not_500(client, monkeypatch):
    def always_overloaded(model, prompt):
        raise _overloaded()

    monkeypatch.setattr(rag, "_generate_with", always_overloaded)
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})
    r = client.post("/ask", json={"question": "How many annual leave days?"})
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "10"
    assert r.json()["upstream_status"] == 503


def test_probes(client, monkeypatch):
    assert client.get("/healthz").status_code == 200
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.get("/readyz").status_code == 503
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert client.get("/readyz").status_code == 200


def test_readyz_fails_when_database_unreachable(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    # Point the app at a port where nothing listens (connect fails immediately).
    dead = db.make_engine("postgresql+asyncpg://u:p@127.0.0.1:1/none")
    monkeypatch.setattr(client.app.state, "sessionmaker", db.make_sessionmaker(dead))

    r = client.get("/readyz")

    assert r.status_code == 503
    assert r.json()["detail"] == "database not reachable"


def test_documents_survive_restart(db_url, monkeypatch):
    """The point of the move: a new app process still sees earlier ingests."""
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "generate", lambda p: "24 days [Source 1].")

    with TestClient(rag.app) as first:
        first.post("/ingest", json={"source": "leave-policy.pdf",
                                    "text": "Annual leave policy: employees get 24 annual leave days."})
    with TestClient(rag.app) as second:                       # fresh startup, new engine
        body = second.post("/ask", json={"question": "How many annual leave days?"}).json()

    assert body["grounded"] is True
    assert body["sources"] == ["leave-policy.pdf"]


LEAVE_V1 = "Annual leave policy: employees get 24 annual leave days."
LEAVE_V2 = "Annual leave policy: employees get 30 annual leave days."


def test_reingest_same_source_replaces_old_chunks(client, monkeypatch):
    prompts = []
    monkeypatch.setattr(rag, "generate", lambda p: prompts.append(p) or "30 days [Source 1].")

    first = client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V1}).json()
    second = client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V2}).json()
    client.post("/ask", json={"question": "How many annual leave days?"})

    assert first["chunks_replaced"] == 0
    assert second["chunks_replaced"] == 1
    assert second["total_chunks"] == 1                # not 2: the old version is gone
    assert "30 annual" in prompts[0] and "24 annual" not in prompts[0]


def test_failed_reingest_keeps_old_version(client, monkeypatch):
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V1})

    def broken_embed(texts, task_type):
        raise _overloaded()

    monkeypatch.setattr(rag, "embed", broken_embed)
    r = client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V2})
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "generate", lambda p: p)     # echo the prompt back

    assert r.status_code == 503
    answer = client.post("/ask", json={"question": "How many annual leave days?"}).json()["answer"]
    assert "24 annual" in answer                          # old chunks still there


def test_embed_requests_embed_dim_and_returns_unit_vectors(monkeypatch):
    """Fake Gemini client: checks what embed() asks for and what it does with the reply."""
    from types import SimpleNamespace
    seen = {}

    def embed_content(model, contents, config):
        seen["dims"] = config.output_dimensionality
        pad = [0.0] * (db.EMBED_DIM - 2)
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=[3.0, 4.0] + pad),      # length 5
            SimpleNamespace(values=[0.0, 0.0] + pad),      # zero vector
        ])

    fake = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    monkeypatch.setattr(rag, "_gemini", lambda: fake)

    vectors = rag.embed(["a", "b"], "RETRIEVAL_DOCUMENT")

    assert seen["dims"] == db.EMBED_DIM == 768
    assert vectors.shape == (2, 768)
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])     # 3-4-5 triangle, scaled to length 1
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)
    assert not np.isnan(vectors[1]).any()                  # zero stays zero, no divide-by-0
