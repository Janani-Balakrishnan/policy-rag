"""
Tests run WITHOUT a Gemini key: embed() and generate() are replaced with fakes.
The fake embedding is a bag-of-words over a small vocabulary, so related text
gets high cosine similarity and unrelated text gets ~0.
"""

import re
import threading
import time

import httpx2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as rag
from app import db, embedding_rules

VOCAB = ["leave", "annual", "days", "sick", "salary", "laptop", "policy", "holiday", "travel"]


def fake_embed(texts, task_type, budget=None):
    """Word counts over VOCAB, zero-padded to the pgvector column length."""
    rows = np.zeros((len(texts), db.EMBED_DIM), dtype=np.float32)
    for r, t in enumerate(texts):
        words = [w.strip(".,?") for w in t.lower().split()]
        rows[r, :len(VOCAB)] = [words.count(v) for v in VOCAB]
    return rows


def _words(text):
    return {w.strip(".,?:") for w in text.lower().split()}


def fake_rerank(question, texts):
    """Fake cross-encoder: +1 per VOCAB word shared with the question, minus 0.5.
    No shared topic word -> -0.5, below the default threshold of 0.0."""
    topic = _words(question) & set(VOCAB)
    return [len(topic & _words(t)) - 0.5 for t in texts]


@pytest.fixture
def client(db_url, monkeypatch):
    """API client on an empty test database. `with` runs the app's startup/shutdown.
    Gemini and the cross-encoder are faked; the real reranker is covered by test_rerank.py."""
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "rerank_scores", fake_rerank)
    monkeypatch.setattr(rag.rerank, "get_reranker", lambda: None)
    monkeypatch.setattr(rag.rerank, "is_loaded", lambda: True)
    with TestClient(rag.app) as c:
        yield c


def test_not_found_skips_llm(client, monkeypatch):
    calls = []
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: calls.append(p) or "should not be used")
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    r = client.post("/ask", json={"question": "What laptop do I get?"})

    assert r.json()["answer"] == rag.NOT_FOUND_MESSAGE
    assert r.json()["grounded"] is False
    assert calls == []          # LLM never called


def test_empty_store_returns_not_found(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: pytest.fail("LLM must not be called"))
    r = client.post("/ask", json={"question": "How many leave days?"})
    assert r.json()["answer"] == rag.NOT_FOUND_MESSAGE


def test_found_answer_with_sources(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: "You get 24 annual leave days [Source 1].")
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    r = client.post("/ask", json={"question": "How many annual leave days?"})
    body = r.json()

    assert body["grounded"] is True
    assert body["sources"] == ["leave-policy.pdf p.1"]
    assert "24" in body["answer"]


def test_model_not_found_token_is_converted(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: "NOT_FOUND")
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    r = client.post("/ask", json={"question": "Is annual leave paid at double salary?"})

    assert r.json()["answer"] == rag.NOT_FOUND_MESSAGE
    assert r.json()["grounded"] is False


def _overloaded():
    return rag.genai_errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


def test_reason_and_scores_on_not_found(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: pytest.fail("LLM must not be called"))
    client.post("/ingest", json={"source": "leave-policy.pdf",
                                 "text": "Annual leave policy: employees get 24 annual leave days."})
    body = client.post("/ask", json={"question": "What laptop do I get?"}).json()
    assert body["reason"] == "below_threshold"
    # The leave chunk IS a candidate (keyword match on "get"), but its rerank score is
    # below the threshold. Scores are shown even when nothing passes.
    assert body["scores"] == [-0.5]


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    """Retries wait 0 s in these tests (the backoff itself is tested in test_gemini_retry.py)."""
    monkeypatch.setattr(rag.gemini_retry, "BACKOFF_BASE_S", 0)


def _ask_log(caplog):
    (record,) = [r for r in caplog.records if r.name == "policy_rag.ask"]
    return record.getMessage()


def test_llm_503_then_success_is_one_retry_and_is_logged(client, monkeypatch, caplog):
    script = [_overloaded(), "24 days [Source 1]."]
    used = []

    def flaky(model, prompt, timeout_s):
        used.append(model)
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(rag, "_generate_with", flaky)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")

    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert r.status_code == 200 and r.json()["grounded"] is True
    assert used == [rag.CHAT_MODEL, rag.CHAT_MODEL]
    assert re.search(r"llm_calls=main:503:\d+ms,retry:200:\d+ms", _ask_log(caplog))


def test_llm_400_is_not_retried_and_has_no_retry_after(client, monkeypatch):
    used = []

    def bad_request(model, prompt, timeout_s):
        used.append(model)
        raise rag.genai_errors.ClientError(
            400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})

    monkeypatch.setattr(rag, "_generate_with", bad_request)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})

    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert r.status_code == 503
    assert "Retry-After" not in r.headers
    assert used == [rag.CHAT_MODEL]


def test_all_attempts_fail_gives_503_busy_with_retry_after(client, monkeypatch, caplog):
    used = []

    def always_overloaded(model, prompt, timeout_s):
        used.append(model)
        raise _overloaded()

    monkeypatch.setattr(rag, "_generate_with", always_overloaded)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")

    start = time.monotonic()
    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert time.monotonic() - start < rag.gemini_retry.ASK_DEADLINE_S
    assert r.status_code == 503
    assert r.headers["Retry-After"] == str(rag.gemini_retry.RETRY_AFTER_S)
    assert r.json() == {"detail": "The model is busy, please try again"}   # no trace, no details
    assert used == [rag.CHAT_MODEL, rag.CHAT_MODEL, rag.CHAT_FALLBACK_MODEL]
    assert re.search(r"llm_calls=main:503:\d+ms,retry:503:\d+ms,fallback:503:\d+ms",
                     _ask_log(caplog))


def test_hanging_llm_times_out_on_every_attempt_then_503(client, monkeypatch, caplog):
    """A fake that behaves like the SDK with a timeout: hangs until the timeout, then raises.
    (test_gemini_retry.py proves the real SDK enforces the timeout we pass.)"""
    timeouts = []

    def hangs(model, prompt, timeout_s):
        timeouts.append(timeout_s)
        time.sleep(timeout_s)
        raise httpx2.ReadTimeout("no response")

    monkeypatch.setattr(rag, "_generate_with", hangs)
    monkeypatch.setattr(rag.gemini_retry, "LLM_TIMEOUT_S", 0.3)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")

    start = time.monotonic()
    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert time.monotonic() - start < 2               # 3 x 0.3 s, not forever
    assert r.status_code == 503 and r.headers["Retry-After"]
    assert timeouts == [0.3, 0.3, 0.3]
    assert "llm_calls=main:timeout" in _ask_log(caplog)


def test_ask_deadline_caps_everything_even_a_call_that_ignores_its_timeout(
        client, monkeypatch, caplog):
    release = threading.Event()

    def stuck(model, prompt, timeout_s):
        release.wait(10)                   # ignores its timeout: only the deadline can help
        return "too late"

    monkeypatch.setattr(rag, "_generate_with", stuck)
    monkeypatch.setattr(rag.gemini_retry, "ASK_DEADLINE_S", 3.0)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")
    try:
        start = time.monotonic()
        r = client.post("/ask", json={"question": "How many annual leave days?"})
        elapsed = time.monotonic() - start
    finally:
        release.set()                      # let the worker thread finish

    assert 2.9 < elapsed < 4
    assert r.status_code == 503
    assert r.headers["Retry-After"] == str(rag.gemini_retry.RETRY_AFTER_S)
    assert "llm_calls=main:cut:" in _ask_log(caplog)     # the attempt in flight is logged


def test_retries_and_fallback_never_run_past_the_deadline(client, monkeypatch):
    timeouts = []

    def hangs(model, prompt, timeout_s):
        timeouts.append(timeout_s)
        time.sleep(timeout_s)
        raise httpx2.ReadTimeout("no response")

    monkeypatch.setattr(rag, "_generate_with", hangs)
    monkeypatch.setattr(rag.gemini_retry, "ASK_DEADLINE_S", 2.0)     # less than one 30 s timeout
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})

    start = time.monotonic()
    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert time.monotonic() - start < 2.5
    assert r.status_code == 503
    assert len(timeouts) == 1                           # no time left to retry
    assert timeouts[0] <= 2.0 - rag.gemini_retry.DEADLINE_MARGIN_S    # cut to the time left


def test_embedding_503_then_success_is_retried_and_logged(client, monkeypatch, caplog):
    failures = [_overloaded()]

    def flaky_embed(texts, task_type, budget=None):
        return rag.gemini_retry.call_with_retry(
            lambda model, timeout_s: _raise_or(failures, fake_embed(texts, task_type)),
            stage="embed", model="fake-embed", fallback_model=None,
            timeout_s=rag.gemini_retry.EMBED_TIMEOUT_S, budget=budget or rag.Budget())

    monkeypatch.setattr(rag, "generate", lambda p, budget=None: "24 days [Source 1].")
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    monkeypatch.setattr(rag, "embed", flaky_embed)
    caplog.set_level("INFO", logger="policy_rag.ask")

    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert r.status_code == 200
    assert re.search(r"embed_calls=main:503:\d+ms,retry:200:\d+ms", _ask_log(caplog))


def _raise_or(failures, value):
    if failures:
        raise failures.pop(0)
    return value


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
    client.app.state.sessionmaker = db.make_sessionmaker(dead)

    r = client.get("/readyz")

    assert r.status_code == 503
    assert r.json()["detail"] == "database not reachable"


def test_documents_survive_restart(db_url, monkeypatch):
    """The point of the move: a new app process still sees earlier ingests."""
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "rerank_scores", fake_rerank)
    monkeypatch.setattr(rag.rerank, "get_reranker", lambda: None)
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: "24 days [Source 1].")

    with TestClient(rag.app) as first:
        first.post("/ingest", json={"source": "leave-policy.pdf",
                                    "text": "Annual leave policy: employees get 24 annual leave days."})
    with TestClient(rag.app) as second:                       # fresh startup, new engine
        body = second.post("/ask", json={"question": "How many annual leave days?"}).json()

    assert body["grounded"] is True
    assert body["sources"] == ["leave-policy.pdf p.1"]


LEAVE_V1 = "Annual leave policy: employees get 24 annual leave days."
LEAVE_V2 = "Annual leave policy: employees get 30 annual leave days."


def test_reingest_same_source_replaces_old_chunks(client, monkeypatch):
    prompts = []
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: prompts.append(p) or "30 days [Source 1].")

    first = client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V1}).json()
    second = client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V2}).json()
    client.post("/ask", json={"question": "How many annual leave days?"})

    assert first["status"] == "ingested"
    assert second["status"] == "replaced"
    assert second["total_chunks"] == 1                # not 2: the old version is gone
    assert "30 annual" in prompts[0] and "24 annual" not in prompts[0]


def test_failed_reingest_keeps_old_version(client, monkeypatch):
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V1})

    def broken_embed(texts, task_type, budget=None):
        raise _overloaded()

    monkeypatch.setattr(rag, "embed", broken_embed)
    r = client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE_V2})
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: p)     # echo the prompt back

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


# ---------------------------------------------------------------- Step 2: redaction + roles
from app import pii
from tests.conftest import run_with_session


def stored_contents(db_url):
    async def read(s):
        return list(await s.scalars(db.select(db.Chunk.content)))
    return run_with_session(db_url, read)


def test_ingest_endpoint_redacts_pii_before_storing(client, db_url):
    r = client.post("/ingest", json={
        "source": "note.txt",
        "text": "Leave policy note. PAN ABCPK1234F, Mobile Number +91 98765 43210."})

    assert r.status_code == 200
    assert r.json()["redactions"] == {"PAN": 1, "PHONE_NUMBER": 1}
    stored = " ".join(stored_contents(db_url))
    assert "ABCPK1234F" not in stored and "98765" not in stored
    assert "<PAN>" in stored and "<PHONE_NUMBER>" in stored


def test_same_text_twice_is_skipped(client):
    body = {"source": "leave-policy.pdf", "text": LEAVE_V1}
    assert client.post("/ingest", json=body).json()["status"] == "ingested"
    second = client.post("/ingest", json=body).json()
    assert second["status"] == "skipped"
    assert second["total_chunks"] == 1


def test_empty_allowed_roles_is_rejected(client):
    r = client.post("/ingest", json={"source": "a.txt", "text": "x", "allowed_roles": []})
    assert r.status_code == 422


def test_ask_never_returns_hr_only_documents(client, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: pytest.fail("LLM must not see HR chunks"))
    client.post("/ingest", json={"source": "salaries.pdf", "allowed_roles": ["hr"],
                                 "text": "Annual leave policy: employees get 24 annual leave days."})

    body = client.post("/ask", json={"question": "How many annual leave days?"}).json()

    assert body["reason"] == "below_threshold"
    assert body["scores"] == []                        # the HR chunk was never even a candidate


def test_readyz_waits_for_pii_model_but_healthz_does_not(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(pii, "is_loaded", lambda: False)
    client.app.state.pii_loading = _pending_task()

    assert client.get("/healthz").status_code == 200
    r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["detail"] == "PII model loading"


def test_readyz_reports_failed_model_load(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(pii, "is_loaded", lambda: False)
    client.app.state.pii_loading = _failed_task()

    assert client.get("/readyz").json()["detail"] == "PII model failed to load"


# app.state is set directly above, not with monkeypatch: Starlette's State keeps attributes
# outside __dict__, so pytest's undo would DELETE them (and fail on a second patch of the same
# name). Direct assignment is safe: every `client` fixture runs a fresh startup that sets them.
class _pending_task:
    def done(self): return False


class _failed_task:
    def done(self): return True
    def exception(self): return OSError("model not installed")


# ---------------------------------------------------------------- embed() request shape
class _FakeGeminiModels:
    """Records the embed_content request and answers like Gemini does: one vector per Content."""
    def __init__(self):
        self.calls = []

    def embed_content(self, model, contents, config):
        from types import SimpleNamespace
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * (db.EMBED_DIM - 2))
                                           for _ in contents])


@pytest.fixture
def fake_gemini(monkeypatch):
    from types import SimpleNamespace
    models = _FakeGeminiModels()
    monkeypatch.setattr(rag, "_gemini", lambda: SimpleNamespace(models=models))
    return models


def test_embed_sends_one_content_per_text(fake_gemini):
    from google.genai import types
    vectors = rag.embed(["first chunk", "second chunk", "third chunk"], "RETRIEVAL_DOCUMENT")

    call = fake_gemini.calls[0]
    # A plain list of strings would be read by gemini-embedding-2 as ONE input -> ONE vector.
    assert all(isinstance(c, types.Content) for c in call["contents"])
    assert [c.parts[0].text for c in call["contents"]] == ["first chunk", "second chunk",
                                                           "third chunk"]
    assert call["config"].task_type is None          # gemini-embedding-2 ignores it
    assert call["config"].output_dimensionality == db.EMBED_DIM
    assert vectors.shape == (3, db.EMBED_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)     # normalised: (3,4) -> (.6,.8)


def test_ask_embeds_the_question_as_a_query(client, monkeypatch):
    calls = []

    def recording_embed(texts, task_type, budget=None):
        calls.append((list(texts), task_type))
        return fake_embed(texts, task_type)

    monkeypatch.setattr(rag, "embed", recording_embed)
    client.post("/ask", json={"question": "How many leave days?"})
    assert calls == [(["task: search result | query: How many leave days?"], "RETRIEVAL_QUERY")]


def test_embed_sends_task_type_only_to_models_that_use_it(fake_gemini, monkeypatch):
    monkeypatch.setattr(embedding_rules, "EMBED_MODEL", "gemini-embedding-001")
    rag.embed(["a chunk"], "RETRIEVAL_DOCUMENT")
    call = fake_gemini.calls[0]
    assert call["model"] == "gemini-embedding-001"
    assert call["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert call["contents"][0].parts[0].text == "a chunk"            # no prefix for 001


def test_ask_sends_the_plain_question_to_gemini_embedding_001(client, monkeypatch):
    calls = []
    monkeypatch.setattr(embedding_rules, "EMBED_MODEL", "gemini-embedding-001")
    monkeypatch.setattr(rag, "embed", lambda texts, task, budget=None: calls.append(list(texts))
                        or fake_embed(texts, task))
    client.post("/ask", json={"question": "How many leave days?"})
    assert calls == [["How many leave days?"]]


def test_unknown_embedding_model_stops_startup(db_url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(embedding_rules, "EMBED_MODEL", "text-embedding-made-up")
    with pytest.raises(ValueError, match="'text-embedding-made-up' has no embedding rules"):
        with TestClient(rag.app):
            pass



# ---------------------------------------------------------------- Step 3: roles, threshold, /search
LEAVE = "Annual leave policy: employees get 24 annual leave days."


def test_hr_role_header_sees_hr_documents(client, monkeypatch):
    prompts = []
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: prompts.append(p) or "24 days [Source 1].")
    client.post("/ingest", json={"source": "salaries.pdf", "allowed_roles": ["hr"], "text": LEAVE})

    body = client.post("/ask", json={"question": "How many annual leave days?"},
                       headers={"X-User-Role": "hr"}).json()

    assert body["sources"] == ["salaries.pdf p.1"]
    assert "salaries.pdf" in prompts[0]


@pytest.mark.parametrize("path", ["/ask", "/search"])
def test_invalid_role_is_rejected(client, monkeypatch, path):
    monkeypatch.setenv("ENABLE_SEARCH_ENDPOINT", "true")
    r = client.post(path, json={"question": "leave"}, headers={"X-User-Role": "admin"})
    assert r.status_code == 400
    assert "unknown role 'admin'" in r.json()["detail"]


def test_nothing_above_threshold_means_not_found_without_llm(client, monkeypatch):
    """A relevant chunk scoring +2.5, against a threshold of 5: still not good enough."""
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: pytest.fail("LLM must not be called"))
    monkeypatch.setattr(rag, "MIN_RERANK_SCORE", 5.0)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})

    body = client.post("/ask", json={"question": "How many annual leave days?"}).json()

    assert (body["answer"], body["reason"]) == (rag.NOT_FOUND_MESSAGE, "below_threshold")
    assert body["scores"] == [2.5]              # "annual", "leave", "days" shared, minus 0.5


def test_only_top_k_passing_chunks_reach_the_llm(client, monkeypatch):
    prompts = []
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: prompts.append(p) or "ok [Source 1].")
    monkeypatch.setattr(rag, "TOP_K", 2)
    for i in range(4):
        client.post("/ingest", json={"source": f"leave-{i}.pdf",
                                     "text": f"Annual leave rule {i}: employees get leave."})
    client.post("/ask", json={"question": "annual leave"})
    assert prompts[0].count("<document>") == 2


def test_ask_logs_stage_timings_without_content(client, monkeypatch, caplog):
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: "24 days [Source 1].")
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")

    client.post("/ask", json={"question": "How many annual leave days?"})

    (record,) = [r for r in caplog.records if r.name == "policy_rag.ask"]
    message = record.getMessage()
    for stage in ("embed=", "vector=", "keyword=", "rerank=", "llm="):
        assert stage in message
    assert "annual" not in message.lower() and "leave" not in message.lower()


def test_timings_are_logged_even_when_the_llm_fails(client, monkeypatch, caplog):
    def always_overloaded(model, prompt, timeout_s):
        raise _overloaded()

    monkeypatch.setattr(rag, "_generate_with", always_overloaded)
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    caplog.set_level("INFO", logger="policy_rag.ask")

    r = client.post("/ask", json={"question": "How many annual leave days?"})

    assert r.status_code == 503
    (record,) = [r for r in caplog.records if r.name == "policy_rag.ask"]
    assert "llm=" in record.getMessage()


def test_search_endpoint_is_off_by_default(client, monkeypatch):
    monkeypatch.delenv("ENABLE_SEARCH_ENDPOINT", raising=False)
    assert client.post("/search", json={"question": "leave"}).status_code == 404
    # Off means off: even a bad role header gets 404, not 400.
    r = client.post("/search", json={"question": "leave"}, headers={"X-User-Role": "admin"})
    assert r.status_code == 404


def test_search_returns_every_score_field_and_never_calls_the_llm(client, monkeypatch):
    monkeypatch.setenv("ENABLE_SEARCH_ENDPOINT", "true")
    monkeypatch.setattr(rag, "generate", lambda p, budget=None: pytest.fail("/search must not call the LLM"))
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    client.post("/ingest", json={"source": "laptops.pdf", "text": "Every laptop is refreshed "
                                 "after four years."})

    body = client.post("/search", json={"question": "How many annual leave days?"}).json()

    assert set(body) == {"question", "role_tags", "top_k", "min_rerank_score",
                         "rerank_max_tokens", "timings_ms", "embed_calls", "candidates"}
    assert set(body["timings_ms"]) == {"embed", "vector", "keyword", "rerank"}
    best = body["candidates"][0]
    assert set(best) == {"chunk_id", "content", "filename", "page", "vector_rank",
                         "vector_similarity", "keyword_rank", "rrf_score", "rerank_score",
                         "rerank_position", "passed_threshold", "sent_to_llm"}
    assert (best["filename"], best["page"], best["rerank_position"]) == ("leave-policy.pdf", 1, 1)
    assert best["vector_rank"] == 1 and best["keyword_rank"] == 1
    assert best["rrf_score"] == pytest.approx(2 / 61)
    assert best["passed_threshold"] and best["sent_to_llm"]
    assert body["role_tags"] == ["all"]


def test_readyz_waits_for_the_reranker(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(pii, "is_loaded", lambda: True)          # only the reranker is missing
    monkeypatch.setattr(rag.rerank, "is_loaded", lambda: False)
    client.app.state.rerank_loading = _pending_task()
    assert client.get("/readyz").json()["detail"] == "reranker model loading"

    client.app.state.rerank_loading = _failed_task()
    assert client.get("/readyz").json()["detail"] == "reranker model failed to load"
