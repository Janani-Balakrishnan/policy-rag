"""LangSmith tracing (app/tracing.py) with a fake tracing client: nothing is sent anywhere.

The LLM, embeddings and reranker are faked as in test_stream.py. The PII model is the real
one (the question redaction is what is being tested); /ingest loads it."""

import json
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import pytest

import app.main as rag
from app import ingest, tracing
from tests.fakes import LEAVE, FakeTracingClient, overloaded

REPLY = "You get 24 annual leave days [S1]."
QUESTION = "How many annual leave days?"


@pytest.fixture
def tracer(monkeypatch):
    """Tracing on, every request sampled, content on, a fresh worker and a fake client."""
    fake = FakeTracingClient()
    monkeypatch.setattr(tracing, "ENABLED", True)
    monkeypatch.setattr(tracing, "SAMPLE_RATE", 1.0)
    monkeypatch.setattr(tracing, "TRACE_CONTENT", True)
    monkeypatch.setattr(tracing, "FLUSH_TIMEOUT_S", 1.0)
    monkeypatch.setattr(tracing, "_client", fake)
    monkeypatch.setattr(tracing, "_worker", tracing._Worker())
    monkeypatch.setattr(tracing, "_warned", set())
    return fake


@pytest.fixture
def docs(client):
    client.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
    client.post("/ingest", json={"source": "laptops.pdf", "text": "Laptops are refreshed."})


def parse_sse(body):
    events = []
    for block in body.strip("\n").split("\n\n"):
        event_line, data_line = block.split("\n")
        events.append((event_line[len("event: "):], json.loads(data_line[len("data: "):])))
    return events


def ask_stream(client, question=QUESTION, headers=None):
    r = client.post("/ask/stream", json={"question": question},
                    headers={"X-User-Role": "all", **(headers or {})})
    assert r.status_code == 200, r.text
    return parse_sse(r.text)


def done_of(events):
    return [d for e, d in events if e == "done"][-1]


def sent(fake):
    """Wait for the worker, then the runs the fake received."""
    assert tracing._worker.drain(5.0), "tracing worker did not finish"
    return fake.runs()


def root_of(runs):
    (root,) = [r for r in runs.values() if r.get("parent_run_id") is None]
    return root


def children_of(runs, root):
    kids = [r for r in runs.values() if str(r.get("parent_run_id")) == str(root["id"])]
    return sorted(kids, key=lambda r: r["start_time"])


def metadata(run):
    return (run.get("extra") or {}).get("metadata") or {}


# ---------------------------------------------------------------- the tree
def test_one_trace_per_request_with_every_stage_as_a_child(tracer, client, docs, use_llm):
    use_llm(overloaded(), overloaded(), REPLY)            # main 503, retry 503, fallback ok
    done = done_of(ask_stream(client))
    runs = sent(tracer)

    root = root_of(runs)
    assert root["name"] == "ask_stream" and done["run_id"] == str(root["id"])
    names = [r["name"] for r in children_of(runs, root)]
    for stage in ("embed_question", "keyword_search", "vector_search", "rerank", "gate"):
        assert names.count(stage) == 1, names
    assert [n for n in names if n.startswith("llm:")] == ["llm:main", "llm:retry", "llm:fallback"]
    assert names[-1] == "stream"
    assert all(r.get("end_time") for r in runs.values())          # every run finished

    llm = {r["name"]: r for r in runs.values() if r["name"].startswith("llm:")}
    assert metadata(llm["llm:main"])["status"] == "503" and llm["llm:main"]["error"]
    assert metadata(llm["llm:main"])["model"] == rag.CHAT_MODEL
    assert metadata(llm["llm:fallback"])["model"] == rag.CHAT_FALLBACK_MODEL
    assert metadata(llm["llm:fallback"])["status"] == "200" and not llm["llm:fallback"].get("error")


def test_root_run_has_filterable_metadata_and_tags(tracer, client, docs, use_llm):
    use_llm(REPLY)
    done = done_of(ask_stream(client))
    root = root_of(sent(tracer))
    meta = metadata(root)

    assert meta["role"] == "all" and meta["endpoint"] == "ask_stream"
    assert meta["model"] == rag.CHAT_MODEL and meta["gate"] == done["gate"]
    assert meta["reason"] is None and meta["grounded"] is True
    assert meta["citations"] == 1 and meta["invalid_citations"] == 0
    assert meta["llm_calls"].startswith("main:200:") and meta["embed_calls"] == "-"
    assert {"embed", "vector", "keyword", "rerank", "llm"} <= set(meta["timings_ms"])
    assert meta["prompt_version"] == rag.prompting.PROMPT_VERSION
    assert {f"model:{rag.CHAT_MODEL}", f"prompt:{rag.prompting.PROMPT_VERSION}",
            f"gate:{done['gate']}", "ask_stream"} <= set(root["tags"])
    assert not root.get("error")


def test_ask_json_returns_the_run_id_and_is_traced_too(tracer, client, docs, use_llm):
    use_llm(REPLY)
    body = client.post("/ask", json={"question": QUESTION}).json()
    root = root_of(sent(tracer))
    assert root["name"] == "ask" and body["run_id"] == str(root["id"])


# ---------------------------------------------------------------- errors still finish
def test_a_request_where_every_attempt_fails_still_finishes_its_trace(tracer, client, docs,
                                                                      use_llm):
    use_llm(overloaded(), overloaded(), overloaded())      # main, retry, fallback: all 503
    events = ask_stream(client)
    assert events[-1][0] == "error"
    root = root_of(sent(tracer))
    assert root.get("end_time") and root["error"].startswith("busy")
    assert metadata(root)["stream"] == "busy"
    assert metadata(root)["llm_calls"].count("503") == 3


def test_a_503_from_ask_still_finishes_its_trace(tracer, client, docs, use_llm):
    use_llm(overloaded(), overloaded(), overloaded())
    r = client.post("/ask", json={"question": QUESTION})
    assert r.status_code == 503
    root = root_of(sent(tracer))
    assert root.get("end_time") and root["error"].startswith("busy")


def test_a_failing_stage_records_the_error_type_only(tracer, client, docs, monkeypatch):
    """A database error's repr carries the SQL parameters (the keyword query = the
    question): the span must get the exception type, never its message."""
    def broken_embed(*args, **kwargs):
        raise RuntimeError(f"embedding failed for {QUESTION}")
    monkeypatch.setattr(rag, "embed", broken_embed)
    with pytest.raises(RuntimeError):                     # TestClient re-raises server errors
        client.post("/ask", json={"question": QUESTION})
    runs = sent(tracer)
    (span,) = [r for r in runs.values() if r["name"] == "embed_question"]
    assert span["error"] == "RuntimeError"
    assert root_of(runs)["error"] == "failed: RuntimeError"
    assert "embedding failed" not in tracer.everything()


# ---------------------------------------------------------------- privacy
def test_the_question_and_answer_are_redacted_before_tracing(tracer, client, docs, use_llm):
    from app import pii
    assert pii.is_loaded()                                  # loaded by /ingest above
    # About leave, so the gate passes and the model answers (the fake reranker counts words).
    question = "How many annual leave days does Ravi Kumar, PAN ABCPK1234F, get?"
    use_llm(reply=lambda p: "Ravi Kumar (PAN ABCPK1234F) gets 24 annual leave days [S1].")
    assert done_of(ask_stream(client, question))["reason"] is None
    runs = sent(tracer)
    everything = tracer.everything()

    assert "ABCPK1234F" not in everything and "Ravi Kumar" not in everything
    # The values are gone; which placeholder replaces them is Presidio's call (here spaCy
    # tags "Ravi Kumar, PAN ABCPK1234F" as names), tested in test_pii.py.
    root = root_of(runs)
    assert "<PERSON>" in root["inputs"]["question"]
    assert "24 annual leave days" in root["outputs"]["answer"]


def test_trace_content_false_sends_no_question_chunk_or_answer_text(tracer, client, docs,
                                                                    use_llm, monkeypatch):
    monkeypatch.setattr(tracing, "TRACE_CONTENT", False)
    use_llm(REPLY)
    ask_stream(client)
    runs = sent(tracer)
    everything = tracer.everything()

    for text in (QUESTION, "annual leave days", "Annual leave policy", "24 annual"):
        assert text not in everything, text
    root = root_of(runs)
    assert not root.get("inputs") and not root.get("outputs")
    assert metadata(root)["trace_content"] is False
    assert metadata(root)["timings_ms"]                    # numbers still go


def test_keys_headers_and_database_url_are_never_traced(tracer, client, docs, use_llm,
                                                        monkeypatch, db_url):
    monkeypatch.setenv("GEMINI_API_KEY", "canary-gemini-key-123")
    monkeypatch.setenv("LANGSMITH_API_KEY", "canary-langsmith-key-456")
    use_llm(REPLY)
    ask_stream(client, headers={"Authorization": "Bearer canary-header-789"})
    sent(tracer)
    everything = tracer.everything()
    for secret in ("canary-gemini-key-123", "canary-langsmith-key-456",
                   "canary-header-789", str(db_url)):
        assert secret not in everything


def test_the_sdk_attaches_no_secret_env_vars(monkeypatch):
    """The real client adds LANGSMITH_*/LANGCHAIN_* env vars to every run (we can't see
    that through the fake). Its filter must drop keys; ours aren't prefixed at all."""
    from langsmith.env import _runtime_env
    monkeypatch.setenv("LANGSMITH_API_KEY", "canary-langsmith-key-456")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "canary-langchain-key")
    monkeypatch.setenv("GEMINI_API_KEY", "canary-gemini-key-123")
    monkeypatch.setenv("DATABASE_URL", "postgresql://canary-db-url")
    monkeypatch.setenv("LANGSMITH_PROJECT", "policy-rag-test")
    _runtime_env.get_langchain_env_var_metadata.cache_clear()
    try:
        attached = json.dumps(_runtime_env.get_langchain_env_var_metadata())
    finally:
        _runtime_env.get_langchain_env_var_metadata.cache_clear()
    assert "canary" not in attached


# ---------------------------------------------------------------- never breaks or slows
def test_a_failing_tracing_client_does_not_break_requests(tracer, client, docs, use_llm,
                                                          monkeypatch, caplog):
    monkeypatch.setattr(tracing, "_client", FakeTracingClient(fail=True))
    caplog.set_level("WARNING", logger="app.tracing")
    for _ in range(2):
        use_llm(REPLY, REPLY)                             # one for each endpoint
        assert done_of(ask_stream(client))["answer"] == REPLY
        assert client.post("/ask", json={"question": QUESTION}).status_code == 200
    tracing._worker.drain(5.0)
    warnings = [r.getMessage() for r in caplog.records if r.name == "app.tracing"]
    assert sum("create_run failed" in w for w in warnings) == 1     # logged once
    assert not any("tracing backend down" in w for w in warnings)  # type only, no message


def test_a_slow_tracing_client_does_not_slow_requests(tracer, client, docs, use_llm,
                                                      monkeypatch):
    monkeypatch.setattr(tracing, "_client", FakeTracingClient(delay_s=2.0))
    use_llm(REPLY)
    start = time.monotonic()
    ask_stream(client)
    assert time.monotonic() - start < 1.5      # 7+ queued calls at 2 s each would be 14 s


def test_shutdown_flush_never_hangs_on_a_slow_client(tracer, db_url, monkeypatch, use_llm):
    from fastapi.testclient import TestClient
    from tests.fakes import fake_embed, fake_rerank
    monkeypatch.setattr(tracing, "_client", FakeTracingClient(delay_s=30.0))
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "rerank_scores", fake_rerank)
    monkeypatch.setattr(rag.rerank, "get_reranker", lambda: None)
    monkeypatch.setattr(rag.rerank, "is_loaded", lambda: True)
    with TestClient(rag.app) as c:
        c.post("/ingest", json={"source": "leave-policy.pdf", "text": LEAVE})
        use_llm(REPLY)
        ask_stream(c)
        start = time.monotonic()
    assert time.monotonic() - start < 3.0      # FLUSH_TIMEOUT_S is 1 s here


def test_flush_sends_what_is_pending(tracer):
    tracing._worker.submit("job", lambda: tracer.create_run(id="x"))
    assert tracing.flush(2.0) is True
    assert tracer.calls == [("create_run", {"id": "x"})] and tracer.flushed == 1


# ---------------------------------------------------------------- off and sampling
def test_tracing_off_makes_no_calls_and_returns_no_run_id(tracer, client, docs, use_llm,
                                                          monkeypatch):
    monkeypatch.setattr(tracing, "ENABLED", False)
    use_llm(REPLY)
    assert done_of(ask_stream(client))["run_id"] is None
    assert client.post("/feedback", json={"run_id": str(uuid.uuid4()),
                                          "score": 1}).status_code == 404
    assert tracer.calls == [] and tracing._worker.thread is None


def test_tracing_off_never_imports_langsmith():
    code = ("import os; os.environ.pop('LANGSMITH_TRACING', None)\n"
            "import sys, app.main\n"
            "print('langsmith' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-500:]


def test_sampling_decides_per_request(tracer, client, docs, use_llm, monkeypatch):
    monkeypatch.setattr(tracing, "SAMPLE_RATE", 0.5)
    draws = iter([0.7, 0.2])                   # first not sampled, second sampled
    monkeypatch.setattr(tracing, "_random", lambda: next(draws))
    use_llm(REPLY)
    assert done_of(ask_stream(client))["run_id"] is None
    use_llm(REPLY)
    assert done_of(ask_stream(client))["run_id"] is not None
    assert len([r for r in sent(tracer).values() if r.get("parent_run_id") is None]) == 1


def test_sample_rate_zero_sends_nothing(tracer, client, docs, use_llm, monkeypatch):
    monkeypatch.setattr(tracing, "SAMPLE_RATE", 0.0)
    use_llm(REPLY)
    ask_stream(client)
    assert tracer.calls == []


@pytest.mark.parametrize("value", ["1.5", "-0.1", "often"])
def test_an_invalid_sample_rate_stops_startup(monkeypatch, value):
    monkeypatch.setenv("LANGSMITH_SAMPLE_RATE", value)
    with pytest.raises(ValueError, match="LANGSMITH_SAMPLE_RATE"):
        tracing._rate("LANGSMITH_SAMPLE_RATE", "1.0")


# ---------------------------------------------------------------- feedback
def test_feedback_goes_to_langsmith_for_the_run(tracer, client, docs, use_llm):
    use_llm(REPLY)
    run_id = done_of(ask_stream(client))["run_id"]
    r = client.post("/feedback", json={"run_id": run_id, "score": 0,
                                       "comment": "Wrong, ask Ravi Kumar"})
    assert r.status_code == 202
    sent(tracer)
    (feedback,) = [kw for m, kw in tracer.calls if m == "create_feedback"]
    assert feedback["run_id"] == run_id and feedback["key"] == "user_thumbs"
    assert feedback["score"] == 0 and "Ravi Kumar" not in feedback["comment"]


@pytest.mark.parametrize("body", [{"run_id": "not-a-uuid", "score": 1},
                                  {"run_id": str(uuid.uuid4()), "score": 5}])
def test_feedback_rejects_bad_input(tracer, client, body):
    assert client.post("/feedback", json=body).status_code == 422


# ---------------------------------------------------------------- ingestion
def test_ingestion_traces_one_run_per_document_with_counts_only(tracer, monkeypatch,
                                                                 tmp_path):
    for name in ("a.pdf", "b.pdf"):
        (tmp_path / name).write_bytes(b"%PDF fake")
    monkeypatch.setattr(ingest, "load_manifest", lambda d: {"a.pdf": ["all"], "b.pdf": ["all"]})
    monkeypatch.setattr(ingest, "extract_pages", lambda p: ["Secret page text of Ravi Kumar"])

    async def fake_ingest_document(session, *, filename, **kwargs):
        return ingest.IngestReport(filename, "ingested", pages=1, chunks=3,
                                   redactions={"PERSON": 1})

    async def fake_counts(session, names):
        return {n: 3 for n in names}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(ingest, "ingest_document", fake_ingest_document)
    monkeypatch.setattr(ingest.db, "count_chunks_by_filename", fake_counts)
    import asyncio
    asyncio.run(ingest.ingest_directory(lambda: FakeSession(), tmp_path, embed_fn=None))

    runs = list(sent(tracer).values())
    assert [r["inputs"]["filename"] for r in runs] == ["a.pdf", "b.pdf"]
    assert runs[0]["outputs"] == {"status": "ingested", "pages": 1, "chunks": 3,
                                  "redactions": {"PERSON": 1}}
    assert "Secret page text" not in tracer.everything()


def test_record_ingest_is_a_no_op_with_tracing_off(tracer, monkeypatch):
    monkeypatch.setattr(tracing, "ENABLED", False)
    tracing.record_ingest("a.pdf", datetime.now(timezone.utc), status="ingested", pages=1,
                          chunks=1, redactions={}, error=None)
    assert tracing._worker.thread is None and tracer.calls == []
