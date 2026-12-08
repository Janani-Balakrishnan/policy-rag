"""
The retry policy (app/gemini_retry.py) with fake calls, plus one test of the REAL SDK against
a local server that never answers, to prove the timeout we pass is actually enforced.
No Gemini key and no network: the fake key below is never sent anywhere but 127.0.0.1.
"""

import asyncio
import re
import socket
import threading
import time
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors as genai_errors

import app.main as rag
from app import gemini_retry
from app.gemini_retry import Budget, ModelBusy, call_with_retry


def api_error(code):
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"code": code, "message": "fake", "status": "FAKE"}})


class FakeCall:
    """Plays a script: each item is an exception to raise or a value to return."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []                        # (model, timeout_s) per attempt

    def __call__(self, model, timeout_s):
        self.calls.append((model, timeout_s))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def run(call, budget=None, fallback="fallback-model", sleeps=None):
    return call_with_retry(call, stage="llm", model="main-model", fallback_model=fallback,
                           timeout_s=30, budget=budget or Budget(),
                           sleep=(sleeps.append if sleeps is not None else lambda s: None),
                           rand=lambda: 0.5)


def test_503_then_success_is_one_retry_on_the_same_model_after_a_backoff():
    call, budget, sleeps = FakeCall(api_error(503), "answer"), Budget(), []
    assert run(call, budget, sleeps=sleeps) == "answer"
    assert [m for m, _ in call.calls] == ["main-model", "main-model"]
    assert [(a.label, a.status) for a in budget.attempts] == [("main", "503"), ("retry", "200")]
    assert sleeps == [0.75]                    # 0.5 s base + 0.5 * 0.5 s jitter


def test_429_and_timeouts_are_retried_too():
    # 504 DEADLINE_EXCEEDED is Google's side of our own timeout (X-Server-Timeout).
    for error in (api_error(429), api_error(504), httpx2.ReadTimeout("slow")):
        call = FakeCall(error, "answer")
        assert run(call) == "answer"
        assert len(call.calls) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404, 500])
def test_errors_retrying_cannot_fix_are_raised_at_once(code):
    call, budget = FakeCall(api_error(code)), Budget()
    with pytest.raises(genai_errors.APIError) as e:
        run(call, budget)
    assert e.value.code == code
    assert len(call.calls) == 1                # no retry, no fallback
    assert [(a.label, a.status) for a in budget.attempts] == [("main", str(code))]


def test_after_the_retry_the_fallback_model_is_tried_once_then_model_busy():
    call, budget = FakeCall(api_error(503), httpx2.ReadTimeout("slow"), api_error(429)), Budget()
    with pytest.raises(ModelBusy):
        run(call, budget)
    assert [m for m, _ in call.calls] == ["main-model", "main-model", "fallback-model"]
    assert budget.describe("llm").startswith("main:503:")
    assert [a.status for a in budget.attempts] == ["503", "timeout", "429"]


def test_fallback_succeeds():
    call = FakeCall(api_error(503), api_error(503), "from fallback")
    assert run(call) == "from fallback"


def test_without_a_fallback_model_only_main_and_retry_run():
    call = FakeCall(api_error(503), api_error(503))
    with pytest.raises(ModelBusy):
        run(call, fallback=None)
    assert len(call.calls) == 2


def test_each_attempt_timeout_is_cut_to_the_time_left_before_the_deadline():
    budget = Budget(deadline_s=5)              # less than the 30 s per-attempt timeout
    call = FakeCall("answer")
    run(call, budget)
    (_, timeout_s), = call.calls
    assert 4 < timeout_s <= 5 - gemini_retry.DEADLINE_MARGIN_S


def test_an_attempt_still_running_is_logged_as_cut():
    budget = Budget()
    seen = []

    def slow(model, timeout_s):
        seen.append(budget.describe("llm"))    # what a log line written now would say
        return "answer"

    run(slow, budget)
    assert seen[0].startswith("main:cut:")
    assert budget.describe("llm").startswith("main:200:")


def test_no_attempt_starts_without_time_for_it():
    budget = Budget(deadline_s=gemini_retry.MIN_ATTEMPT_S / 2)
    call = FakeCall("never used")
    with pytest.raises(ModelBusy):
        run(call, budget)
    assert call.calls == []


def test_no_retry_when_the_backoff_would_eat_the_time_left():
    budget = Budget(deadline_s=gemini_retry.MIN_ATTEMPT_S + gemini_retry.DEADLINE_MARGIN_S
                    + 0.5)                     # 0.5 s spare; the backoff is 0.75 s
    call, sleeps = FakeCall(api_error(503), "unused", "unused"), []
    with pytest.raises(ModelBusy):
        run(call, budget, fallback=None, sleeps=sleeps)
    assert len(call.calls) == 1 and sleeps == []


def test_backoff_doubles_and_jitter_adds_up_to_as_much_again():
    assert gemini_retry.backoff_s(1, rand=lambda: 0.0) == 0.5
    assert gemini_retry.backoff_s(1, rand=lambda: 0.999) == pytest.approx(1.0, abs=0.01)
    assert gemini_retry.backoff_s(2, rand=lambda: 0.0) == 1.0


# ------------------------------------------------- the SDK calls get the timeout

class RecordingModels:
    def __init__(self):
        self.configs = []

    def embed_content(self, model, contents, config):
        self.configs.append(config)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * rag.db.EMBED_DIM)
                                           for _ in contents])



def test_embed_passes_its_timeout_in_milliseconds(monkeypatch):
    models = RecordingModels()
    monkeypatch.setattr(rag, "_gemini", lambda: SimpleNamespace(models=models))
    rag.embed(["text"], "RETRIEVAL_DOCUMENT")
    (embed_cfg,) = models.configs
    assert embed_cfg.http_options.timeout == 10_000        # EMBED_TIMEOUT_S=10
    assert embed_cfg.http_options.headers == {"X-Server-Timeout": "10"}


def test_server_deadline_never_goes_below_geminis_10_s_minimum():
    """Measured live: X-Server-Timeout 3 -> 400 "Minimum allowed deadline is 10s"."""
    short = rag._timeout(3.2)                 # an attempt cut short by the /ask deadline
    assert short.timeout == 3200              # the client still gives up after 3.2 s
    assert short.headers == {"X-Server-Timeout": "10"}
    assert rag._timeout(0.0001).timeout == 1  # never 0, which would mean "no timeout"


def test_embeddings_never_fall_back_to_another_model(monkeypatch):
    seen = []

    class Overloaded:
        def embed_content(self, model, contents, config):
            seen.append(model)
            raise api_error(503)

    monkeypatch.setattr(rag, "_gemini", lambda: SimpleNamespace(models=Overloaded()))
    monkeypatch.setattr(gemini_retry, "BACKOFF_BASE_S", 0)
    with pytest.raises(ModelBusy):
        rag.embed(["text"], "RETRIEVAL_DOCUMENT")
    assert seen == [rag.embedding_rules.EMBED_MODEL] * 2   # main + retry, same model


# ------------------------------------------------- the real SDK, a server that hangs

@pytest.fixture
def hanging_server():
    """Accepts connections and reads the request, but never sends a byte back."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    stop = threading.Event()
    open_conns = []

    def serve():
        server.settimeout(0.1)
        while not stop.is_set():
            try:
                conn, _ = server.accept()
                open_conns.append(conn)        # keep it open, say nothing
            except OSError:
                pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}", open_conns
    stop.set()
    thread.join()
    for c in open_conns:
        c.close()
    server.close()


def _closed_by_client(conn, wait_s=3.0) -> bool:
    """True once the client has closed this connection (recv returns b"")."""
    conn.settimeout(wait_s)
    try:
        while conn.recv(65536):
            pass                               # the request itself; keep reading
        return True
    except OSError:                            # timed out: still open
        return False


def test_a_hanging_model_times_out_and_its_connection_is_closed(hanging_server, monkeypatch):
    """The REAL SDK streaming client against a server that never answers: every attempt
    gives up at the first-token limit, and giving up really closes the HTTP connection
    (the same path a client disconnect takes), so Gemini would stop generating."""
    from google import genai
    from google.genai import types
    url, conns = hanging_server
    client = genai.Client(api_key="fake-key-for-tests", vertexai=False,
                          http_options=types.HttpOptions(base_url=url))
    monkeypatch.setattr(rag, "_gemini", lambda: client)
    monkeypatch.setattr(gemini_retry, "BACKOFF_BASE_S", 0)
    budget = Budget()

    async def open_answer():
        return await gemini_retry.open_stream_with_retry(
            lambda model, left: rag.stream_llm(model, "prompt", left),
            model="main-model", fallback_model="fallback-model",
            first_token_timeout_s=0.5, reserve_s=0, budget=budget)

    start = time.monotonic()
    with pytest.raises(ModelBusy):
        asyncio.run(open_answer())
    elapsed = time.monotonic() - start

    # main, retry and fallback each give up after 0.5 s: about 1.5 s, never "forever".
    assert [(a.label, a.status) for a in budget.attempts] == [
        ("main", "timeout"), ("retry", "timeout"), ("fallback", "timeout")]
    assert all(400 <= a.ms < 1500 for a in budget.attempts)
    assert elapsed < 3
    assert len(conns) == 3 and all(_closed_by_client(c) for c in conns)


def _hang_everywhere(fallback_limit):
    """Main, retry and fallback all stay silent; returns each attempt's (label, status, ms)."""
    async def silent(model, left):
        await asyncio.Event().wait()             # never returns; only the timeout ends it

    budget = Budget()

    async def run():
        await gemini_retry.open_stream_with_retry(
            silent, model="main-model", fallback_model="fallback-model",
            first_token_timeout_s=0.2, fallback_first_token_timeout_s=fallback_limit,
            reserve_s=0, budget=budget, sleep=lambda s: asyncio.sleep(0))

    with pytest.raises(ModelBusy):
        asyncio.run(run())
    return [(a.label, a.model, a.status, a.ms) for a in budget.attempts]


def test_the_fallback_waits_for_its_first_token_by_its_own_limit():
    """Main and retry give up at their 0.2 s; the fallback gets its own, longer 0.6 s."""
    (main, retry, fallback) = _hang_everywhere(fallback_limit=0.6)
    assert [a[:3] for a in (main, retry, fallback)] == [
        ("main", "main-model", "timeout"), ("retry", "main-model", "timeout"),
        ("fallback", "fallback-model", "timeout")]
    assert 150 <= main[3] < 450 and 150 <= retry[3] < 450
    assert 550 <= fallback[3] < 900


def test_without_a_fallback_limit_the_fallback_uses_the_main_one():
    attempts = _hang_everywhere(fallback_limit=None)
    assert all(150 <= ms < 450 for _, _, _, ms in attempts)


def test_timeouts_from_the_sdks_http_library_are_recognised():
    """google-genai 3.x raises httpx2 errors, which are not httpx subclasses."""
    import httpx
    assert gemini_retry.status_of(httpx2.ConnectTimeout("x")) == "timeout"
    assert gemini_retry.status_of(httpx.ReadTimeout("x")) == "timeout"
    assert not gemini_retry.is_retryable(httpx2.ConnectError("refused"))


# ------------------------------------------------- 429 with Google's suggested delay
@pytest.mark.parametrize("delay, expected", [("20142s", 20142.0), ("1.5s", 1.5),
                                             (None, None), ("soon", None)])
def test_suggested_delay_is_read_from_retry_info(delay, expected):
    from tests.fakes import quota_exhausted
    assert gemini_retry.suggested_delay_s(quota_exhausted(delay)) == expected
    assert gemini_retry.suggested_delay_s(api_error(503)) is None


def test_quota_429_that_outlasts_the_deadline_skips_the_retry():
    from tests.fakes import quota_exhausted
    call, budget, sleeps = FakeCall(quota_exhausted("20142s"), "from fallback"), Budget(45), []
    assert run(call, budget, sleeps=sleeps) == "from fallback"
    assert [m for m, _ in call.calls] == ["main-model", "fallback-model"]
    assert sleeps == []                                    # no pointless backoff either
    assert re.fullmatch(r"main:429:\d+ms,retry:skipped_quota,fallback:200:\d+ms",
                        budget.describe("llm"))


def test_quota_429_without_a_fallback_ends_as_model_busy():
    from tests.fakes import quota_exhausted
    call, budget = FakeCall(quota_exhausted("20142s")), Budget(45)
    with pytest.raises(ModelBusy):
        run(call, budget, fallback=None)
    assert len(call.calls) == 1


@pytest.mark.parametrize("delay, deadline", [("2s", 45), (None, 45), ("20142s", None)])
def test_a_429_still_gets_its_retry_when_waiting_could_help(delay, deadline):
    """Short suggested delay, no RetryInfo at all, or no deadline (the ingest CLI)."""
    from tests.fakes import quota_exhausted
    call = FakeCall(quota_exhausted(delay), "answer")
    assert run(call, Budget(deadline)) == "answer"
    assert [m for m, _ in call.calls] == ["main-model", "main-model"]
