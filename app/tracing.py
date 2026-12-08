"""
LangSmith tracing (Step 6): one trace per /ask or /ask/stream request, and one per document
in an ingestion CLI run.

This is the ONLY module that imports `langsmith`, and it does so only when tracing is on.
With tracing off there is no import, no thread and no network call: every traced function
is called directly after one check.

    On:        LANGSMITH_TRACING=true AND LANGSMITH_API_KEY set
    Project:   LANGSMITH_PROJECT (policy-rag-local; policy-rag-prod in k8s)
    Sampling:  LANGSMITH_SAMPLE_RATE, the share of requests traced (1.0; 0.1 in k8s)
    Content:   TRACE_CONTENT=true adds the question, chunk text and answer to traces;
               false (k8s) sends metadata and timings only

What a trace can contain:
  - the question and the answer, only after Presidio redaction, and only with TRACE_CONTENT
  - chunk text (already redacted at ingestion), only with TRACE_CONTENT
  - numbers and labels: role, model, gate, scores, timings, attempt statuses, counts
Never: the API keys, request headers, the database URL. Span inputs are built explicitly
below, never captured from function arguments wholesale. (The SDK itself adds runtime info
and LANGSMITH_*/LANGCHAIN_* env vars whose names don't contain key/secret/token/password.)

Tracing must never fail or slow a request. Every LangSmith call goes through a queue to ONE
background thread (_Worker); redaction runs there too. A full queue drops the trace. Any
tracing error is logged once per kind and swallowed.
"""

import contextvars
import functools
import inspect
import logging
import os
import queue
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() == "true"


def _rate(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name}={raw!r} must be a number from 0 to 1")
    return value


ENABLED = _flag("LANGSMITH_TRACING", "false") and bool(os.getenv("LANGSMITH_API_KEY"))
PROJECT = os.getenv("LANGSMITH_PROJECT", "policy-rag-local")
TRACE_CONTENT = _flag("TRACE_CONTENT", "true")
SAMPLE_RATE = _rate("LANGSMITH_SAMPLE_RATE", "1.0")      # a bad value stops startup
QUEUE_SIZE = 1000            # pending LangSmith calls; more than this and traces are dropped
FLUSH_TIMEOUT_S = 5.0        # at shutdown: the most we wait for pending traces

_random: Callable[[], float] = random.random              # replaced in tests


# ---------------------------------------------------------------- errors, logged once
_warned: set = set()


def _warn_once(what: str, error: BaseException) -> None:
    """Log the first failure of each kind; later ones are silent. Only the exception type:
    a message could carry request data."""
    key = (what, type(error).__name__)
    if key not in _warned:
        _warned.add(key)
        log.warning("tracing: %s failed (%s); requests are not affected, further failures "
                    "of this kind are not logged", what, type(error).__name__)


# ---------------------------------------------------------------- the background worker
class _Worker:
    """One daemon thread that runs queued tracing jobs in order (create_run before
    update_run). submit() never blocks: it is a put_nowait, or a dropped job."""

    def __init__(self, size: int = QUEUE_SIZE):
        self.jobs: queue.Queue = queue.Queue(size)
        self.thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def submit(self, what: str, job: Callable[[], Any]) -> None:
        with self._lock:
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="langsmith-tracing",
                                               daemon=True)    # never keeps the process alive
                self.thread.start()
        try:
            self.jobs.put_nowait((what, job))
        except queue.Full as e:
            _warn_once("queue full, trace dropped", e)

    def _run(self) -> None:
        while True:
            what, job = self.jobs.get()
            try:
                job()
            except Exception as e:            # noqa: BLE001 - tracing never raises
                _warn_once(what, e)
            finally:
                self.jobs.task_done()

    def drain(self, timeout_s: float) -> bool:
        """Wait until every queued job has run, at most timeout_s. True if all ran."""
        deadline = time.monotonic() + timeout_s
        with self.jobs.all_tasks_done:
            while self.jobs.unfinished_tasks:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.jobs.all_tasks_done.wait(left)
        return True


_worker = _Worker()
_client = None               # the real langsmith.Client, made on first use (or a test fake)


def _real_client():
    global _client
    if _client is None:
        import langsmith
        _client = langsmith.Client()      # reads LANGSMITH_API_KEY and LANGSMITH_ENDPOINT
    return _client


class _QueuedClient:
    """The client every RunTree and @traceable span is given. It only queues: the real
    client's calls happen on the worker thread, so a slow or failing LangSmith can neither
    block nor break the request that is being traced."""
    otel_exporter = None                  # read by @traceable; we don't export to OTel

    def create_run(self, **kwargs) -> None:
        _worker.submit("create_run", lambda: _real_client().create_run(**kwargs))

    def update_run(self, **kwargs) -> None:
        _worker.submit("update_run", lambda: _real_client().update_run(**kwargs))


_queued = _QueuedClient()


def warm_up() -> None:
    """Import the SDK at startup, so the first traced request doesn't pay for the import."""
    if ENABLED:
        try:
            import langsmith  # noqa: F401
        except Exception as e:            # noqa: BLE001
            _warn_once("import", e)


def flush(timeout_s: Optional[float] = None) -> bool:
    """Send what is pending, waiting at most timeout_s (FLUSH_TIMEOUT_S) in all. Called at
    shutdown so the last traces aren't lost on a rolling deploy. Never hangs: the real
    client's own flush runs in a daemon thread that is abandoned at the deadline."""
    if _worker.thread is None:
        return True                        # nothing was ever traced
    deadline = time.monotonic() + (FLUSH_TIMEOUT_S if timeout_s is None else timeout_s)
    drained = _worker.drain(max(deadline - time.monotonic(), 0))
    if _client is None:
        return drained
    done = threading.Event()

    def client_flush():
        try:
            _client.flush()
        except Exception as e:            # noqa: BLE001
            _warn_once("flush", e)
        finally:
            done.set()

    threading.Thread(target=client_flush, name="langsmith-flush", daemon=True).start()
    return done.wait(max(deadline - time.monotonic(), 0)) and drained


# ---------------------------------------------------------------- one request
@dataclass
class RequestTrace:
    root: Any                 # langsmith RunTree, posted at the start of the request
    content: bool             # TRACE_CONTENT when the request started

    @property
    def run_id(self) -> str:
        return str(self.root.id)


# The traced request of the current task. The retrieval spans find their parent here;
# asyncio tasks and to_thread copy it, so it reaches the embedding thread too.
_current: contextvars.ContextVar[Optional[RequestTrace]] = contextvars.ContextVar(
    "policy_rag_trace", default=None)


def start_request(endpoint: str, metadata: Dict[str, Any]) -> Optional[RequestTrace]:
    """The root run of one request, or None if tracing is off or this request isn't
    sampled. Only queues the root's creation; never raises."""
    if not ENABLED or _random() >= SAMPLE_RATE:
        return None
    try:
        from langsmith import RunTree
        root = RunTree(name=endpoint, run_type="chain", project_name=PROJECT,
                       ls_client=_queued, inputs={}, tags=[endpoint],
                       extra={"metadata": {"endpoint": endpoint, **metadata,
                                           "trace_content": TRACE_CONTENT}})
        root.post()
    except Exception as e:                # noqa: BLE001
        _warn_once("start", e)
        return None
    trace = RequestTrace(root, TRACE_CONTENT)
    _current.set(trace)
    return trace


@dataclass
class LlmAttempt:
    """One Gemini attempt, copied from the attempt log (app/gemini_retry.Attempt)."""
    label: str                # main, retry, fallback
    model: Optional[str]
    status: str               # 200, 503, timeout, skipped_quota, running (= cut)
    ms: float
    started_at: datetime


def finish_request(trace: Optional[RequestTrace], *, question: str,
                   answer: Optional[str], metadata: Dict[str, Any], tags: List[str],
                   attempts: List[LlmAttempt], stream_ms: Optional[float],
                   error: Optional[str]) -> None:
    """End the root run: queue redaction, the attempt spans and the final update for the
    worker thread. Called on every outcome (answer, not-found, 503, timeout, error event).
    Returns at once and never raises."""
    if trace is None:
        return
    end_time = datetime.now(timezone.utc)
    _worker.submit("finish", lambda: _finish(trace, question, answer, metadata, tags,
                                             attempts, stream_ms, error, end_time))


def _finish(trace: RequestTrace, question: str, answer: Optional[str], metadata: Dict,
            tags: List[str], attempts: List[LlmAttempt], stream_ms: Optional[float],
            error: Optional[str], end_time: datetime) -> None:
    root = trace.root
    outputs: Dict[str, Any] = {}
    added_inputs = False
    if trace.content:
        redacted_question = redact_or_none(question)
        if redacted_question is None:
            metadata = {**metadata, "content_omitted": "PII model not loaded"}
        else:
            root.add_inputs({"question": redacted_question})
            added_inputs = True
            if answer:
                outputs["answer"] = redact_or_none(answer) or "[omitted]"

    # One child per Gemini attempt, built from the attempt log: an attempt isn't one function
    # call (a first-token timeout cancels it inside the retry loop), but the log has its
    # exact status, model and timing.
    for a in attempts:
        failed = a.status not in ("200",)
        child = root.create_child(
            f"llm:{a.label}", "llm", start_time=a.started_at,
            end_time=a.started_at + timedelta(milliseconds=a.ms),
            error=f"status {a.status}" if failed else None,
            outputs={"status": a.status, "ms_to_first_token": a.ms},
            extra={"metadata": {"attempt": a.label, "model": a.model, "status": a.status}})
        child.post()
        if not failed and stream_ms is not None:
            start = a.started_at + timedelta(milliseconds=a.ms)
            stream = root.create_child(
                "stream", "chain", start_time=start,
                end_time=start + timedelta(milliseconds=max(stream_ms, 0)),
                outputs={"tokens": metadata.get("tokens_sent"),
                         "outcome": metadata.get("stream")})
            stream.post()

    root.end(outputs=outputs, error=error, end_time=end_time, metadata=metadata)
    root.add_tags(tags)
    # Inputs added after post() are only sent when asked for (the SDK's default skips them).
    root.patch(exclude_inputs=not added_inputs)


def redact_or_none(text: str) -> Optional[str]:
    """Presidio, as for the documents. None if the model isn't loaded yet: the text is then
    left out rather than waited for (loading takes seconds)."""
    from app import pii
    if not pii.is_loaded():
        return None
    return pii.redact(text).text


def current_content() -> bool:
    trace = _current.get()
    return bool(trace and trace.content)


# ---------------------------------------------------------------- spans (@traceable)
class _Failed:
    """What the traced copy returns instead of raising, so @traceable never sees the
    exception: its repr could include request data (a database error repr carries the SQL
    parameters, i.e. the keyword query). The span gets the error TYPE only."""

    def __init__(self, error: Exception):
        self.error = error


def traced(name: str, run_type: str = "chain", *,
           inputs: Callable[[Dict], Dict] = lambda args: {},
           outputs: Callable[[Any, bool], Dict] = lambda result, content: {}):
    """Decorator: run fn as a child span of the current request's root, with LangSmith's
    @traceable. Outside a traced request (tracing off, not sampled, ingestion) fn is called
    directly. inputs(args) and outputs(result, content) build what the span shows; they
    must never return the raw question."""

    def decorate(fn):
        is_async = inspect.iscoroutinefunction(fn)
        built: List[Callable] = []

        def traceable_copy():
            if not built:
                import langsmith

                def mark_error(e: Exception) -> _Failed:
                    run = langsmith.get_current_run_tree()
                    if run is not None:
                        run.error = type(e).__name__          # the type, never the message
                    return _Failed(e)

                if is_async:
                    async def inner(*args, **kwargs):
                        try:
                            return await fn(*args, **kwargs)
                        except Exception as e:                # noqa: BLE001 - re-raised below
                            return mark_error(e)
                else:
                    def inner(*args, **kwargs):
                        try:
                            return fn(*args, **kwargs)
                        except Exception as e:                # noqa: BLE001 - re-raised below
                            return mark_error(e)
                functools.update_wrapper(inner, fn)            # same signature for the inputs

                def span_outputs(result):
                    if isinstance(result, _Failed):
                        return {}
                    return outputs(result, current_content())

                built.append(langsmith.traceable(
                    run_type=run_type, name=name, enabled=True,
                    process_inputs=inputs, process_outputs=span_outputs)(inner))
            return built[0]

        def prepared():
            trace = _current.get()
            if trace is None:
                return None, None
            try:
                return traceable_copy(), {"parent": trace.root, "client": _queued}
            except Exception as e:                # noqa: BLE001 - trace without this span
                _warn_once(f"span {name}", e)
                return None, None

        def unwrap(result):
            if isinstance(result, _Failed):
                raise result.error
            return result

        if is_async:
            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                copy, extra = prepared()
                if copy is None:
                    return await fn(*args, **kwargs)
                return unwrap(await copy(*args, langsmith_extra=extra, **kwargs))
        else:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                copy, extra = prepared()
                if copy is None:
                    return fn(*args, **kwargs)
                return unwrap(copy(*args, langsmith_extra=extra, **kwargs))
        return wrapper

    return decorate


# ---------------------------------------------------------------- feedback
def send_feedback(run_id: str, score: int, comment: Optional[str]) -> None:
    """A thumbs up (1) or down (0) from the demo page, as LangSmith feedback on the run.
    The comment is free text from the user: redacted (or dropped if the PII model isn't
    loaded) on the worker thread."""

    def job():
        note = redact_or_none(comment) if comment else None
        _real_client().create_feedback(run_id=run_id, key="user_thumbs", score=score,
                                       comment=note)
    _worker.submit("feedback", job)


# ---------------------------------------------------------------- ingestion
def record_ingest(filename: str, started_at: datetime, *, status: str, pages: int,
                  chunks: int, redactions: Dict[str, int], error: Optional[str]) -> None:
    """One trace per document of an ingestion CLI run: the filename (as in the retrieval
    spans), counts and timing. Never document text."""
    if not ENABLED:
        return
    end_time = datetime.now(timezone.utc)

    def job():
        from langsmith import RunTree
        run = RunTree(
            name="ingest_document", run_type="chain", project_name=PROJECT, ls_client=_queued,
            start_time=started_at, end_time=end_time, error=error, tags=["ingest"],
            inputs={"filename": filename},
            outputs={"status": status, "pages": pages, "chunks": chunks,
                     "redactions": dict(redactions)},
            extra={"metadata": {"trace_content": TRACE_CONTENT}})
        run.post()
    _worker.submit("ingest", job)
