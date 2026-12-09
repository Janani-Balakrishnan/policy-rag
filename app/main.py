"""
Tiny RAG API with a real "not found" fallback.

Flow:
  POST /ingest  -> redact PII -> chunk -> embed (as documents) -> store in PostgreSQL
                   (the same pipeline as the PDF CLI: app/ingest.py)
  POST /ask/stream -> hybrid search (vector + keyword, RRF) over the documents the caller's
                   role may read -> cross-encoder rerank -> top RAG_TOP_K -> not-found gate:
                   best rerank score >= MIN_RERANK_SCORE OR best vector similarity >=
                   MIN_VECTOR_SIMILARITY -> if neither: fixed reply, LLM is NOT called
                   -> else: grounded prompt with sources S1..Sn -> Gemini, streamed as
                   Server-Sent Events (sources, token, done | error); NOT_FOUND is held back
                   and replaced by the fixed reply (app/answer.py, app/prompting.py)
  POST /ask     -> the same pipeline, read to the end and returned as one JSON object
  GET  /        -> the web app (React build from frontend/, see FRONTEND_DIR), strict CSP
  GET  /documents -> the documents the caller's role may read: metadata only
  POST /feedback -> thumbs up/down for a traced answer, sent to LangSmith (app/tracing.py)
  POST /search  -> DEBUG ONLY (ENABLE_SEARCH_ENDPOINT=true): the same retrieval, every score,
                   no LLM call
  GET  /healthz -> liveness probe   (process is alive; never waits for anything)
  GET  /readyz  -> readiness probe  (API key set, PII + reranker models loaded, database reachable)

Roles come from the X-User-Role header: a STAND-IN for real authentication (app/roles.py).
Documents and chunks live in PostgreSQL (app/db.py); retrieval is in app/retrieval.py.
Optional LangSmith tracing, redacted and sampled: app/tracing.py.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from typing import Literal
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional, Tuple

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.sse import EventSourceResponse, format_sse_event
from fastapi.staticfiles import StaticFiles
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import MutableHeaders

from app import (answer, db, embedding_rules, gemini_retry, pii, prompting, rerank, retrieval,
                 roles, tracing)
from app.answer import AskTrace, Prepared
from app.gemini_retry import Budget, ModelBusy
from app.prompting import NOT_FOUND_MESSAGE, NOT_FOUND_TOKEN  # noqa: F401  (re-exported)
from app.ingest import ingest_document

# Without this, INFO messages from the app's own loggers would go nowhere under uvicorn.
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_rag.ask")

# ---------------------------------------------------------------- config
# Chunks sent to the LLM: the best RAG_TOP_K after reranking, if the not-found gate passes.
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
# The not-found gate (app/answer.py gate_decision): answer if EITHER
#   the best cross-encoder score (a logit; higher = more relevant) >= MIN_RERANK_SCORE, OR
#   the best vector cosine similarity >= MIN_VECTOR_SIMILARITY (set above 1 to disable).
# PROVISIONAL: calibrated in Step 5 on only 32 golden questions, evaluated on the same ones.
# The vector value is fragile: it sits in a 0.006 gap between an answerable question (0.671)
# and an unanswerable one (0.677). Any rerank value from -1.46 to 2.50 gave the same result.
# Both depend on the embedding model and the reranker: re-calibrate when either changes.
MIN_RERANK_SCORE = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.0"))
MIN_VECTOR_SIMILARITY = float(os.getenv("RAG_MIN_VECTOR_SIMILARITY", "0.674"))
# Chosen in the Step 5 eval (eval/report.md): as faithful as the others, fastest first token.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
# Tried once when the main chat model still fails (429/503/timeout) after its retry.
# Set to "" to disable. Timeouts, retries and the deadline: app/gemini_retry.py.
CHAT_FALLBACK_MODEL = os.getenv("CHAT_FALLBACK_MODEL", "gemini-3.1-flash-lite")
# Low temperature: answers should stick to the sources, not be creative.
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))
# How much the chat model "thinks" before answering (minimal, low, medium, high).
# Set it to "" for the model's own default. Thinking time comes before the first token.
# Default "low": the configuration measured in the Step 5 eval (eval/report.md).
LLM_THINKING_LEVEL = os.getenv("LLM_THINKING_LEVEL", "low").strip()
# The fallback model's own level. Default "" (its model default): 3.1-flash-lite was evaluated
# only that way in Step 5, so "low" on it would be an untested combination.
FALLBACK_THINKING_LEVEL = os.getenv("FALLBACK_THINKING_LEVEL", "").strip()

# The built web app (frontend/, `npm run build`): index.html plus hashed files in static/.
# Same path locally and in the Docker image (/srv/frontend/dist, built in its own stage).
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR",
                              str(Path(__file__).resolve().parent.parent / "frontend" / "dist")))
STATIC_DIR = FRONTEND_DIR / "static"
# Vite names built files like index-B3x9_aQ1.js: the hash changes whenever the content does,
# so such a file can be cached for a year. index.html is never cached this way.
HASHED_ASSET = re.compile(r"^/static/.+-[A-Za-z0-9_-]{8,}\.(?:js|css|svg|png|woff2?)$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: connect to Postgres, make sure the schema exists, and start loading the PII
    and reranker models. Shutdown: close the pool.

    The engine is created here (not at import) so it belongs to the server's event loop.
    The models take seconds to load, so each loads in a worker thread in the background:
    the server starts immediately, /healthz answers at once, and /readyz reports "not ready"
    until both are in memory. Each is loaded once per process.
    """
    embedding_rules.current()                   # unknown EMBED_MODEL -> clear error, no start
    thinking_config()                           # unknown LLM_THINKING_LEVEL -> same
    thinking_config(FALLBACK_THINKING_LEVEL, "FALLBACK_THINKING_LEVEL")
    await asyncio.to_thread(tracing.warm_up)    # import the SDK now, not on the first request
    engine = db.make_engine(os.environ["DATABASE_URL"])
    await db.init_schema(engine)
    app.state.engine = engine
    app.state.sessionmaker = db.make_sessionmaker(engine)
    # /readyz looks at these tasks to tell "still loading" from "failed".
    pii_loading = asyncio.create_task(asyncio.to_thread(pii.get_analyzer))
    rerank_loading = asyncio.create_task(asyncio.to_thread(rerank.get_reranker))
    app.state.pii_loading, app.state.rerank_loading = pii_loading, rerank_loading
    yield
    await asyncio.wait([pii_loading, rerank_loading])   # a thread can't be cancelled; let it end
    # Send the last traces before the pod goes away (rolling deploy). Capped at
    # tracing.FLUSH_TIMEOUT_S (5 s), so a slow LangSmith can't hold up shutdown.
    await asyncio.to_thread(tracing.flush)
    await engine.dispose()


app = FastAPI(title="Tiny RAG demo", lifespan=lifespan)

# Demo page security: scripts, styles and requests only from this origin (no inline script,
# no CDN), and the page may not be framed (clickjacking). Plain ASGI middleware, so it never
# buffers a streamed response the way BaseHTTPMiddleware can.
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; "
                                "connect-src 'self'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
}


class SecurityHeaders:
    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        page_or_asset = scope["path"] == "/" or scope["path"].startswith("/static/")

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if HASHED_ASSET.match(scope["path"]):
                    # Content-hashed name: a new build gets a new name, so keep it forever.
                    headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
                elif page_or_asset:
                    # index.html (and anything unhashed): revalidate every time (a cheap 304
                    # via ETag), so a deploy is picked up at once and points at the new files.
                    headers.setdefault("Cache-Control", "no-cache")
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(SecurityHeaders)
# check_dir=False: the app still starts when the frontend has not been built.
app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """One database session per request, closed when the request ends."""
    async with request.app.state.sessionmaker() as session:
        yield session


@app.exception_handler(ModelBusy)
def model_busy_handler(request: Request, exc: ModelBusy):
    """Every attempt failed with 429/503/timeout, or the /ask deadline ran out: tell the
    client to come back later. A short fixed message: no stack trace, no upstream details."""
    return JSONResponse(status_code=503,
                        headers={"Retry-After": str(gemini_retry.RETRY_AFTER_S)},
                        content={"detail": "The model is busy, please try again"})


@app.exception_handler(db.ZeroEmbeddingError)
def zero_embedding_handler(request: Request, exc: db.ZeroEmbeddingError):
    """The embedding model answered, but with an empty vector: 502 Bad Gateway (the upstream
    response was unusable). No Retry-After: the same text would likely fail the same way.
    The log line names chunks and pages, never any text."""
    log.warning("rejected an empty embedding: %s", exc)
    return JSONResponse(status_code=502,
                        content={"detail": "The embedding service returned an empty vector; "
                                           "nothing was searched or stored."})


@app.exception_handler(genai_errors.APIError)
def gemini_error_handler(request: Request, exc: genai_errors.APIError):
    """A Gemini error that retrying won't fix (400, 401, 403, 404...): still a 503, since
    the problem is upstream, but WITHOUT Retry-After, because waiting won't help."""
    return JSONResponse(status_code=503,
                        content={"detail": "The language model request failed.",
                                 "upstream_status": exc.code})

# ---------------------------------------------------------------- Gemini calls
_client = None


def _gemini():
    global _client
    if _client is None:
        from google import genai
        # vertexai=False: always use the Gemini Developer API (AI Studio key), even if
        # GOOGLE_GENAI_USE_VERTEXAI is set in the environment for another project.
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], vertexai=False)
    return _client


def normalise(m: np.ndarray) -> np.ndarray:
    """Scale each row to length 1. A row shorter than db.MIN_EMBEDDING_NORM becomes exactly
    zero instead: scaling it up would turn rounding noise into a random unit vector, and the
    callers (ingest_document, embed_query) could no longer see that it was empty."""
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    empty = ~(norms >= db.MIN_EMBEDDING_NORM)           # NaN counts as empty
    return np.where(empty, 0.0, m / np.where(empty, 1.0, norms)).astype(np.float32)


def _timeout(seconds: float):
    """Per-request HTTP options. The SDK takes the timeout in MILLISECONDS (never 0, which
    it would read as "no timeout") and also sends it to Google as X-Server-Timeout. Google
    rejects a server deadline under 10 s with a 400, which would end the request at once
    when the /ask deadline has cut an attempt short. So the header gets at least 10 s, and
    the client-side timeout still stops the request at the shorter limit."""
    from google.genai import types
    server_s = max(gemini_retry.SERVER_MIN_DEADLINE_S, math.ceil(seconds))
    return types.HttpOptions(timeout=max(1, int(seconds * 1000)),
                             headers={"X-Server-Timeout": str(server_s)})


def embed(texts: List[str], task_type: str, budget: Optional[Budget] = None) -> np.ndarray:
    """Embed texts with Gemini. task_type: RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY.

    Callers pass text already formatted for the model (embedding_rules: document() for
    chunks, query() for questions). task_type is sent only to models that use it.

    Gemini only normalises its full-size output; a shortened one (EMBED_DIM < 3072)
    must be normalised here. Cosine scores don't depend on length, but unit vectors
    keep stored data consistent and allow inner product (<#>) later.

    Each text is wrapped in its own Content. gemini-embedding-2 is multimodal: a plain list
    of strings is read as the parts of ONE input and comes back as ONE combined vector.
    One Content per text gives one vector per text. /ask uses this same path.

    Timeout EMBED_TIMEOUT_S and one retry (app/gemini_retry.py), but NO fallback model:
    another model's vectors would not be comparable with the stored ones.
    budget: the request's deadline and attempt log; None (the CLI) means no deadline.
    """
    from google.genai import types
    rules = embedding_rules.current()
    contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]

    def one_request(model: str, timeout_s: float):
        return _gemini().models.embed_content(
            model=model,
            contents=contents,
            # Ask for exactly the length of the pgvector column, so they can't drift apart.
            config=types.EmbedContentConfig(
                task_type=task_type if rules.send_task_type else None,
                output_dimensionality=db.EMBED_DIM,
                http_options=_timeout(timeout_s)),
        )

    result = gemini_retry.call_with_retry(
        one_request, stage="embed", model=embedding_rules.EMBED_MODEL, fallback_model=None,
        timeout_s=gemini_retry.EMBED_TIMEOUT_S, budget=budget or Budget())
    return normalise(np.array([e.values for e in result.embeddings], dtype=np.float32))


def thinking_level_for(model: str) -> str:
    """The thinking level for one request: the fallback's own level when the request goes to
    the fallback model, else the main one. If both settings name the same model, the main
    level wins (the request can't tell main from fallback apart then)."""
    if CHAT_FALLBACK_MODEL and model == CHAT_FALLBACK_MODEL and model != CHAT_MODEL:
        return FALLBACK_THINKING_LEVEL
    return LLM_THINKING_LEVEL


def thinking_config(level: Optional[str] = None, setting: str = "LLM_THINKING_LEVEL"):
    """None (model default) or a ThinkingConfig. An unknown level stops startup.
    level: defaults to LLM_THINKING_LEVEL; setting names the env var in the error."""
    from google.genai import types
    if level is None:
        level = LLM_THINKING_LEVEL
    if not level:
        return None
    # Checked against the enum's members: the SDK itself accepts unknown values with only
    # a warning, and the API would then reject every request.
    known = [m.value.lower() for m in types.ThinkingLevel
             if m is not types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED]
    if level.lower() not in known:
        raise ValueError(f"{setting}={level!r} is not one of {known}")
    return types.ThinkingConfig(thinking_level=types.ThinkingLevel(level.upper()))


async def stream_llm(model: str, prompt: str, time_left_s: float) -> AsyncIterator[str]:
    """Start ONE streamed request and return its text chunks.

    The async client (httpx2) is used so that closing the stream, or cancelling the task
    (deadline, client disconnect), closes the HTTP connection and Gemini stops generating.
    First-token and idle timeouts are enforced by the caller (app/answer.py); the HTTP
    timeout here is only a backstop, set to the time left. On a stream, Google applies
    X-Server-Timeout to the WHOLE response, so it must be the time left too, not 15 s.
    """
    from google.genai import types
    backstop_s = min(time_left_s, gemini_retry.ASK_DEADLINE_S)   # time_left may be inf
    responses = await _gemini().aio.models.generate_content_stream(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=LLM_TEMPERATURE, max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
            thinking_config=thinking_config(thinking_level_for(model)),
            http_options=_timeout(backstop_s)),
    )
    return _texts(responses)


async def _texts(responses) -> AsyncIterator[str]:
    try:
        async for response in responses:
            text = _answer_text(response)
            if text:
                yield text
    finally:
        await gemini_retry.close_stream(responses)


def _answer_text(response) -> str:
    """The visible answer text of one streamed chunk: text parts that aren't thoughts.
    (response.text would warn about the non-text parts thinking models send.)"""
    if not response.candidates:
        return ""
    content = response.candidates[0].content
    parts = (content.parts if content else None) or []
    return "".join(p.text for p in parts if p.text and not p.thought)


# ---------------------------------------------------------------- API
class IngestRequest(BaseModel):
    source: str = Field(..., description="Document name, used for citations")
    text: str
    allowed_roles: List[str] = Field(default_factory=lambda: ["all"], min_length=1,
                                     description="Who may read it; default: everyone")


class AskRequest(BaseModel):
    question: str


# Embedding calls are blocking (sync SDK): they run in worker threads (asyncio.to_thread),
# so one slow API call doesn't stall every other request on the event loop.

@app.post("/ingest")
async def ingest(req: IngestRequest, session: AsyncSession = Depends(get_session)):
    """Plain text is treated as a one-page document and goes through the same pipeline
    (and the same PII redaction) as the PDFs."""
    try:
        report = await ingest_document(
            session, filename=req.source, pages=[req.text],
            content_hash=hashlib.sha256(req.text.encode("utf-8")).hexdigest(),
            allowed_roles=req.allowed_roles, embed_fn=embed)
    except ValueError as e:                              # no text, or a duplicate under a new name
        raise HTTPException(status_code=400, detail=str(e))
    return {"source": req.source, "status": report.status, "chunks": report.chunks,
            "redactions": dict(report.redactions), "total_chunks": await db.count_chunks(session)}


# ---------------------------------------------------------------- retrieval + roles
def caller_role(x_user_role: str = Header(default=roles.DEFAULT_ROLE)) -> str:
    """The role name, for the trace (caller_tags has already rejected unknown roles)."""
    return x_user_role


def caller_tags(x_user_role: str = Header(default=roles.DEFAULT_ROLE)) -> Tuple[str, ...]:
    """The document tags the caller may read, from the X-User-Role header (default "all").
    A STAND-IN for real authentication: see app/roles.py."""
    try:
        return roles.tags_for(x_user_role)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@tracing.traced("embed_question", "embedding",
                outputs=lambda vector, content: {"dimensions": len(vector)})
def embed_query(question: str, budget: Optional[Budget] = None) -> np.ndarray:
    """The question as the embedding model wants it (prefixed for gemini-embedding-2).
    An empty vector is refused here: searching with it would compare against NaN
    (see db.MIN_EMBEDDING_NORM). The handler turns it into a clean 502."""
    vector = embed([embedding_rules.current().query(question)], "RETRIEVAL_QUERY", budget)[0]
    if db.zero_rows(vector):
        raise db.ZeroEmbeddingError("the embedding model returned an empty vector for the question")
    return vector


def rerank_scores(question: str, texts: List[str]) -> List[float]:
    return rerank.rerank(question, texts)


@tracing.traced("rerank", "chain", inputs=lambda args: {"candidates": len(args["texts"])},
                outputs=lambda scores, content: {"scores": [round(s, 3) for s in scores]})
def traced_rerank(question: str, texts: List[str]) -> List[float]:
    """The rerank span. rerank_scores is looked up when called, so tests can replace it."""
    return rerank_scores(question, texts)


async def run_retrieval(session: AsyncSession, question: str, tags: Tuple[str, ...],
                        budget: Budget) -> retrieval.Retrieval:
    # embed_query / rerank_scores are looked up when called, so tests can replace them.
    return await retrieval.retrieve(session, question, tags,
                                    embed_query=lambda q: embed_query(q, budget),
                                    rerank=traced_rerank)


async def prepare_answer(question: str, session: AsyncSession, tags: Tuple[str, ...],
                         budget: Budget, trace: AskTrace) -> Prepared:
    result = await run_retrieval(session, question, tags, budget)
    return answer.prepare(result, TOP_K, MIN_RERANK_SCORE, MIN_VECTOR_SIMILARITY, trace)


def answer_events(question: str, prepared: Prepared, budget: Budget, trace: AskTrace):
    # stream_llm is looked up when called, so tests can replace it.
    return answer.answer_events(
        question, prepared, budget, trace,
        open_stream=lambda model, prompt, left: stream_llm(model, prompt, left),
        model=CHAT_MODEL, fallback_model=CHAT_FALLBACK_MODEL or None)


# ---------------------------------------------------------------- tracing (app/tracing.py)
def start_trace(endpoint: str, role: str) -> Optional[tracing.RequestTrace]:
    return tracing.start_request(endpoint, {
        "role": role, "prompt_version": prompting.PROMPT_VERSION,
        "thinking_level": LLM_THINKING_LEVEL or "default",
        "fallback_thinking_level": FALLBACK_THINKING_LEVEL or "default"})


def error_reason(e: BaseException) -> str:
    """Why a request failed, for the trace: a kind and a status, never an error message."""
    if isinstance(e, (TimeoutError, ModelBusy)):
        return "busy: deadline" if isinstance(e, TimeoutError) else "busy: model unavailable"
    return f"failed: {gemini_retry.status_of(e)}"


def finish_trace(rt: Optional[tracing.RequestTrace], question: str, trace: AskTrace,
                 budget: Budget, outcome: Dict) -> None:
    """End the request's root run with everything known by now. outcome holds "done" (the
    done event) or "error" (the reason). Never raises: tracing can't break a request."""
    if rt is None:
        return
    try:
        done = outcome.get("done") or {}
        error = outcome.get("error")
        if error is None and trace.stream not in ("ok", "not_found", "-"):
            error = trace.stream                         # e.g. client_disconnected
        found = bool(done) and done.get("reason") is None
        metadata = {
            "model": trace.model, "gate": trace.gate, "stream": trace.stream,
            "reason": done.get("reason"), "grounded": done.get("grounded"),
            "citations": len(done.get("citations") or []),
            "invalid_citations": trace.invalid_citations,
            "candidates": trace.candidates, "passed": trace.passed,
            "tokens_sent": trace.tokens_sent, "timings_ms": dict(trace.timings_ms),
            "llm_calls": budget.describe("llm"), "embed_calls": budget.describe("embed")}
        tags = [f"model:{trace.model or 'none'}", f"prompt:{prompting.PROMPT_VERSION}",
                f"gate:{trace.gate}"]
        now = time.monotonic()
        attempts = [tracing.LlmAttempt(
            a.label, a.model, a.status,
            a.ms if a.status != "running" else round((now - a.started) * 1000, 1),
            a.started_at) for a in budget.attempts if a.stage == "llm"]
        t = trace.timings_ms
        stream_ms = (t["llm"] - t["llm_first_token"]
                     if "llm" in t and "llm_first_token" in t else None)
        tracing.finish_request(rt, question=question,
                               answer=done.get("answer") if found else None,
                               metadata=metadata, tags=tags, attempts=attempts,
                               stream_ms=stream_ms, error=error)
    except Exception as e:                               # noqa: BLE001
        tracing._warn_once("finish", e)


async def traced_events(question: str, prepared: Prepared, budget: Budget, trace: AskTrace,
                        rt: Optional[tracing.RequestTrace], outcome: Dict):
    """answer_events, with the run id added to `done` (null when not traced) and the
    outcome noted for finish_trace."""
    async for event, data in answer_events(question, prepared, budget, trace):
        if event == "done":
            data = {**data, "run_id": rt.run_id if rt else None}
            outcome["done"] = data
        elif event == "error":
            outcome["error"] = f"{trace.stream}: {data['message']}"   # fixed messages only
        yield event, data


@app.post("/ask/stream")
async def ask_stream(req: AskRequest, session: AsyncSession = Depends(get_session),
                     tags: Tuple[str, ...] = Depends(caller_tags),
                     role: str = Depends(caller_role)):
    """Server-Sent Events: sources, token..., then done or error (see app/answer.py).

    Retrieval runs BEFORE the response starts, so its failures are still a plain 503 with
    Retry-After. After that the status is 200 and problems arrive as an `error` event.
    If the client disconnects, Starlette cancels the generator; answer_events() then closes
    the Gemini stream and the log line says stream=client_disconnected.
    """
    budget = Budget(gemini_retry.ASK_DEADLINE_S)
    trace = AskTrace()
    rt = start_trace("ask_stream", role)
    outcome: Dict = {}
    try:
        async with asyncio.timeout(budget.deadline_s):
            prepared = await prepare_answer(req.question, session, tags, budget, trace)
    except BaseException as e:
        answer.log_trace(trace, budget, "ask_stream")
        finish_trace(rt, req.question, trace, budget, {"error": error_reason(e)})
        if isinstance(e, TimeoutError):
            raise ModelBusy("ask deadline", budget.attempts) from None
        raise

    async def sse() -> AsyncIterator[bytes]:
        try:
            async for event, data in traced_events(req.question, prepared, budget, trace,
                                                   rt, outcome):
                yield format_sse_event(data_str=json.dumps(data), event=event)
        finally:
            answer.log_trace(trace, budget, "ask_stream")
            finish_trace(rt, req.question, trace, budget, outcome)

    # no-cache + X-Accel-Buffering: proxies (nginx) must pass each event on at once.
    return EventSourceResponse(sse(), headers={"Cache-Control": "no-cache",
                                               "X-Accel-Buffering": "no"})


@app.post("/ask")
async def ask(req: AskRequest, session: AsyncSession = Depends(get_session),
              tags: Tuple[str, ...] = Depends(caller_tags), role: str = Depends(caller_role)):
    """The same pipeline as /ask/stream, read to the end: the answer is identical."""
    budget = Budget(gemini_retry.ASK_DEADLINE_S)
    trace = AskTrace()
    rt = start_trace("ask", role)
    outcome: Dict = {}
    try:
        # The hard cap; each Gemini attempt is already cut to the time left.
        async with asyncio.timeout(budget.deadline_s):
            prepared = await prepare_answer(req.question, session, tags, budget, trace)
            events = [e async for e in traced_events(req.question, prepared, budget, trace,
                                                     rt, outcome)]
    except BaseException as e:
        outcome.setdefault("error", error_reason(e))
        if isinstance(e, TimeoutError):
            raise ModelBusy("ask deadline", budget.attempts) from None
        raise
    finally:                     # logged and traced on every outcome, including a 503
        answer.log_trace(trace, budget, "ask")
        finish_trace(rt, req.question, trace, budget, outcome)
    return json_answer(events, prepared)


def json_answer(events: List[Tuple[str, Dict]], prepared: Prepared):
    """Turn the events into the /ask JSON body (or a 503 if the stream ended in error)."""
    event, data = events[-1]
    if event == "error":
        if data["retryable"]:
            raise ModelBusy("llm stream", [])
        return JSONResponse(status_code=503, content={"detail": data["message"]})
    found = data["reason"] is None
    return {
        "answer": data["answer"],
        "sources": [f"{s['filename']} p.{s['page']}" for s in prepared.sources] if found else [],
        "citations": data["citations"],
        "scores": prepared.scores,           # returned every time, to calibrate
        "grounded": data["grounded"],
        "reason": data["reason"],
        "gate": data["gate"],                # which side of the not-found gate decided
        "model": data["model"],
        "run_id": data["run_id"],            # LangSmith run, for POST /feedback (or null)
    }


# ---------------------------------------------------------------- feedback
def require_tracing() -> None:
    """/feedback only exists when tracing is on: 404 otherwise, before the body is read."""
    if not tracing.ENABLED:
        raise HTTPException(status_code=404, detail="Not Found")


class FeedbackRequest(BaseModel):
    run_id: uuid.UUID                     # the run_id from the done event / the /ask JSON
    score: Literal[0, 1]                  # 1 = thumbs up, 0 = thumbs down
    comment: Optional[str] = Field(default=None, max_length=500)


@app.post("/feedback", status_code=202, dependencies=[Depends(require_tracing)])
def feedback(req: FeedbackRequest):
    """Queued for LangSmith; 202 = accepted, not yet delivered. Any well-formed run id is
    accepted: they are random, only shown to the person who asked, and with several
    replicas a list of issued ids would live on a different pod."""
    tracing.send_feedback(str(req.run_id), req.score, req.comment)
    return {"status": "accepted"}


@app.get("/", include_in_schema=False)
def web_app():
    """The React app's index.html; its JS and CSS are hashed files under /static/ (the CSP
    forbids inline scripts and styles, and the build emits none)."""
    index = FRONTEND_DIR / "index.html"
    if not index.is_file():
        return PlainTextResponse("Frontend not built: run `npm ci && npm run build` in frontend/ "
                                 "(the Docker image builds it).", status_code=503)
    return FileResponse(index, media_type="text/html")


@app.get("/documents")
async def documents(session: AsyncSession = Depends(get_session),
                    tags: Tuple[str, ...] = Depends(caller_tags)):
    """The documents the caller's role may read (X-User-Role), for the document library.
    Metadata only (file, pages, chunks, roles): never any text."""
    return {"documents": await db.list_documents(session, tags)}


# ---------------------------------------------------------------- debug search
def require_search_endpoint() -> None:
    """/search exposes chunk text and every score: a debugging tool for local development
    and Step 5 evaluation. It MUST stay off in production (ENABLE_SEARCH_ENDPOINT unset).
    When off it answers 404, as if it didn't exist. Read per request, so tests can toggle it."""
    if os.getenv("ENABLE_SEARCH_ENDPOINT", "false").strip().lower() != "true":
        raise HTTPException(status_code=404, detail="Not Found")


class SearchRequest(BaseModel):
    question: str


# The flag check is a route dependency, so it runs before anything else: a disabled endpoint
# answers 404 even to a request with a bad role header.
@app.post("/search", dependencies=[Depends(require_search_endpoint)])
async def search(req: SearchRequest, session: AsyncSession = Depends(get_session),
                 tags: Tuple[str, ...] = Depends(caller_tags)):
    """What /ask would retrieve, with every score; never calls the LLM."""
    budget = Budget(gemini_retry.ASK_DEADLINE_S)
    result = await run_retrieval(session, req.question, tags, budget)
    gate = answer.gate_decision(result, TOP_K, MIN_RERANK_SCORE, MIN_VECTOR_SIMILARITY)
    candidates = result.candidates_as_dicts()
    for position, c in enumerate(candidates, start=1):
        c["rerank_position"] = position
        c["sent_to_llm"] = position <= TOP_K and gate != "both_failed"
    return {"question": req.question, "role_tags": list(tags),
            "top_k": TOP_K, "min_rerank_score": MIN_RERANK_SCORE,
            "min_vector_similarity": MIN_VECTOR_SIMILARITY,
            "top_vector_similarity": result.top_vector_similarity, "gate": gate,
            "rerank_max_tokens": rerank.MAX_TOKENS,
            "timings_ms": result.timings_ms, "embed_calls": budget.describe("embed"),
            "candidates": candidates}


@app.get("/healthz")
def healthz():
    return {"status": "alive"}


@app.get("/readyz")
async def readyz(request: Request):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")
    for name, is_loaded, loading in [
            ("PII model", pii.is_loaded, request.app.state.pii_loading),
            ("reranker model", rerank.is_loaded, request.app.state.rerank_loading)]:
        if not is_loaded():
            failed = loading.done() and loading.exception() is not None
            raise HTTPException(status_code=503,
                                detail=f"{name} failed to load" if failed else f"{name} loading")
    try:
        async with request.app.state.sessionmaker() as session:
            await session.execute(text("SELECT 1"))
            chunks = await db.count_chunks(session)
    except Exception:
        # Don't echo the exception: driver errors can include the host and user.
        raise HTTPException(status_code=503, detail="database not reachable")
    return {"status": "ready", "chunks": chunks}
