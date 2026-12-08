"""
The answer pipeline shared by POST /ask/stream (SSE) and POST /ask (JSON).

    prepare()        retrieval + rerank + threshold. Runs BEFORE the response starts, so a
                     failure here is still a normal HTTP error (503 + Retry-After).
    answer_events()  async generator of (event, data):
                       sources  -> what is sent to the model, S1..Sn (empty on not-found)
                       token    -> text deltas (NOT_FOUND is held back, never sent)
                       done     -> answer, grounded, citations, timings, model, attempt log
                       error    -> a short safe message; the stream ends after it

/ask/stream sends these as Server-Sent Events; /ask reads them to the end and returns JSON,
so both always give the same answer.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple

from app import gemini_retry, prompting
from app.gemini_retry import Budget, ModelBusy
from app.retrieval import Candidate, Retrieval

log = logging.getLogger("policy_rag.ask")

BUSY_MESSAGE = "The model is busy, please try again"
FAILED_MESSAGE = "The language model request failed."
INTERRUPTED_MESSAGE = "The answer was interrupted, please try again"

# open_stream(model, prompt, time_left_s) -> async iterator of text chunks (one request).
OpenStream = Callable[[str, str, float], Awaitable[AsyncIterator[str]]]


@dataclass
class AskTrace:
    """What one /ask logs, filled in as it goes, so a failure still logs what happened.
    Numbers and labels only: never the question, the chunks or the answer."""
    timings_ms: dict = field(default_factory=dict)
    candidates: int = 0
    passed: int = 0
    model: Optional[str] = None
    tokens_sent: int = 0               # token events actually yielded
    stream: str = "-"                  # ok, not_found, busy, failed, interrupted,
                                       # idle_timeout, deadline, client_disconnected
    invalid_citations: int = 0


@dataclass
class Prepared:
    hits: List[Candidate]              # what goes to the model, best first
    scores: List[float]                # rerank scores of the top-k, for calibration
    sources: List[Dict]                # S1..Sn, same order as hits


def prepare(result: Retrieval, top_k: int, min_score: float, trace: AskTrace) -> Prepared:
    top = result.candidates[:top_k]
    hits = [c for c in top if c.rerank_score >= min_score]
    trace.timings_ms.update(result.timings_ms)
    trace.candidates, trace.passed = len(result.candidates), len(hits)
    return Prepared(hits=hits, scores=[round(c.rerank_score, 3) for c in top],
                    sources=prompting.sources_for(hits))


def not_found(reason: str) -> Dict:
    return {"answer": prompting.NOT_FOUND_MESSAGE, "grounded": False, "reason": reason,
            "citations": []}


async def answer_events(question: str, prepared: Prepared, budget: Budget, trace: AskTrace,
                        *, open_stream: OpenStream, model: str,
                        fallback_model: Optional[str]) -> AsyncIterator[Tuple[str, Dict]]:
    """See the module docstring. Never raises for model problems: they become an `error`
    event. The caller logs `trace` when the generator finishes (or is cancelled)."""
    yield "sources", {"sources": prepared.sources}

    if not prepared.hits:              # nothing relevant enough: the LLM is not called
        trace.stream = "not_found"
        yield "done", _done(not_found("below_threshold"), trace, budget)
        return

    prompt = prompting.build_prompt(question, prepared.hits)
    gate = prompting.NotFoundGate()
    shown: List[str] = []              # exactly the text sent as token events
    opened = None
    start = time.perf_counter()
    try:
        # Timeouts wrap single awaits only, never a `yield`: a timeout that fired while this
        # generator is paused at a yield would cancel the CONSUMER instead (PEP 789).
        async with asyncio.timeout(max(budget.remaining(), 0)):      # the /ask deadline
            opened = await gemini_retry.open_stream_with_retry(
                lambda m, left: open_stream(m, prompt, left),
                model=model, fallback_model=fallback_model,
                first_token_timeout_s=gemini_retry.LLM_FIRST_TOKEN_TIMEOUT_S,
                reserve_s=gemini_retry.LLM_FALLBACK_RESERVE_S, budget=budget)
        trace.model = opened.model
        trace.timings_ms["llm_first_token"] = _ms_since(start)

        text = opened.first_text
        while True:
            out = gate.feed(text)
            if out:
                shown.append(out)
                trace.tokens_sent += 1
                yield "token", {"text": out}
            if gate.not_found:
                break                      # the rest can only be more of a not-found reply
            # After the first token: each chunk within the idle timeout AND the deadline.
            try:
                async with asyncio.timeout(min(gemini_retry.LLM_STREAM_IDLE_TIMEOUT_S,
                                               max(budget.remaining(), 0))):
                    text = await anext(opened.rest)
            except StopAsyncIteration:
                break
        tail = gate.finish()
        if tail:
            shown.append(tail)
            trace.tokens_sent += 1
            yield "token", {"text": tail}

    except ModelBusy:
        trace.stream = "busy"
        yield "error", {"message": BUSY_MESSAGE, "retryable": True}
        return
    except TimeoutError:
        # Before the first token only the deadline can get here (open_stream_with_retry
        # handles first-token timeouts); after it, the idle timeout or the deadline.
        trace.stream = "deadline" if budget.remaining() <= 0 else "idle_timeout"
        yield "error", _error_after(shown)
        return
    except Exception as e:             # API errors, dropped connections...
        trace.stream = "failed" if opened is None else "interrupted"
        log.warning("llm stream failed: %s", gemini_retry.status_of(e))   # status only
        if opened is None:
            yield "error", {"message": FAILED_MESSAGE, "retryable": False}
        else:
            yield "error", _error_after(shown)
        return
    except (asyncio.CancelledError, GeneratorExit):
        trace.stream = "client_disconnected"
        raise
    finally:
        trace.timings_ms["llm"] = _ms_since(start)
        if opened is not None:
            await gemini_retry.close_stream(opened.rest)     # stops the Gemini stream

    answer = "".join(shown).strip()
    if gate.not_found or not answer:
        trace.stream = "not_found"
        yield "done", _done(not_found("model_not_found"), trace, budget)
        return

    citations, invalid = prompting.check_citations(answer, prepared.sources)
    trace.invalid_citations = invalid
    if invalid:
        log.warning("answer cited %d source id(s) that were not sent", invalid)
    trace.stream = "ok"
    yield "done", _done({"answer": answer, "grounded": bool(citations), "reason": None,
                         "citations": citations}, trace, budget)


def _error_after(shown: List[str]) -> Dict:
    """An error once text may have been shown: the client keeps it, marked as interrupted."""
    return {"message": INTERRUPTED_MESSAGE if shown else BUSY_MESSAGE, "retryable": True,
            "partial": bool(shown)}


def _done(body: Dict, trace: AskTrace, budget: Budget) -> Dict:
    return {**body, "model": trace.model, "timings_ms": dict(trace.timings_ms),
            "llm_calls": budget.describe("llm")}


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def log_trace(trace: AskTrace, budget: Budget, endpoint: str) -> None:
    """One line per question: stage timings in ms and every Gemini attempt as
    label:status:ms (e.g. llm_calls=main:503:1204ms,retry:200:850ms). Never any text."""
    t = trace.timings_ms
    stages = " ".join(f"{k}={t[k]}" for k in
                      ("embed", "vector", "keyword", "rerank", "llm_first_token", "llm")
                      if k in t)
    log.info("%s timings_ms %s candidates=%d passed=%d embed_calls=%s llm_calls=%s "
             "model=%s stream=%s tokens=%d invalid_citations=%d",
             endpoint, stages, trace.candidates, trace.passed, budget.describe("embed"),
             budget.describe("llm"), trace.model or "-", trace.stream, trace.tokens_sent,
             trace.invalid_citations)
