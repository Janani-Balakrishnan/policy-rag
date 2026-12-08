"""
Retry policy for Gemini calls: a timeout on every attempt, at most one retry, then
(for the chat model only) one fallback model, all inside a deadline.

Two versions of the same policy:
- call_with_retry():         blocking, one request -> one result (embeddings)
- open_stream_with_retry():  async, for the streamed answer. An attempt succeeds when its
  FIRST token arrives; after that the stream is never retried or switched to another model,
  because the user has already seen part of the answer.

    main ──429/503/timeout──> wait (backoff + jitter) ──> retry ──429/503/timeout──> fallback
      ├─ 429 whose suggested retry delay is longer than the time left: retry skipped
      │  ("retry:skipped_quota" in the log), straight to the fallback
      └─ 400/401/403/anything else: raised at once, no retry, no fallback

Why our own loop instead of the SDK's HttpRetryOptions: we need to (1) shrink each attempt's
timeout to the time left before the request's deadline, (2) switch to another model after the
retry, and (3) record every attempt for the timing log. The SDK's retries do none of these.

This module knows nothing about the SDK's request format: the caller passes a function
`call(model, timeout_s)` that makes ONE HTTP request. That keeps it testable with fakes.
"""

import asyncio
import importlib
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import AsyncIterator, Awaitable, Callable, List, Optional, Tuple, TypeVar

from google.genai import errors as genai_errors

EMBED_TIMEOUT_S = float(os.getenv("EMBED_TIMEOUT_S", "10"))
# Streamed answers: how long to wait for the first token (per attempt), and then for each
# following chunk. Thinking models spend their thinking time before the first token.
# The first-token limit is per model, like the thinking level (eval/report.md, section 4):
# - main model (and its retry): 6 s. gemini-3.5-flash-lite at thinking "low" had TTFT p50
#   1.1 s and p95 2.0 s, so 6 s is 3x its p95; a request still silent then is better sent
#   again than waited on (one live trace showed a retry waiting the full 15 s);
# - fallback: 15 s. gemini-3.1-flash-lite's median was 3.8 s, and it is the last attempt:
#   cutting it short gains nothing but a 503.
LLM_FIRST_TOKEN_TIMEOUT_S = float(os.getenv("LLM_FIRST_TOKEN_TIMEOUT_S", "6"))
FALLBACK_FIRST_TOKEN_TIMEOUT_S = float(os.getenv("FALLBACK_FIRST_TOKEN_TIMEOUT_S", "15"))
LLM_STREAM_IDLE_TIMEOUT_S = float(os.getenv("LLM_STREAM_IDLE_TIMEOUT_S", "10"))
# Time kept for the fallback model (its first token AND its whole answer). The retry is
# skipped when it would leave the fallback less than this. Without it a slow main model and
# its retry could use up the deadline and leave the fallback about 1 s.
LLM_FALLBACK_RESERVE_S = float(os.getenv("LLM_FALLBACK_RESERVE_S", "20"))
# The whole /ask (retrieval + every Gemini attempt + streaming) must finish within this.
ASK_DEADLINE_S = float(os.getenv("ASK_DEADLINE_S", "45"))

# Only these mean "the same request may work if sent again": rate limited, overloaded, and
# 504 DEADLINE_EXCEEDED, which is Google reporting OUR timeout: the SDK sends the timeout to
# the server too (X-Server-Timeout), and the server usually gives up a moment before the
# client does. So in practice most timeouts arrive as 504, not as a client-side timeout.
# 400 (bad request), 401/403 (key) and 404 (model name) would fail the same way every time.
RETRYABLE_CODES = frozenset({429, 503, 504})
# Gemini refuses a server deadline under 10 s with 400 "Minimum allowed deadline is 10s".
SERVER_MIN_DEADLINE_S = 10
MAX_RETRIES = 1
BACKOFF_BASE_S = 0.5          # first retry waits 0.5-1.0 s; a second would wait 1-2 s
# Don't start an attempt with less time than this left: it could only time out.
MIN_ATTEMPT_S = 1.0
# Each attempt ends this long BEFORE the deadline, so its own timeout fires (and is logged
# as "timeout") before /ask's hard cap does. Without it the two race at the same instant.
DEADLINE_MARGIN_S = 0.5
RETRY_AFTER_S = 10            # what the 503 tells clients to wait

T = TypeVar("T")


def _timeout_errors() -> Tuple[type, ...]:
    """The exception a timed-out request raises. google-genai 3.x sends requests with httpx2,
    a fork of httpx whose classes are NOT subclasses of httpx's, so catching
    httpx.TimeoutException alone would miss every real timeout. Accept both, as the SDK does."""
    found = [TimeoutError]             # our own asyncio.timeout() around a stream read
    for module in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(module).TimeoutException)
        except ImportError:
            pass
    return tuple(found)


TIMEOUT_ERRORS = _timeout_errors()


class ModelBusy(Exception):
    """Every allowed attempt failed with a retryable error, or the deadline ran out."""

    def __init__(self, what: str, attempts: List["Attempt"]):
        super().__init__(f"{what}: " + ", ".join(a.describe() for a in attempts))
        self.attempts = attempts


@dataclass
class Attempt:
    """One HTTP request to Gemini, for the timing log. No prompt or answer text.
    Recorded when it STARTS (status "running"), so an attempt still in flight when the /ask
    deadline fires is logged too, as "cut"."""
    stage: str                # "embed" or "llm"
    label: str                # "main", "retry" or "fallback"
    status: str = "running"   # then "200", "503", "timeout", ...
    ms: float = 0.0
    started: float = field(default_factory=time.monotonic)
    model: Optional[str] = None
    # Wall-clock start, for the LangSmith attempt spans (app/tracing.py).
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def finish(self, status: str) -> None:
        self.status = status
        self.ms = round((time.monotonic() - self.started) * 1000, 1)

    def describe(self) -> str:
        if self.status.startswith("skipped"):        # never sent: no time to report
            return f"{self.label}:{self.status}"
        if self.status == "running":
            return f"{self.label}:cut:{(time.monotonic() - self.started) * 1000:.0f}ms"
        return f"{self.label}:{self.status}:{self.ms:.0f}ms"


@dataclass
class Budget:
    """The time and the attempt log of ONE request. /ask makes one and passes it to every
    Gemini call, so they share the deadline. deadline_s=None means no deadline (the CLI)."""
    deadline_s: Optional[float] = None
    attempts: List[Attempt] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def remaining(self) -> float:
        if self.deadline_s is None:
            return float("inf")
        return self.deadline_s - (time.monotonic() - self.started)

    def describe(self, stage: str) -> str:
        """e.g. "main:503:1204ms,retry:200:850ms" ("-" if the stage made no call)."""
        return ",".join(a.describe() for a in self.attempts if a.stage == stage) or "-"


def status_of(exc: BaseException) -> str:
    if isinstance(exc, TIMEOUT_ERRORS):
        return "timeout"
    if isinstance(exc, genai_errors.APIError):
        return str(exc.code)
    return type(exc).__name__          # e.g. ConnectError: a name, never the message


def is_retryable(exc: BaseException) -> bool:
    return (isinstance(exc, TIMEOUT_ERRORS)
            or (isinstance(exc, genai_errors.APIError) and exc.code in RETRYABLE_CODES))


def suggested_delay_s(exc: BaseException) -> Optional[float]:
    """Google's own "retry after" for a 429, from the RetryInfo detail of the error body,
    e.g. {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "20142s"}.
    None if the error carries none (or it can't be read)."""
    if not isinstance(exc, genai_errors.APIError) or not isinstance(exc.details, dict):
        return None
    for detail in (exc.details.get("error") or {}).get("details") or []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            try:
                return float(str(detail.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                return None
    return None


def _quota_outlasts_deadline(error: Optional[BaseException], budget: Budget) -> bool:
    """A 429 whose suggested delay is longer than the time left (e.g. a daily quota that
    resets in hours): retrying the same model before then can only fail again."""
    if not (isinstance(error, genai_errors.APIError) and error.code == 429):
        return False
    delay = suggested_delay_s(error)
    return delay is not None and delay > _usable(budget)


def _skip(stage: str, label: str, status: str, budget: Budget) -> None:
    attempt = Attempt(stage, label)
    attempt.finish(status)
    budget.attempts.append(attempt)


def backoff_s(retry_number: int, rand: Callable[[], float] = random.random) -> float:
    """Exponential backoff with jitter: base * 2^(n-1), plus up to as much again at random.
    The jitter spreads retries out, so many clients failing together don't retry together."""
    delay = BACKOFF_BASE_S * 2 ** (retry_number - 1)
    return delay + rand() * delay


def call_with_retry(call: Callable[[str, float], T], *, stage: str, model: str,
                    fallback_model: Optional[str], timeout_s: float, budget: Budget,
                    sleep: Callable[[float], None] = time.sleep,
                    rand: Callable[[], float] = random.random) -> T:
    """Run call(model, timeout) by the policy above and return its result.

    Raises the original error if it isn't retryable, or ModelBusy when every allowed attempt
    failed (or there was no time left for the next one). Each attempt's timeout is
    min(timeout_s, time left - DEADLINE_MARGIN_S), so retries can never run past the deadline.
    """
    retries = 0
    last_error = None
    for label, use_model in _plan(model, fallback_model):
        if label == "retry":
            if _quota_outlasts_deadline(last_error, budget):
                _skip(stage, label, "skipped_quota", budget)
                continue                 # straight to the fallback, if there is one
            retries += 1
            wait = backoff_s(retries, rand)
            if _usable(budget) - wait < MIN_ATTEMPT_S:
                break
            sleep(wait)
        # The fallback is another model with its own capacity: no need to wait first.
        time_left = _usable(budget)
        if time_left < MIN_ATTEMPT_S:
            break

        attempt = Attempt(stage, label)
        budget.attempts.append(attempt)
        try:
            result = call(use_model, min(timeout_s, time_left))
        except Exception as e:
            attempt.finish(status_of(e))
            if not is_retryable(e):
                raise
            last_error = e
            continue
        attempt.finish("200")
        return result

    raise ModelBusy(f"{stage} failed", [a for a in budget.attempts if a.stage == stage])


@dataclass
class OpenedStream:
    """A stream that has produced its first token."""
    model: str
    label: str                           # which attempt succeeded: main, retry or fallback
    first_text: str                      # "" if the model ended without any text
    rest: AsyncIterator[str]             # the following text chunks


async def open_stream_with_retry(
        open_stream: Callable[[str, float], Awaitable[AsyncIterator[str]]], *,
        model: str, fallback_model: Optional[str], first_token_timeout_s: float,
        reserve_s: float, budget: Budget,
        fallback_first_token_timeout_s: Optional[float] = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rand: Callable[[], float] = random.random) -> OpenedStream:
    """Open a streamed answer by the policy above.

    open_stream(model, time_left_s) starts ONE request and returns its text chunks. An
    attempt must deliver its first token within min(its limit, time left): main and retry
    use first_token_timeout_s, the fallback fallback_first_token_timeout_s (the same limit
    when None). A timeout, 429, 503 or 504 before that moves on to the retry, then the
    fallback.
    With a fallback model, the retry only runs if it would still leave the fallback
    reserve_s seconds. Raises the original error if it isn't retryable, else ModelBusy.
    """
    retries = 0
    last_error = None
    for label, use_model in _plan(model, fallback_model):
        if label == "retry":
            if _quota_outlasts_deadline(last_error, budget):
                _skip("llm", label, "skipped_quota", budget)
                continue                 # straight to the fallback
            retries += 1
            wait = backoff_s(retries, rand)
            left_after_wait = _usable(budget) - wait
            if left_after_wait < MIN_ATTEMPT_S:
                continue
            if fallback_model and left_after_wait - first_token_timeout_s < reserve_s:
                continue                 # keep the time for the fallback instead
            await sleep(wait)
        time_left = _usable(budget)
        if time_left < MIN_ATTEMPT_S:
            break

        limit = first_token_timeout_s
        if label == "fallback" and fallback_first_token_timeout_s is not None:
            limit = fallback_first_token_timeout_s
        attempt = Attempt("llm", label, model=use_model)
        budget.attempts.append(attempt)
        chunks = None
        try:
            async with asyncio.timeout(min(limit, time_left)):
                chunks = await open_stream(use_model, time_left)
                first = await _first_text(chunks)
        except Exception as e:
            attempt.finish(status_of(e))
            await close_stream(chunks)
            if not is_retryable(e):
                raise
            last_error = e
            continue
        except BaseException:            # cancelled (deadline, client gone): close, pass it on
            await close_stream(chunks)
            raise
        attempt.finish("200")            # ms = time to first token
        return OpenedStream(use_model, label, first, chunks)

    raise ModelBusy("llm failed", [a for a in budget.attempts if a.stage == "llm"])


async def _first_text(chunks: AsyncIterator[str]) -> str:
    """The first non-empty chunk; "" if the stream ends without text."""
    async for text in chunks:
        if text:
            return text
    return ""


async def close_stream(chunks: Optional[AsyncIterator[str]]) -> None:
    """Stop an upstream stream (closes its HTTP connection). Safe to call twice."""
    aclose = getattr(chunks, "aclose", None)
    if aclose is not None:
        await aclose()


def _plan(model: str, fallback_model: Optional[str]) -> List[Tuple[str, str]]:
    plan = [("main", model)] + [("retry", model)] * MAX_RETRIES
    if fallback_model:
        plan.append(("fallback", fallback_model))
    return plan


def _usable(budget: Budget) -> float:
    """Time an attempt may use: what's left, minus the margin before the deadline."""
    return budget.remaining() - DEADLINE_MARGIN_S
