"""
Retry policy for Gemini calls: a timeout on every attempt, at most one retry, then
(for the chat model only) one fallback model, all inside a deadline.

    main ──429/503/timeout──> wait (backoff + jitter) ──> retry ──429/503/timeout──> fallback
      └─ 400/401/403/anything else: raised at once, no retry, no fallback

Why our own loop instead of the SDK's HttpRetryOptions: we need to (1) shrink each attempt's
timeout to the time left before the request's deadline, (2) switch to another model after the
retry, and (3) record every attempt for the timing log. The SDK's retries do none of these.

This module knows nothing about the SDK's request format: the caller passes a function
`call(model, timeout_s)` that makes ONE HTTP request. That keeps it testable with fakes.
"""

import importlib
import os
import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, TypeVar

from google.genai import errors as genai_errors

EMBED_TIMEOUT_S = float(os.getenv("EMBED_TIMEOUT_S", "10"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "30"))
# The whole /ask (retrieval + every Gemini attempt) must finish within this.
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
    found = []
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

    def finish(self, status: str) -> None:
        self.status = status
        self.ms = round((time.monotonic() - self.started) * 1000, 1)

    def describe(self) -> str:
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
    plan = [("main", model)] + [("retry", model)] * MAX_RETRIES
    if fallback_model:
        plan.append(("fallback", fallback_model))

    retries = 0
    for label, use_model in plan:
        if label == "retry":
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
            continue
        attempt.finish("200")
        return result

    raise ModelBusy(f"{stage} failed", [a for a in budget.attempts if a.stage == stage])


def _usable(budget: Budget) -> float:
    """Time an attempt may use: what's left, minus the margin before the deadline."""
    return budget.remaining() - DEADLINE_MARGIN_S
