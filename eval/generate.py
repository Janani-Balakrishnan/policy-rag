"""
Stage D: generate answers for golden questions with one model and one setting.

The prompt is built exactly as the API builds it (retrieval, the not-found gate (c),
prompting.build_prompt), but the model is called here directly, so that:
  - each run uses exactly one model: no retry to another model, no fallback;
  - a daily-quota 429 STOPS the run cleanly (progress is in the cache; a rerun resumes);
  - time to first token and total time are measured per request.

Each answer is cached under a hash of (model, thinking, temperature, max output tokens, full
prompt). Two runs that send the identical prompt with identical settings share one request:
e.g. the gate-bypassed run reuses the answers for questions whose gate passed anyway.
"""

import asyncio
import statistics
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional

from app import prompting
from eval import quota
from eval.cache import DiskCache, cache_key


@dataclass(frozen=True)
class Settings:
    model: str
    thinking: str               # "default" (no thinking config) or a level, e.g. "low"
    temperature: float
    max_output_tokens: int
    # Repeat index for stability runs: sample 1, 2, 3 are separate requests for the same
    # prompt. 0 (normal runs) is left out of the key, so existing cached answers stay valid.
    sample: int = 0

    def key(self, prompt: str) -> str:
        extra = {"sample": self.sample} if self.sample else {}
        return cache_key(kind="answer", model=self.model, thinking=self.thinking,
                         temperature=self.temperature,
                         max_output_tokens=self.max_output_tokens, prompt=prompt, **extra)


@dataclass
class Item:
    """One question, ready to send."""
    id: str
    gate: str                   # rerank | vector | both | both_failed | bypassed
    prompt: Optional[str]       # None: the gate said not-found, nothing is sent
    sources: List[Dict]         # S1..Sn sent with the prompt


def prompt_version(rules: str = None) -> str:
    """A short hash of the prompt rules. Run files are named with it, so answers from an
    older prompt are kept beside the new ones instead of being overwritten."""
    import hashlib
    return hashlib.sha256((rules if rules is not None else prompting.RULES)
                          .encode("utf-8")).hexdigest()[:8]


class DailyQuotaExhausted(Exception):
    pass


# call(settings, prompt) -> {"raw": str, "ttft_ms": float, "total_ms": float, "usage": {...}}
Call = Callable[[Settings, str], Awaitable[Dict]]


def finish(raw: str, sources: List[Dict]) -> Dict:
    """Apply the API's own rules to the model's raw text: NOT_FOUND (also with trailing
    text) means not-found; citations are checked against the sources that were sent."""
    gate = prompting.NotFoundGate()
    shown = gate.feed(raw) + gate.finish()
    answer = shown.strip()
    if gate.not_found or not answer:
        return {"answer": prompting.NOT_FOUND_MESSAGE, "not_found": "model",
                "citations": [], "invalid_citations": 0, "grounded": False}
    citations, invalid = prompting.check_citations(answer, sources)
    return {"answer": answer, "not_found": None, "citations": [c["id"] for c in citations],
            "invalid_citations": invalid, "grounded": bool(citations)}


def record_for(item: Item, result: Optional[Dict], cached: bool) -> Dict:
    base = {"id": item.id, "gate": item.gate, "sources": item.sources}
    if result is None:                               # the gate decided: no request
        return {**base, "answer": prompting.NOT_FOUND_MESSAGE, "not_found": "gate",
                "citations": [], "invalid_citations": 0, "grounded": False,
                "ttft_ms": None, "total_ms": None, "cached": False, "usage": None}
    return {**base, **finish(result["raw"], item.sources), "ttft_ms": result["ttft_ms"],
            "total_ms": result["total_ms"], "usage": result.get("usage"), "cached": cached}


@dataclass
class RunOutcome:
    records: List[Dict] = field(default_factory=list)
    requests: int = 0                       # sent in this run (failed ones included)
    stopped: Optional[str] = None           # why the run stopped early, if it did
    remaining: List[str] = field(default_factory=list)    # ids still to answer


def planned_requests(items: List[Item], settings: Settings, cache: DiskCache) -> int:
    return sum(1 for i in items if i.prompt is not None and cache.get(settings.key(i.prompt)) is None)


async def run(items: List[Item], settings: Settings, call: Call, *, cache: DiskCache,
              ledger: quota.Ledger, throttle: quota.Throttle, daily_left: int,
              minute_retry_wait_s: float = 60.0, sleep=asyncio.sleep) -> RunOutcome:
    """Answer every item, from the cache where possible. Stops cleanly, without losing
    anything, on a daily-quota 429 or when `daily_left` requests have been used."""
    out = RunOutcome()
    for n, item in enumerate(items):
        if item.prompt is None:
            out.records.append(record_for(item, None, cached=False))
            continue
        key = settings.key(item.prompt)
        cached = cache.get(key)
        if cached is not None:
            out.records.append(record_for(item, cached, cached=True))
            continue
        if out.requests >= daily_left:
            out.stopped = f"local daily budget for {settings.model} used up"
            out.remaining = [i.id for i in items[n:] if i.prompt is not None
                             and cache.get(settings.key(i.prompt)) is None]
            return out

        result = None
        for attempt in (1, 2):              # a per-MINUTE 429 is waited out once
            await throttle.wait()
            out.requests += 1
            try:
                result = await call(settings, item.prompt)
                ledger.record(settings.model, "200")
                break
            except Exception as exc:        # noqa: BLE001 - classified below
                status = str(getattr(exc, "code", type(exc).__name__))
                ledger.record(settings.model, status)
                if quota.is_daily_quota_error(exc):
                    out.stopped = f"daily quota exhausted for {settings.model} (429)"
                    out.remaining = [i.id for i in items[n:] if i.prompt is not None
                                     and cache.get(settings.key(i.prompt)) is None]
                    return out
                if status == "429" and attempt == 1:
                    await sleep(minute_retry_wait_s)
                    continue
                out.records.append({"id": item.id, "gate": item.gate, "sources": item.sources,
                                    "error": status})
                break
        if result is not None:
            cache.put(key, result)
            out.records.append(record_for(item, result, cached=False))
    return out


def summary(records: List[Dict], requests: int) -> str:
    answered = [r for r in records if "error" not in r and not r["not_found"]]
    nf_gate = sum(1 for r in records if r.get("not_found") == "gate")
    nf_model = sum(1 for r in records if r.get("not_found") == "model")
    errors = sum(1 for r in records if "error" in r)
    ttft = [r["ttft_ms"] for r in records if r.get("ttft_ms") is not None]
    total = [r["total_ms"] for r in records if r.get("total_ms") is not None]
    grounded = sum(1 for r in answered if r["grounded"])

    def med(values):
        return f"{statistics.median(values) / 1000:.1f}s" if values else "-"

    return (f"answered {len(answered)}, not-found {nf_gate + nf_model} (gate {nf_gate}, "
            f"model {nf_model}), grounded {grounded}/{len(answered)}, errors {errors}, "
            f"median TTFT {med(ttft)}, median total {med(total)}, requests used {requests}")


# ---------------------------------------------------------------- the real model call
def make_call(client, timeout_s: float = 60.0) -> Call:
    """One streamed request with the google-genai async client. Same settings as the API
    (app/main.py stream_llm), but model and thinking come from Settings."""
    from google.genai import types

    async def call(settings: Settings, prompt: str) -> Dict:
        thinking = None
        if settings.thinking != "default":
            thinking = types.ThinkingConfig(thinking_level=types.ThinkingLevel(settings.thinking.upper()))
        config = types.GenerateContentConfig(
            temperature=settings.temperature, max_output_tokens=settings.max_output_tokens,
            thinking_config=thinking,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        start = time.perf_counter()
        ttft, texts, last = None, [], None
        stream = await client.aio.models.generate_content_stream(
            model=settings.model, contents=prompt, config=config)
        async for chunk in stream:
            last = chunk
            text = _visible_text(chunk)
            if text:
                if ttft is None:
                    ttft = (time.perf_counter() - start) * 1000
                texts.append(text)
        total = (time.perf_counter() - start) * 1000
        return {"raw": "".join(texts), "ttft_ms": round(ttft if ttft is not None else total, 1),
                "total_ms": round(total, 1), "usage": _usage(last)}

    return call


def _visible_text(chunk) -> str:
    if not chunk.candidates:
        return ""
    content = chunk.candidates[0].content
    parts = (content.parts if content else None) or []
    return "".join(p.text for p in parts if p.text and not p.thought)


def _usage(chunk) -> Optional[Dict]:
    """Token counts and why generation stopped (MAX_TOKENS would mean a cut-off answer)."""
    if chunk is None:
        return None
    meta = chunk.usage_metadata
    reason = chunk.candidates[0].finish_reason if chunk.candidates else None
    return {"prompt": getattr(meta, "prompt_token_count", None),
            "thoughts": getattr(meta, "thoughts_token_count", None),
            "output": getattr(meta, "candidates_token_count", None),
            "finish_reason": str(reason.value if hasattr(reason, "value") else reason)}
