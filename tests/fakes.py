"""
Fakes shared by the API tests: no Gemini key, no network, no real models.

- fake_embed:  bag-of-words over a small vocabulary, so related text gets high cosine
               similarity and unrelated text ~0.
- fake_rerank: +1 per vocabulary word shared with the question, minus 0.5.
- FakeLLM:     stands in for main.stream_llm(model, prompt, time_left_s) and plays a script,
               one step per request: a reply string (streamed in small chunks), a list of
               chunks (strings, exceptions to raise mid-stream, HANG to stall forever), an
               exception to raise when the stream is opened, or HANG to never answer.
"""

import asyncio

import numpy as np

from app import db

VOCAB = ["leave", "annual", "days", "sick", "salary", "laptop", "policy", "holiday", "travel"]
LEAVE = "Annual leave policy: employees get 24 annual leave days."

HANG = object()            # a step or chunk that never arrives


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
    """No shared topic word -> -0.5, below the default threshold of 0.0."""
    topic = _words(question) & set(VOCAB)
    return [len(topic & _words(t)) - 0.5 for t in texts]


def chunks_of(text, size=4):
    return [text[i:i + size] for i in range(0, len(text), size)]


class FakeLLM:
    def __init__(self, *script, reply=None):
        self.script = list(script)
        self.reply = reply                 # prompt -> str, used when the script is empty
        self.models = []                   # model of every request, in order
        self.prompts = []
        self.time_left = []
        self.opened = 0                    # streams that were opened...
        self.closed = 0                    # ...and closed (finished, cancelled or aclose'd)

    async def __call__(self, model, prompt, time_left_s):
        self.models.append(model)
        self.prompts.append(prompt)
        self.time_left.append(time_left_s)
        step = self.script.pop(0) if self.script else self.reply(prompt)
        if step is HANG:
            await asyncio.Event().wait()   # never returns; only a timeout can end it
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, str):
            step = chunks_of(step)
        self.opened += 1
        return self._stream(step)

    async def _stream(self, chunks):
        try:
            for c in chunks:
                if c is HANG:
                    await asyncio.Event().wait()
                elif isinstance(c, BaseException):
                    raise c
                else:
                    yield c
        finally:
            self.closed += 1


def overloaded():
    from google.genai import errors
    return errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


def bad_request():
    from google.genai import errors
    return errors.ClientError(
        400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})


def quota_exhausted(retry_delay="20142s"):
    """A 429 shaped like Google's real one: a daily free-tier quota, retry in ~5.6 h."""
    from google.genai import errors
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                "quotaValue": "20"}]}]
    if retry_delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay})
    return errors.ClientError(429, {"error": {"code": 429, "message": "quota exceeded",
                                              "status": "RESOURCE_EXHAUSTED",
                                              "details": details}})


class FakeTracingClient:
    """Stands in for langsmith.Client in app/tracing.py: records every call, sends nothing.
    delay_s makes each call slow; fail makes each call raise."""

    def __init__(self, delay_s: float = 0.0, fail: bool = False):
        self.calls = []                    # (method, kwargs) in order
        self.delay_s, self.fail = delay_s, fail
        self.flushed = 0

    def _record(self, method, kwargs):
        import time
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("tracing backend down")
        self.calls.append((method, kwargs))

    def create_run(self, **kwargs):
        self._record("create_run", kwargs)

    def update_run(self, **kwargs):
        self._record("update_run", kwargs)

    def create_feedback(self, **kwargs):
        self._record("create_feedback", kwargs)

    def flush(self):
        import time
        if self.delay_s:
            time.sleep(self.delay_s)
        self.flushed += 1

    def runs(self):
        """id -> the run as LangSmith would see it: create_run, then each update_run on top."""
        runs = {}
        for method, kw in self.calls:
            if method == "create_run":
                runs[str(kw["id"])] = dict(kw)
            elif method == "update_run":
                run = runs.setdefault(str(kw["run_id"]), {})
                run.update({k: v for k, v in kw.items() if v is not None})
        return runs

    def everything(self) -> str:
        """Every payload as one string, to check what must never be in it."""
        import json
        return json.dumps(self.calls, default=str, ensure_ascii=False)
