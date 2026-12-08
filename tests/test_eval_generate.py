"""Generation runner (eval/generate.py) with a fake model: caching, resume after a daily
429, the local budget, and the API's not-found / citation rules. No real API calls."""

import asyncio

from google.genai import errors

from app import prompting
from eval import generate as gen
from eval import quota
from eval.cache import DiskCache
from tests.fakes import quota_exhausted

SETTINGS = gen.Settings("gemini-3.5-flash-lite", "default", 0.2, 1024)
SOURCES = [{"id": "S1", "filename": "Leave.pdf", "page": 2}]


def items(n, gate_failed=()):
    return [gen.Item(f"q{i}", "both_failed" if f"q{i}" in gate_failed else "both",
                     None if f"q{i}" in gate_failed else f"prompt {i}", SOURCES)
            for i in range(n)]


class FakeModel:
    def __init__(self, script=None):
        self.script = list(script or [])      # exceptions to raise, in call order
        self.prompts = []

    async def __call__(self, settings, prompt):
        self.prompts.append(prompt)
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, BaseException):
                raise step
        return {"raw": f"Answer to {prompt} [S1].", "ttft_ms": 100.0, "total_ms": 300.0,
                "usage": {"finish_reason": "STOP"}}


async def no_sleep(_):
    pass


def run(work, model, tmp_path, daily_left=100):
    return asyncio.run(gen.run(
        work, SETTINGS, model, cache=DiskCache("answers", root=tmp_path),
        ledger=quota.Ledger(tmp_path / "ledger.jsonl"),
        throttle=quota.Throttle(0.0, sleep=no_sleep), daily_left=daily_left, sleep=no_sleep))


def test_answers_are_cached_and_reused(tmp_path):
    model = FakeModel()
    first = run(items(3), model, tmp_path)
    second = run(items(3), model, tmp_path)
    assert (first.requests, second.requests) == (3, 0)
    assert len(model.prompts) == 3
    assert [r["cached"] for r in second.records] == [True, True, True]
    assert second.records[0]["answer"] == first.records[0]["answer"]


def test_gate_not_found_sends_nothing(tmp_path):
    model = FakeModel()
    out = run(items(3, gate_failed={"q1"}), model, tmp_path)
    assert out.requests == 2 and model.prompts == ["prompt 0", "prompt 2"]
    assert out.records[1]["not_found"] == "gate"


def test_daily_quota_429_stops_cleanly_and_a_rerun_resumes(tmp_path):
    # q0, q1 answered; q2 hits the daily quota -> stop with q2..q4 remaining.
    model = FakeModel(script=[None, None, quota_exhausted()])
    out = run(items(5), model, tmp_path)
    assert out.stopped.startswith("daily quota exhausted")
    assert out.remaining == ["q2", "q3", "q4"]
    assert [r["id"] for r in out.records] == ["q0", "q1"]
    assert out.requests == 3                  # the rejected one is counted too

    # Next day: only the three missing questions are sent.
    resumed = run(items(5), FakeModel(), tmp_path)
    assert resumed.requests == 3 and resumed.stopped is None
    assert [r["cached"] for r in resumed.records] == [True, True, False, False, False]
    # every attempt is in the ledger (3 + 3), none of them with content
    lines = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6 and "prompt" not in "".join(lines)


def test_per_minute_429_is_waited_out_once(tmp_path):
    per_minute = errors.ClientError(429, {"error": {"code": 429}})
    waits = []

    async def sleep(s):
        waits.append(s)

    model = FakeModel(script=[per_minute])
    out = asyncio.run(gen.run(items(1), SETTINGS, model, cache=DiskCache("a", root=tmp_path),
                              ledger=quota.Ledger(tmp_path / "l.jsonl"),
                              throttle=quota.Throttle(0.0, sleep=no_sleep), daily_left=10,
                              minute_retry_wait_s=60.0, sleep=sleep))
    assert waits == [60.0] and out.requests == 2 and out.records[0]["grounded"]


def test_other_errors_are_recorded_not_cached(tmp_path):
    model = FakeModel(script=[errors.ServerError(503, {"error": {"code": 503}})])
    out = run(items(2), model, tmp_path)
    assert out.records[0] == {"id": "q0", "gate": "both", "sources": SOURCES, "error": "503"}
    assert out.records[1]["grounded"]
    assert run(items(2), FakeModel(), tmp_path).requests == 1      # q0 is retried next run


def test_local_daily_budget_stops_before_sending(tmp_path):
    model = FakeModel()
    out = run(items(4), model, tmp_path, daily_left=2)
    assert out.requests == 2 and out.remaining == ["q2", "q3"]
    assert out.stopped.startswith("local daily budget")


def test_planned_requests_counts_only_uncached_prompts(tmp_path):
    cache = DiskCache("answers", root=tmp_path)
    work = items(4, gate_failed={"q3"})
    cache.put(SETTINGS.key("prompt 0"), {"raw": "x", "ttft_ms": 1, "total_ms": 1})
    assert gen.planned_requests(work, SETTINGS, cache) == 2


def test_cache_key_depends_on_every_setting():
    keys = {SETTINGS.key("p"),
            gen.Settings("gemini-3.1-flash-lite", "default", 0.2, 1024).key("p"),
            gen.Settings("gemini-3.5-flash-lite", "low", 0.2, 1024).key("p"),
            gen.Settings("gemini-3.5-flash-lite", "default", 0.3, 1024).key("p"),
            gen.Settings("gemini-3.5-flash-lite", "default", 0.2, 2048).key("p"),
            SETTINGS.key("p ")}
    assert len(keys) == 6
    assert SETTINGS.key("p") == gen.Settings("gemini-3.5-flash-lite", "default", 0.2, 1024).key("p")


# ---------------------------------------------------------------- the API's answer rules
def test_finish_applies_not_found_and_citation_rules():
    assert gen.finish("NOT_FOUND", SOURCES)["not_found"] == "model"
    assert gen.finish("  NOT_FOUND. The policy doesn't say.", SOURCES)["not_found"] == "model"
    assert gen.finish("", SOURCES)["answer"] == prompting.NOT_FOUND_MESSAGE
    ok = gen.finish("24 days [S1]. See also [S7].", SOURCES)
    assert (ok["not_found"], ok["citations"], ok["invalid_citations"], ok["grounded"]) == \
        (None, ["S1"], 1, True)
    assert gen.finish("24 days.", SOURCES)["grounded"] is False


def test_summary_line():
    records = [gen.record_for(gen.Item("a", "both", "p", SOURCES),
                              {"raw": "x [S1]", "ttft_ms": 1000, "total_ms": 3000}, False),
               gen.record_for(gen.Item("b", "both_failed", None, []), None, False),
               {"id": "c", "gate": "both", "sources": [], "error": "503"}]
    line = gen.summary(records, requests=2)
    assert line == ("answered 1, not-found 1 (gate 1, model 0), grounded 1/1, errors 1, "
                    "median TTFT 1.0s, median total 3.0s, requests used 2")


def test_prompt_version_changes_with_the_rules_only():
    assert gen.prompt_version("rules A") == gen.prompt_version("rules A")
    assert gen.prompt_version("rules A") != gen.prompt_version("rules A.")
    assert gen.prompt_version() == gen.prompt_version(prompting.RULES)
    assert len(gen.prompt_version()) == 8


def test_sample_index_makes_separate_requests_but_keeps_normal_keys():
    base = gen.Settings("m", "low", 0.2, 1024)
    assert gen.Settings("m", "low", 0.2, 1024, sample=0).key("p") == base.key("p")
    keys = {gen.Settings("m", "low", 0.2, 1024, sample=k).key("p") for k in (1, 2, 3)}
    assert len(keys) == 3 and base.key("p") not in keys
