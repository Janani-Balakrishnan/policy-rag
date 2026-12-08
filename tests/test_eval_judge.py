"""The judge (eval/judge.py) with a fake gemma: parsing, scoring, caching. No API calls."""

import asyncio
import json

import pytest

from eval import judge as jd
from eval import quota
from eval.cache import DiskCache

PROMPT = ("RULES\n\n<context>\n<source id=\"S1\" file=\"Leave.pdf\" page=\"2\">\n"
          "Annual leave: 24 days.\n</source>\n</context>\n\n<question>\nq\n</question>")


# ---------------------------------------------------------------- parsing
def test_parse_json_tolerates_fences_and_prose():
    assert jd.parse_json('Sure!\n```json\n{"claims": ["a"]}\n```\nDone.') == {"claims": ["a"]}
    with pytest.raises(jd.JudgeParseError):
        jd.parse_json("no json here")
    with pytest.raises(jd.JudgeParseError):
        jd.parse_json('{"claims": [}')


def test_parse_claims():
    assert jd.parse_claims('{"claims": [" 24 days ", ""]}') == ["24 days"]
    with pytest.raises(jd.JudgeParseError):
        jd.parse_claims('{"claims": "24 days"}')


def test_parse_verdicts_requires_one_per_claim():
    reply = '{"verdicts": [{"claim": 1, "verdict": "supported", "source": "S1", "evidence": "24"}]}'
    assert jd.parse_verdicts(reply, 1) == [{"verdict": "SUPPORTED", "source": "S1", "evidence": "24"}]
    with pytest.raises(jd.JudgeParseError, match="expected 2"):
        jd.parse_verdicts(reply, 2)
    with pytest.raises(jd.JudgeParseError, match="unknown verdict"):
        jd.parse_verdicts('{"verdicts": [{"verdict": "MAYBE"}]}', 1)


def test_parse_relevancy_bounds():
    assert jd.parse_relevancy('{"score": 5, "reason": "ok"}') == {"score": 5, "reason": "ok"}
    for bad in ('{"score": 0}', '{"score": 6}', '{"score": "4"}', '{"score": 4.5}'):
        with pytest.raises(jd.JudgeParseError):
            jd.parse_relevancy(bad)


def test_faithfulness():
    assert jd.faithfulness([]) is None
    assert jd.faithfulness([{"verdict": "SUPPORTED"}, {"verdict": "NOT_SUPPORTED"},
                            {"verdict": "SUPPORTED"}, {"verdict": "SUPPORTED"}]) == 0.75


def test_context_of_extracts_exactly_the_context_block():
    block = jd.context_of(PROMPT)
    assert block.startswith("<context>") and block.endswith("</context>")
    assert "Annual leave: 24 days." in block and "<question>" not in block


# ---------------------------------------------------------------- the judge loop
class FakeGemma:
    def __init__(self, claims):
        self.claims, self.prompts = claims, []

    async def __call__(self, prompt):
        self.prompts.append(prompt)
        if prompt.startswith("You are checking an answer"):
            return {"text": json.dumps({"claims": self.claims}), "tokens": 100}
        if prompt.startswith("You are checking whether"):
            verdicts = [{"claim": i + 1, "verdict": "SUPPORTED" if i == 0 else "NOT_SUPPORTED",
                         "source": "S1" if i == 0 else None, "evidence": "24 days" if i == 0 else ""}
                        for i in range(len(self.claims))]
            return {"text": "```json\n" + json.dumps({"verdicts": verdicts}) + "\n```", "tokens": 300}
        return {"text": '{"score": 4, "reason": "answers it"}', "tokens": 80}


async def no_sleep(_):
    pass


def make_judge(fake, tmp_path):
    return jd.Judge(fake, DiskCache("judgments", root=tmp_path),
                    quota.TokenWindow(jd.TOKENS_PER_MINUTE, sleep=no_sleep),
                    quota.Throttle(0.0, sleep=no_sleep))


def test_judge_scores_and_caches(tmp_path):
    fake = FakeGemma(["Annual leave is 24 days.", "It can be carried over forever."])
    judge = make_judge(fake, tmp_path)
    result = asyncio.run(judge.judge("How much leave?", "24 days [S1], forever [S1].", PROMPT))
    assert result["faithfulness"] == 0.5 and result["relevancy"] == 4
    assert [c["verdict"] for c in result["claims"]] == ["SUPPORTED", "NOT_SUPPORTED"]
    assert set(result["raw"]) == {"claims", "verify", "relevancy"}
    assert "Annual leave: 24 days." in fake.prompts[1]       # verify sees the real context
    assert judge.requests == 3

    again = make_judge(fake, tmp_path)
    asyncio.run(again.judge("How much leave?", "24 days [S1], forever [S1].", PROMPT))
    assert again.requests == 0 and len(fake.prompts) == 3     # all from the cache


def test_no_claims_means_no_verify_call_and_no_faithfulness(tmp_path):
    fake = FakeGemma([])
    judge = make_judge(fake, tmp_path)
    result = asyncio.run(judge.judge("PAN?", "This information is not available.", PROMPT))
    assert result["faithfulness"] is None and result["claims"] == []
    assert judge.requests == 2 and "verify" not in result["raw"]


def test_a_cut_off_reply_is_not_cached(tmp_path):
    calls = []

    async def cut_off(prompt):
        calls.append(prompt)
        raise jd.JudgeIncomplete("finish_reason=RECITATION after 672 characters")

    judge = make_judge(cut_off, tmp_path)
    with pytest.raises(jd.JudgeIncomplete):
        asyncio.run(judge.judge("q", "a", PROMPT))
    assert not list((tmp_path / "judgments").glob("*.json"))


def test_transient_server_errors_are_retried_then_succeed(tmp_path):
    from google.genai import errors
    fake = FakeGemma(["24 days."])
    failures = [errors.ServerError(503, {"error": {"code": 503}}),
                errors.ServerError(504, {"error": {"code": 504}})]
    waits = []

    async def flaky(prompt):
        if failures:
            raise failures.pop(0)
        return await fake(prompt)

    async def sleep(s):
        waits.append(s)

    judge = make_judge(flaky, tmp_path)
    judge.sleep = sleep
    result = asyncio.run(judge.judge("q", "24 days [S1].", PROMPT))
    assert result["faithfulness"] == 1.0
    assert waits == [30.0, 60.0] and judge.requests == 5      # 2 failed + 3 steps


def test_client_errors_and_exhausted_retries_raise(tmp_path):
    from google.genai import errors

    async def always(code):
        raise errors.APIError(code, {"error": {"code": code}})

    for code, expected_requests in ((400, 1), (503, 3)):
        judge = make_judge(lambda p, c=code: always(c), tmp_path)
        judge.sleep = no_sleep
        with pytest.raises(errors.APIError):
            asyncio.run(judge.judge("q", "a", PROMPT))
        assert judge.requests == expected_requests


# ---------------------------------------------------------------- many answers at once
def test_judge_all_keeps_at_most_n_requests_in_flight(tmp_path):
    fake = FakeGemma(["24 days."])
    in_flight = {"now": 0, "max": 0}

    async def slow(prompt):
        in_flight["now"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["now"])
        await asyncio.sleep(0)                 # let the other tasks run meanwhile
        in_flight["now"] -= 1
        return await fake(prompt)

    judge = make_judge(slow, tmp_path)
    jobs = {f"g{i}": (f"question {i}", "24 days [S1].", PROMPT) for i in range(10)}
    done = []
    asyncio.run(jd.judge_all(judge, jobs, 4, lambda i, r, e: done.append((i, r, e))))

    assert in_flight["max"] == 4
    assert sorted(i for i, _, _ in done) == sorted(jobs)
    assert all(e is None and r["faithfulness"] == 1.0 for _, r, e in done)
    # Claims and relevancy prompts contain the question, so all 20 are sent. The verify prompt
    # holds only the claims and context, identical here, so after the first concurrent wave
    # it comes from the cache: a shared cache never sends the same prompt twice once stored.
    sent = fake.prompts
    assert sum(p.startswith("You are checking an answer") for p in sent) == 10
    assert sum(p.startswith("You are grading") for p in sent) == 10
    assert judge.requests == len(sent)


def test_judge_all_reports_a_failure_and_finishes_the_rest(tmp_path):
    fake = FakeGemma(["24 days."])

    async def call(prompt):
        if "question bad" in prompt:
            raise jd.JudgeIncomplete("finish_reason=MAX_TOKENS")
        return await fake(prompt)

    judge = make_judge(call, tmp_path)
    jobs = {"ok1": ("question ok1", "24 days [S1].", PROMPT),
            "bad": ("question bad", "24 days [S1].", PROMPT),
            "ok2": ("question ok2", "24 days [S1].", PROMPT)}
    done = {}
    asyncio.run(jd.judge_all(judge, jobs, 4, lambda i, r, e: done.update({i: (r, e)})))

    assert isinstance(done["bad"][1], jd.JudgeIncomplete) and done["bad"][0] is None
    assert done["ok1"][1] is None and done["ok2"][1] is None


# ---------------------------------------------------------------- refusal rubric
def test_relevancy_prompt_is_unchanged_unless_a_refusal_is_expected():
    plain = jd.relevancy_prompt("PAN of NTPL-EMP-1132?", "Not available.")
    assert plain == jd.RELEVANCY_PROMPT.format(question="PAN of NTPL-EMP-1132?",
                                               answer="Not available.")
    refusal = jd.relevancy_prompt("PAN of NTPL-EMP-1132?", "Not available.", expect_refusal=True)
    assert jd.REFUSAL_NOTE in refusal
    # The note sits in the rubric, before the reply format and the question/answer.
    assert refusal.index(jd.REFUSAL_NOTE) < refusal.index("Reply with JSON only")
    assert refusal.index("Reply with JSON only") < refusal.index("QUESTION:")


def test_judge_sends_the_refusal_note_only_when_asked(tmp_path):
    fake = FakeGemma([])
    judge = make_judge(fake, tmp_path)
    asyncio.run(judge.judge("PAN?", "This information is not available.", PROMPT,
                            expect_refusal=True))
    asyncio.run(judge.judge("Leave?", "This information is not available.", PROMPT))
    relevancy = [p for p in fake.prompts if p.startswith("You are grading")]
    assert [jd.REFUSAL_NOTE in p for p in relevancy] == [True, False]
