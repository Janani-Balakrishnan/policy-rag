"""Quota helpers (eval/quota.py): throttle math, the Pacific quota day, the ledger, 429 kinds."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from google.genai import errors

from eval import quota
from tests.fakes import quota_exhausted

UTC = timezone.utc


# ---------------------------------------------------------------- throttle
def test_min_interval():
    assert quota.min_interval_s(10) == 6.0
    assert quota.min_interval_s(4) == 15.0
    with pytest.raises(ValueError):
        quota.min_interval_s(0)


def test_every_planned_pace_is_below_its_quota():
    for model, limit in quota.LIMITS.items():
        assert limit.target_rpm < limit.rpm, model


class FakeClock:
    def __init__(self):
        self.now, self.slept = 100.0, []

    def __call__(self):
        return self.now

    async def sleep(self, s):
        self.slept.append(s)
        self.now += s


def test_throttle_spaces_request_starts():
    clock = FakeClock()
    throttle = quota.Throttle(6.0, clock=clock, sleep=clock.sleep)

    async def scenario():
        await throttle.wait()             # first request: no wait
        clock.now += 2.5                  # the request took 2.5 s
        await throttle.wait()             # waits the other 3.5 s
        clock.now += 30                   # a slow request
        await throttle.wait()             # already past 6 s: no wait

    asyncio.run(scenario())
    assert clock.slept == [3.5]


def test_ten_per_minute_never_puts_more_than_ten_starts_in_any_minute():
    clock = FakeClock()
    throttle = quota.Throttle(quota.min_interval_s(10), clock=clock, sleep=clock.sleep)
    starts = []

    async def scenario():
        for _ in range(40):
            await throttle.wait()
            starts.append(clock.now)
            clock.now += 0.3              # fast requests: the worst case

    asyncio.run(scenario())
    assert max(sum(1 for t in starts if s <= t < s + 60) for s in starts) == 10


def test_concurrent_callers_are_still_spaced():
    """Four tasks call wait() at the same moment (as the judge's workers do): without the lock
    they would all see the same "last start" and go together. With it, starts are 3 s apart."""
    clock = FakeClock()
    throttle = quota.Throttle(3.0, clock=clock, sleep=clock.sleep)
    starts = []

    async def worker():
        for _ in range(3):
            await throttle.wait()
            starts.append(clock.now)

    async def scenario():
        await asyncio.gather(*(worker() for _ in range(4)))

    asyncio.run(scenario())
    assert len(starts) == 12
    assert all(b - a >= 3.0 for a, b in zip(starts, starts[1:]))


# ---------------------------------------------------------------- quota day
def test_day_starts_at_midnight_pacific():
    # December: PST (UTC-8) -> the day starts at 08:00 UTC
    assert quota.day_start(datetime(2026, 12, 8, 7, 38, tzinfo=UTC)) == \
        datetime(2026, 12, 7, 8, 0, tzinfo=UTC)
    assert quota.day_start(datetime(2026, 12, 8, 8, 0, tzinfo=UTC)) == \
        datetime(2026, 12, 8, 8, 0, tzinfo=UTC)
    # July: PDT (UTC-7) -> 07:00 UTC
    assert quota.day_start(datetime(2026, 7, 1, 12, 0, tzinfo=UTC)) == \
        datetime(2026, 7, 1, 7, 0, tzinfo=UTC)


def test_dst_switch_dates_2026():
    # DST 2026: 8 March 10:00 UTC to 1 November 09:00 UTC
    assert quota.pacific_offset(datetime(2026, 3, 8, 9, 59, tzinfo=UTC)) == timedelta(hours=-8)
    assert quota.pacific_offset(datetime(2026, 3, 8, 10, 0, tzinfo=UTC)) == timedelta(hours=-7)
    assert quota.pacific_offset(datetime(2026, 11, 1, 8, 59, tzinfo=UTC)) == timedelta(hours=-7)
    assert quota.pacific_offset(datetime(2026, 11, 1, 9, 0, tzinfo=UTC)) == timedelta(hours=-8)


def test_next_reset():
    assert quota.next_reset(datetime(2026, 12, 8, 7, 38, tzinfo=UTC)) == \
        datetime(2026, 12, 8, 8, 0, tzinfo=UTC)


# ---------------------------------------------------------------- ledger
def test_ledger_counts_one_model_since_the_last_reset(tmp_path):
    ledger = quota.Ledger(tmp_path / "ledger.jsonl")
    ledger.record("m", "200", at=datetime(2026, 12, 8, 7, 59, tzinfo=UTC))   # previous day
    ledger.record("m", "200", at=datetime(2026, 12, 8, 8, 1, tzinfo=UTC))
    ledger.record("m", "429", at=datetime(2026, 12, 8, 9, 0, tzinfo=UTC))    # failures count
    ledger.record("other", "200", at=datetime(2026, 12, 8, 9, 0, tzinfo=UTC))
    assert ledger.used_today("m", now=datetime(2026, 12, 8, 10, 0, tzinfo=UTC)) == 2
    assert quota.Ledger(tmp_path / "none.jsonl").used_today("m") == 0


# ---------------------------------------------------------------- 429 kinds
def test_daily_quota_429_is_recognised():
    assert quota.is_daily_quota_error(quota_exhausted())


def test_per_minute_429_and_other_errors_are_not_daily():
    per_minute = errors.ClientError(429, {"error": {"code": 429, "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}})
    assert not quota.is_daily_quota_error(per_minute)
    assert not quota.is_daily_quota_error(errors.ServerError(503, {"error": {"code": 503}}))
    assert not quota.is_daily_quota_error(TimeoutError())


# ---------------------------------------------------------------- token window
def test_token_window_waits_for_the_oldest_booking_to_expire():
    clock = FakeClock()
    window = quota.TokenWindow(10_000, clock=clock, sleep=clock.sleep)

    async def scenario():
        await window.reserve(4_000)           # t=100
        clock.now += 10
        await window.reserve(4_000)           # t=110: 8,000 booked
        clock.now += 5
        await window.reserve(4_000)           # needs the first to expire: at t=160

    asyncio.run(scenario())
    assert clock.slept == [45.0]
    assert clock.now == 160.0


def test_token_window_settle_uses_the_real_count():
    clock = FakeClock()
    window = quota.TokenWindow(10_000, clock=clock, sleep=clock.sleep)

    async def scenario():
        booking = await window.reserve(8_000)     # estimate
        quota.TokenWindow.settle(booking, 2_000)  # the response said 2,000
        await window.reserve(7_000)               # fits now: no wait

    asyncio.run(scenario())
    assert clock.slept == []


def test_token_window_rejects_a_request_that_can_never_fit():
    with pytest.raises(ValueError):
        quota.TokenWindow(1_000).wait_s(1_001)


def test_estimate_tokens_is_conservative():
    assert quota.estimate_tokens("x" * 3_000, 1_024) == 1_000 + 1_024
