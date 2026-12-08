"""
Staying inside the free-tier quotas (per model, per day / per minute).

    LIMITS       the quotas given for Step 5, and the pace the eval runs at (below them)
    Throttle     spaces requests at least 60 / target_rpm seconds apart
    Ledger       a local log of every request the eval sends (eval/cache/quota_ledger.jsonl),
                 counted per "quota day". Google offers no API to read its own counter, so
                 this only knows about the eval's requests, not the API server's.
    day_start    quota days reset at midnight US Pacific time
    is_daily_quota_error   a 429 whose QuotaFailure names a per-DAY quota: stop, don't wait
"""

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class Limit:
    rpm: int                  # requests per minute (quota)
    rpd: int                  # requests per day (quota)
    target_rpm: int           # the pace this eval uses, kept below rpm


LIMITS = {
    "gemini-3.5-flash-lite": Limit(rpm=15, rpd=500, target_rpm=10),
    "gemini-3.1-flash-lite": Limit(rpm=15, rpd=500, target_rpm=10),
    "gemini-3.8-flash": Limit(rpm=5, rpd=20, target_rpm=4),
    "gemma-4-31b-it": Limit(rpm=30, rpd=14_400, target_rpm=20),     # + 16K tokens/min
}


def limit_for(model: str) -> Limit:
    try:
        return LIMITS[model]
    except KeyError:
        raise ValueError(f"no quota known for {model!r}; add it to eval/quota.py LIMITS") from None


def min_interval_s(target_rpm: int) -> float:
    """10 requests/minute -> one every 6 s. Spacing them evenly (instead of bursting 10
    and waiting) also keeps any rolling one-minute window under the limit."""
    if target_rpm <= 0:
        raise ValueError("target_rpm must be positive")
    return 60.0 / target_rpm


class Throttle:
    """await wait() before each request: returns once interval_s has passed since the
    previous request STARTED. clock and sleep are injectable for tests.

    Safe for concurrent callers: a lock makes them pass one at a time, so two tasks can't
    both read the same "last start" and go together. The lock is held while sleeping,
    which queues the callers in arrival order.
    """

    def __init__(self, interval_s: float, clock: Callable[[], float] = time.monotonic,
                 sleep=asyncio.sleep):
        self.interval_s = interval_s
        self.clock, self.sleep = clock, sleep
        self._last: Optional[float] = None
        self._lock = asyncio.Lock()

    def delay_s(self) -> float:
        if self._last is None:
            return 0.0
        return max(0.0, self._last + self.interval_s - self.clock())

    async def wait(self) -> None:
        async with self._lock:
            delay = self.delay_s()
            if delay > 0:
                await self.sleep(delay)
            self._last = self.clock()


class TokenWindow:
    """Keeps the tokens sent in any 60-second window under `per_minute` (gemma-4-31b-it:
    16K/min; the judge uses 12K to leave room for estimation error).

    reserve(n) waits until n more tokens fit, then books them. settle() replaces the
    estimate with the real count from the response's usage metadata.
    """

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic,
                 sleep=asyncio.sleep):
        self.per_minute = per_minute
        self.clock, self.sleep = clock, sleep
        self._booked: list = []                      # [time, tokens]

    def _used(self, now: float) -> int:
        self._booked = [b for b in self._booked if b[0] > now - 60]
        return sum(t for _, t in self._booked)

    def wait_s(self, tokens: int) -> float:
        """How long until `tokens` more fit (0 if they fit now)."""
        if tokens > self.per_minute:
            raise ValueError(f"{tokens} tokens can never fit in {self.per_minute}/min")
        now = self.clock()
        used = self._used(now)
        if used + tokens <= self.per_minute:
            return 0.0
        # Let the oldest bookings expire (each 60 s after it was made) until it fits.
        for booked_at, n in sorted(self._booked):
            used -= n
            if used + tokens <= self.per_minute:
                return max(0.0, booked_at + 60 - now)
        return 0.0                                   # unreachable: tokens <= per_minute

    async def reserve(self, tokens: int) -> list:
        # Concurrency-safe without a lock: the last check and the booking below run with no
        # await between them, so no other task can book in between (asyncio switches tasks
        # only at an await).
        while (delay := self.wait_s(tokens)) > 0:
            await self.sleep(delay)
        booking = [self.clock(), tokens]
        self._booked.append(booking)
        return booking

    @staticmethod
    def settle(booking: list, actual_tokens: Optional[int]) -> None:
        if actual_tokens is not None:
            booking[1] = actual_tokens


def estimate_tokens(text: str, max_output: int) -> int:
    """Conservative: ~3 characters per token for English policy text (Gemini's own rule
    of thumb is ~4), plus the whole output budget."""
    return len(text) // 3 + max_output


# ---------------------------------------------------------------- the quota day
def _nth_sunday(year: int, month: int, n: int) -> int:
    first = datetime(year, month, 1)
    first_sunday = 1 + (6 - first.weekday()) % 7          # weekday(): Monday = 0
    return first_sunday + 7 * (n - 1)


def pacific_offset(utc: datetime) -> timedelta:
    """UTC-7 during US daylight saving time (2nd Sunday of March, 02:00 PST = 10:00 UTC,
    to 1st Sunday of November, 02:00 PDT = 09:00 UTC), else UTC-8. Written out because
    Windows Python has no time-zone database without the extra `tzdata` package."""
    year = utc.year
    dst_start = datetime(year, 3, _nth_sunday(year, 3, 2), 10, tzinfo=timezone.utc)
    dst_end = datetime(year, 11, _nth_sunday(year, 11, 1), 9, tzinfo=timezone.utc)
    return timedelta(hours=-7) if dst_start <= utc < dst_end else timedelta(hours=-8)


def day_start(utc: datetime) -> datetime:
    """The last midnight Pacific at or before `utc`, as a UTC time."""
    offset = pacific_offset(utc)
    local = utc + offset
    midnight_local = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight_local - offset


def next_reset(utc: datetime) -> datetime:
    """The start of the next quota day. 25 h after this day's start is always inside the
    next day, even on the 23- and 25-hour days when daylight saving time switches."""
    return day_start(day_start(utc) + timedelta(hours=25))


# ---------------------------------------------------------------- local request log
class Ledger:
    """One JSON line per request sent: {"model", "at" (UTC ISO), "status"}. No content."""

    def __init__(self, path: Path):
        self.path = path

    def record(self, model: str, status: str, at: Optional[datetime] = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        at = at or datetime.now(timezone.utc)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, "at": at.isoformat(), "status": status}) + "\n")

    def used_today(self, model: str, now: Optional[datetime] = None) -> int:
        """Requests to `model` since the last Pacific midnight (failed ones included:
        whether Google counted them is unknown, so count them to be safe)."""
        if not self.path.exists():
            return 0
        start = day_start(now or datetime.now(timezone.utc))
        count = 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry["model"] == model and datetime.fromisoformat(entry["at"]) >= start:
                    count += 1
        return count


# ---------------------------------------------------------------- 429 classification
def quota_ids(exc: BaseException) -> list:
    """quotaId values from a 429's QuotaFailure detail, e.g.
    ["GenerateRequestsPerDayPerProjectPerModel-FreeTier"]."""
    details = getattr(exc, "details", None)
    if getattr(exc, "code", None) != 429 or not isinstance(details, dict):
        return []
    ids = []
    for detail in (details.get("error") or {}).get("details") or []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("QuotaFailure"):
            ids += [v.get("quotaId", "") for v in detail.get("violations") or []
                    if isinstance(v, dict)]
    return ids


def is_daily_quota_error(exc: BaseException) -> bool:
    return any("PerDay" in q for q in quota_ids(exc))
