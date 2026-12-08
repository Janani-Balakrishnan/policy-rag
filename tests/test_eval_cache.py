"""The eval disk cache (eval/cache.py): stable keys, round trip, no half-written files."""

from eval.cache import DiskCache, cache_key


def test_key_does_not_depend_on_argument_order():
    assert cache_key(model="m", prompt="p", temperature=0.2) == \
        cache_key(temperature=0.2, prompt="p", model="m")


def test_key_is_stable_across_runs():
    """A fixed value: if serialisation ever changes, every cached result would silently be
    recomputed (and paid for again), so a change here must be deliberate."""
    # = sha256 of the canonical JSON '{"model":"m","text":"hello"}'
    assert cache_key(model="m", text="hello") == \
        "3dbf70f11caaf57bdc2a13eb7a0201e634a393e23935082d24588c7e4454d167"


def test_any_change_gives_a_different_key():
    base = dict(model="gemini-3.5-flash-lite", thinking="default", prompt="Q: leave?")
    key = cache_key(**base)
    assert cache_key(**{**base, "model": "gemini-3.1-flash-lite"}) != key
    assert cache_key(**{**base, "thinking": "low"}) != key
    assert cache_key(**{**base, "prompt": "Q: leave? "}) != key     # one trailing space


def test_nested_values_are_canonical():
    assert cache_key(s={"b": 1, "a": [1, 2]}) == cache_key(s={"a": [1, 2], "b": 1})


def test_round_trip_and_miss(tmp_path):
    cache = DiskCache("answers", root=tmp_path)
    assert cache.get("k") is None
    cache.put("k", {"answer": "₹25,00,000 [S1]", "ttft_ms": 812.5})
    assert cache.get("k") == {"answer": "₹25,00,000 [S1]", "ttft_ms": 812.5}
    assert not list((tmp_path / "answers").glob("*.tmp"))
