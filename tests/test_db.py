"""Vector-store tests against real PostgreSQL + pgvector (no Gemini involved)."""

import math

import numpy as np
import pytest

from app import db
from tests.conftest import run_with_session, vec


def test_search_on_empty_table_returns_nothing(db_url):
    assert run_with_session(db_url, lambda s: db.search(s, vec(1, 0), k=4)) == []


def test_search_returns_cosine_similarity_best_first(db_url):
    async def scenario(s):
        await db.replace_chunks(s, "a.pdf", ["same", "diagonal", "orthogonal"],
                                np.stack([vec(1, 0), vec(1, 1), vec(0, 1)]))
        return await db.search(s, vec(2, 0), k=4)   # length doesn't matter for cosine

    hits = run_with_session(db_url, scenario)

    assert [h[0] for h in hits] == ["same", "diagonal", "orthogonal"]
    assert hits[0][2] == pytest.approx(1.0, abs=1e-6)
    assert hits[1][2] == pytest.approx(1 / math.sqrt(2), abs=1e-6)   # cos 45°
    assert hits[2][2] == pytest.approx(0.0, abs=1e-6)
    assert {h[1] for h in hits} == {"a.pdf"}


def test_search_respects_top_k(db_url):
    async def scenario(s):
        await db.replace_chunks(s, "a.pdf", [f"c{i}" for i in range(5)],
                                np.stack([vec(1, i) for i in range(5)]))
        return await db.search(s, vec(1, 0), k=2)

    assert [h[0] for h in run_with_session(db_url, scenario)] == ["c0", "c1"]


def test_chunks_are_stored_with_source_and_order(db_url):
    async def scenario(s):
        await db.replace_chunks(s, "leave.pdf", ["first", "second"], np.stack([vec(1), vec(1)]))
        rows = (await s.execute(
            db.select(db.Chunk.source, db.Chunk.chunk_index, db.Chunk.content)
            .order_by(db.Chunk.chunk_index))).all()
        return rows, await db.count_chunks(s)

    rows, count = run_with_session(db_url, scenario)
    assert [tuple(r) for r in rows] == [("leave.pdf", 0, "first"), ("leave.pdf", 1, "second")]
    assert count == 2


def _contents(s, source):
    return s.scalars(db.select(db.Chunk.content).where(db.Chunk.source == source)
                     .order_by(db.Chunk.chunk_index))


def test_replace_removes_old_chunks_of_same_source_only(db_url):
    async def scenario(s):
        await db.replace_chunks(s, "leave.pdf", ["old 1", "old 2", "old 3"],
                                np.stack([vec(1)] * 3))
        await db.replace_chunks(s, "travel.pdf", ["travel"], np.stack([vec(0, 1)]))
        removed = await db.replace_chunks(s, "leave.pdf", ["new"], np.stack([vec(1)]))
        return (removed, list(await _contents(s, "leave.pdf")),
                list(await _contents(s, "travel.pdf")))

    removed, leave, travel = run_with_session(db_url, scenario)
    assert removed == 3
    assert leave == ["new"]
    assert travel == ["travel"]                     # other documents untouched


def test_first_ingest_of_a_source_removes_nothing(db_url):
    removed = run_with_session(
        db_url, lambda s: db.replace_chunks(s, "new.pdf", ["x"], np.stack([vec(1)])))
    assert removed == 0
