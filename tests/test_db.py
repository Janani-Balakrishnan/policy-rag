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


def test_hnsw_index_exists_with_cosine_opclass(db_url):
    async def scenario(s):
        return await s.scalar(db.text(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw'"))

    indexdef = run_with_session(db_url, scenario)
    assert indexdef is not None
    assert "USING hnsw" in indexdef
    assert "vector_cosine_ops" in indexdef
    assert "m='16'" in indexdef and "ef_construction='64'" in indexdef


def test_search_query_can_use_hnsw_index(db_url):
    """EXPLAIN the app's real query. Seq scans are switched off for this transaction only:
    on a tiny table Postgres would (rightly) prefer a plain scan, which proves nothing."""
    from sqlalchemy.dialects import postgresql

    async def scenario(s):
        await db.replace_chunks(s, "a.pdf", ["x", "y"], np.stack([vec(1, 0), vec(0, 1)]))
        await s.execute(db.text("SET LOCAL enable_seqscan = off"))
        sql = db.search_statement(vec(1, 0), k=4).compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        return "\n".join((await s.execute(db.text(f"EXPLAIN {sql}"))).scalars())

    plan = run_with_session(db_url, scenario)
    assert "ix_chunks_embedding_hnsw" in plan


def test_startup_fails_clearly_when_embed_dim_does_not_match_table(db_url, monkeypatch):
    import asyncio

    monkeypatch.setattr(db, "EMBED_DIM", 3072)      # table in the test DB is vector(768)

    async def start():
        engine = db.make_engine(db_url)
        try:
            await db.init_schema(engine)
        finally:
            await engine.dispose()

    with pytest.raises(RuntimeError, match=r"vector\(768\) but EMBED_DIM=3072"):
        asyncio.run(start())
