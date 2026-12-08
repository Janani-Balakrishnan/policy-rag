"""Vector-store tests against real PostgreSQL + pgvector (no Gemini involved)."""

import asyncio
import math

import numpy as np
import pytest

from app import db
from tests.conftest import add_doc, run_with_session, vec

ALL = ["all"]


def test_search_on_empty_table_returns_nothing(db_url):
    assert run_with_session(db_url, lambda s: db.vector_search(s, vec(1, 0), k=4, tags=ALL)) == []


def test_search_returns_cosine_similarity_best_first(db_url):
    async def scenario(s):
        await add_doc(s, "a.pdf", ["same", "diagonal", "orthogonal"],
                      np.stack([vec(1, 0), vec(1, 1), vec(0, 1)]))
        return await db.vector_search(s, vec(2, 0), k=4, tags=ALL)  # length doesn't matter for cosine

    hits = run_with_session(db_url, scenario)

    assert [h[0] for h in hits] == ["same", "diagonal", "orthogonal"]
    assert hits[0][3] == pytest.approx(1.0, abs=1e-6)
    assert hits[1][3] == pytest.approx(1 / math.sqrt(2), abs=1e-6)   # cos 45°
    assert hits[2][3] == pytest.approx(0.0, abs=1e-6)
    assert {h[1] for h in hits} == {"a.pdf"}


def test_search_respects_top_k(db_url):
    async def scenario(s):
        await add_doc(s, "a.pdf", [f"c{i}" for i in range(5)],
                      np.stack([vec(1, i) for i in range(5)]))
        return await db.vector_search(s, vec(1, 0), k=2, tags=ALL)

    assert [h[0] for h in run_with_session(db_url, scenario)] == ["c0", "c1"]


def test_search_returns_filename_and_page(db_url):
    async def scenario(s):
        await add_doc(s, "leave.pdf", [(1, "intro"), (3, "annual leave")],
                      np.stack([vec(0, 1), vec(1, 0)]))
        return await db.vector_search(s, vec(1, 0), k=1, tags=ALL)

    assert run_with_session(db_url, scenario)[0][:3] == ("annual leave", "leave.pdf", 3)


def test_search_only_returns_documents_the_roles_allow(db_url):
    async def scenario(s):
        await add_doc(s, "public.pdf", ["public"], np.stack([vec(1, 0)]), roles=["all"])
        await add_doc(s, "salaries.pdf", ["secret"], np.stack([vec(1, 0)]), roles=["hr"])
        everyone = await db.vector_search(s, vec(1, 0), k=4, tags=["all"])
        hr_staff = await db.vector_search(s, vec(1, 0), k=4, tags=["all", "hr"])
        return {h[1] for h in everyone}, {h[1] for h in hr_staff}

    everyone, hr_staff = run_with_session(db_url, scenario)
    assert everyone == {"public.pdf"}
    assert hr_staff == {"public.pdf", "salaries.pdf"}


def test_document_and_chunks_are_stored_with_pages_and_order(db_url):
    async def scenario(s):
        await add_doc(s, "leave.pdf", [(1, "first"), (2, "second")],
                      np.stack([vec(1), vec(1)]), roles=["hr"])
        doc = await s.scalar(db.select(db.Document))
        rows = (await s.execute(
            db.select(db.Chunk.page, db.Chunk.chunk_index, db.Chunk.content)
            .order_by(db.Chunk.chunk_index))).all()
        return doc, rows

    doc, rows = run_with_session(db_url, scenario)
    assert (doc.filename, doc.allowed_roles, doc.page_count) == ("leave.pdf", ["hr"], 2)
    assert [tuple(r) for r in rows] == [(1, 0, "first"), (2, 1, "second")]


def _contents(s, filename):
    return s.scalars(db.select(db.Chunk.content)
                     .join(db.Document, db.Chunk.document_id == db.Document.id)
                     .where(db.Document.filename == filename)
                     .order_by(db.Chunk.chunk_index))


def test_replace_removes_old_version_of_same_file_only(db_url):
    async def scenario(s):
        first = await add_doc(s, "leave.pdf", ["old 1", "old 2", "old 3"],
                              np.stack([vec(1)] * 3), content_hash="v1")
        await add_doc(s, "travel.pdf", ["travel"], np.stack([vec(0, 1)]))
        replaced = await add_doc(s, "leave.pdf", ["new"], np.stack([vec(1)]), content_hash="v2")
        return (first, replaced, list(await _contents(s, "leave.pdf")),
                list(await _contents(s, "travel.pdf")), await db.count_chunks(s))

    first, replaced, leave, travel, total = run_with_session(db_url, scenario)
    assert (first, replaced) == (False, True)
    assert leave == ["new"]
    assert travel == ["travel"]                     # other documents untouched
    assert total == 2                               # old chunks deleted by the cascade


def test_replace_rejects_fewer_vectors_than_chunks(db_url):
    """zip(strict=True): a length mismatch raises instead of dropping chunks; nothing is kept."""
    async def scenario(s):
        with pytest.raises(ValueError):
            await add_doc(s, "a.pdf", ["one", "two"], np.stack([vec(1)]))
        await s.rollback()
        return (await s.scalar(db.select(db.func.count()).select_from(db.Document)),
                await db.count_chunks(s))

    assert run_with_session(db_url, scenario) == (0, 0)


def test_find_document_by_hash(db_url):
    async def scenario(s):
        await add_doc(s, "a.pdf", ["x"], np.stack([vec(1)]), content_hash="abc")
        return (await db.find_document_by_hash(s, "abc"),
                await db.find_document_by_hash(s, "nope"))

    found, missing = run_with_session(db_url, scenario)
    assert found.filename == "a.pdf" and missing is None


def test_hnsw_index_exists_with_cosine_opclass(db_url):
    async def scenario(s):
        return await s.scalar(db.text(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw'"))

    indexdef = run_with_session(db_url, scenario)
    assert indexdef is not None
    assert "USING hnsw" in indexdef
    assert "vector_cosine_ops" in indexdef
    assert "m='16'" in indexdef and "ef_construction='64'" in indexdef


def test_keyword_column_and_gin_index_exist(db_url):
    async def scenario(s):
        await add_doc(s, "it.pdf", ["Engineering laptops use configuration CFG-ENG-01."],
                      np.stack([vec(1)]))
        indexdef = await s.scalar(db.text(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_content_tsv'"))
        lexemes = await s.scalar(db.text("SELECT content_tsv::text FROM chunks"))
        return indexdef, lexemes

    indexdef, lexemes = run_with_session(db_url, scenario)
    assert "USING gin (content_tsv)" in indexdef
    # Generated by Postgres: stemmed words, stop words gone, the code whole and in parts.
    assert "'cfg-eng'" in lexemes and "'cfg'" in lexemes and "'01'" in lexemes
    assert "'laptop'" in lexemes and "'use'" not in lexemes.split(":")[0]


def test_existing_chunks_table_gets_keyword_column_without_reingest(db_url):
    """A Step-2 table (no content_tsv) with a stored row: startup adds the column and Postgres
    fills it for the existing row, so the row is keyword-searchable straight away."""
    async def step2_schema(s):
        await s.execute(db.text("DROP SCHEMA IF EXISTS step2 CASCADE"))
        await s.execute(db.text("CREATE SCHEMA step2"))
        await s.execute(db.text(
            "CREATE TABLE step2.chunks (id serial PRIMARY KEY, document_id int, page int, "
            "chunk_index int, content text, embedding vector(768), created_at timestamptz)"))
        await s.execute(db.text(
            "INSERT INTO step2.chunks (document_id, page, chunk_index, content, embedding) "
            "VALUES (1, 2, 0, 'Asset tag NTPL-LT-2027-0381 is assigned.', "
            "array_fill(0.1, ARRAY[768])::vector)"))
        await s.commit()

    async def found(s):
        return await s.scalar(db.text(
            "SELECT count(*) FROM step2.chunks "
            "WHERE content_tsv @@ websearch_to_tsquery('english', 'NTPL-LT-2027-0381')"))

    run_with_session(db_url, step2_schema)
    try:
        _start(db_url, search_path="step2, public")
        assert run_with_session(db_url, found) == 1
    finally:
        async def cleanup(s):
            await s.execute(db.text("DROP SCHEMA step2 CASCADE"))
            await s.commit()
        run_with_session(db_url, cleanup)


def test_search_query_can_use_hnsw_index(db_url):
    """EXPLAIN the app's real query (with the join and role filter).

    On a 2-row table Postgres rightly prefers "filter documents, fetch their chunks, sort";
    so for this transaction only, seq scans and explicit sorts are switched off, leaving the
    HNSW-ordered scan as the way to produce rows in distance order. This proves the query
    CAN be served by the index; on a large table the planner chooses it by cost.
    """
    from sqlalchemy.dialects import postgresql

    async def scenario(s):
        await add_doc(s, "a.pdf", ["x", "y"], np.stack([vec(1, 0), vec(0, 1)]))
        await s.execute(db.text("SET LOCAL enable_seqscan = off"))
        await s.execute(db.text("SET LOCAL enable_sort = off"))
        sql = db.vector_search_statement(vec(1, 0), k=4, tags=ALL).compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        return "\n".join((await s.execute(db.text(f"EXPLAIN {sql}"))).scalars())

    plan = run_with_session(db_url, scenario)
    assert "ix_chunks_embedding_hnsw" in plan


def _start(db_url, search_path=None):
    async def start():
        engine = db.make_engine(db_url)
        if search_path:                              # asyncpg sets it per connection
            engine = db.create_async_engine(db_url, connect_args={
                "server_settings": {"search_path": search_path}})
        try:
            await db.init_schema(engine)
        finally:
            await engine.dispose()
    asyncio.run(start())


def test_startup_fails_clearly_when_embed_dim_does_not_match_table(db_url, monkeypatch):
    monkeypatch.setattr(db, "EMBED_DIM", 3072)      # table in the test DB is vector(768)
    with pytest.raises(RuntimeError, match=r"vector\(768\) but EMBED_DIM=3072"):
        _start(db_url)


def test_startup_fails_clearly_when_table_is_from_an_older_version(db_url):
    """Simulate the pre-Step-2 chunks table (no document_id / page) in a scratch schema."""
    async def old_schema(s):
        await s.execute(db.text("DROP SCHEMA IF EXISTS legacy CASCADE"))
        await s.execute(db.text("CREATE SCHEMA legacy"))
        await s.execute(db.text(
            "CREATE TABLE legacy.chunks (id serial PRIMARY KEY, source text, chunk_index int, "
            "content text, embedding vector(768), created_at timestamptz)"))
        await s.commit()
    run_with_session(db_url, old_schema)

    try:
        with pytest.raises(RuntimeError, match=r"`chunks` is missing columns \['document_id', 'page'\]"):
            _start(db_url, search_path="legacy, public")   # public: where the vector type lives
    finally:
        async def cleanup(s):
            await s.execute(db.text("DROP SCHEMA legacy CASCADE"))
            await s.commit()
        run_with_session(db_url, cleanup)


# ---------------------------------------------------------------- concurrent startup
def test_schema_setup_waits_while_another_process_holds_the_lock(db_url):
    """Two API pods start together: the second init_schema waits for the first's lock."""
    async def scenario():
        holder, starter = db.make_engine(db_url), db.make_engine(db_url)
        try:
            async with holder.begin() as conn:        # "the other pod", mid-setup
                await conn.execute(db.text("SELECT pg_advisory_xact_lock(:k)"),
                                   {"k": db.SCHEMA_LOCK_KEY})
                task = asyncio.create_task(db.init_schema(starter))
                await asyncio.sleep(0.5)
                assert not task.done()                # blocked on the lock
            # leaving the block commits, which releases the lock
            await asyncio.wait_for(task, timeout=10)
        finally:
            await holder.dispose()
            await starter.dispose()
    asyncio.run(scenario())


def test_concurrent_schema_setup_on_an_empty_database_all_succeed(db_url):
    """Four processes create the schema at the same moment on an empty database: none fails,
    and the tables exist. (Drops the TEST database's tables; the db_url fixture recreates
    them for the next test.) Without the lock this fails on a duplicate catalog entry."""
    async def drop(s):
        await s.execute(db.text("DROP TABLE IF EXISTS chunks, documents CASCADE"))
        await s.commit()
    run_with_session(db_url, drop)

    async def start_all():
        engines = [db.make_engine(db_url) for _ in range(4)]
        try:
            await asyncio.gather(*(db.init_schema(e) for e in engines))
        finally:
            for e in engines:
                await e.dispose()
    asyncio.run(start_all())

    async def tables(s):
        return sorted((await s.execute(db.text(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"))).scalars())
    assert run_with_session(db_url, tables) == ["chunks", "documents"]
