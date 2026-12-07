"""
Database layer: async engine, the `chunks` table, and schema setup.

One row per chunk. The embedding is a pgvector column of fixed length EMBED_DIM,
which must match what the embedding model returns (main.py asks Gemini for exactly
EMBED_DIM numbers, so the two always agree).
"""

import os
from datetime import datetime
from typing import List, Tuple

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Index, Select, String, Text, delete, func, select, text
from sqlalchemy.ext.asyncio import (AsyncEngine, AsyncSession, async_sessionmaker,
                                    create_async_engine)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))


class Base(DeclarativeBase):
    pass


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(512), index=True)   # document name, for citations
    chunk_index: Mapped[int]                                         # position inside the document
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[np.ndarray] = mapped_column(Vector(EMBED_DIM))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        # HNSW graph index for approximate nearest-neighbour search.
        # vector_cosine_ops must match the operator the query uses (<=>, cosine distance);
        # with a different opclass Postgres would silently ignore the index.
        # m: links per node; ef_construction: build-time candidate list (pgvector defaults).
        Index("ix_chunks_embedding_hnsw", "embedding",
              postgresql_using="hnsw",
              postgresql_with={"m": 16, "ef_construction": 64},
              postgresql_ops={"embedding": "vector_cosine_ops"}),
    )


def make_engine(url: str) -> AsyncEngine:
    # pool_pre_ping: test a pooled connection before using it, so a DB restart
    # doesn't surface as an error on the next request.
    return create_async_engine(url, pool_pre_ping=True)


def _create_missing_indexes(sync_conn) -> None:
    # create_all only builds indexes together with a NEW table; this also adds
    # indexes declared later to a table that already exists.
    for index in Chunk.__table__.indexes:
        index.create(sync_conn, checkfirst=True)


async def init_schema(engine: AsyncEngine) -> None:
    """Enable pgvector and create missing tables and indexes. Safe to run on every start.

    Fails fast if an existing table was built for a different EMBED_DIM: create_all never
    alters a table, so otherwise the first insert would fail with a confusing driver error.
    """
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        # For a pgvector column, atttypmod holds the declared number of dimensions.
        column_dims = await conn.scalar(text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"))
        if column_dims != EMBED_DIM:
            raise RuntimeError(
                f"chunks.embedding is vector({column_dims}) but EMBED_DIM={EMBED_DIM}. "
                "Changing the embedding size needs a new table: drop `chunks` "
                "(this deletes stored chunks), restart, and re-ingest your documents.")
        await conn.run_sync(_create_missing_indexes)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: objects stay readable after commit (no surprise lazy reloads).
    return async_sessionmaker(engine, expire_on_commit=False)


# ---------------------------------------------------------------- vector store
async def replace_chunks(session: AsyncSession, source: str, chunks: List[str],
                         vectors: np.ndarray) -> int:
    """Make `chunks` the only rows for `source`. Returns how many old rows were removed.

    Delete + insert happen in one transaction: readers see either the old version
    or the new one, never a mix, and a failure rolls back to the old version.
    """
    # Serialise ingests of the SAME source: without this, two concurrent requests could
    # both delete, then both insert, leaving duplicates. The lock is released at commit.
    await session.execute(select(func.pg_advisory_xact_lock(func.hashtext(source))))
    removed = await session.execute(delete(Chunk).where(Chunk.source == source))
    session.add_all(
        Chunk(source=source, chunk_index=i, content=c, embedding=v)
        for i, (c, v) in enumerate(zip(chunks, vectors))
    )
    await session.commit()
    return removed.rowcount


def search_statement(query: np.ndarray, k: int) -> Select:
    """The top-k query. `ORDER BY distance LIMIT k` is the shape the HNSW index can serve.

    `<=>` is pgvector's cosine distance (0 = same direction, 2 = opposite),
    so similarity = 1 - distance, the same number the old NumPy version computed.
    """
    distance = Chunk.embedding.cosine_distance(query)
    return (select(Chunk.content, Chunk.source, (1 - distance).label("similarity"))
            .order_by(distance)
            .limit(k))


async def search(session: AsyncSession, query: np.ndarray, k: int) -> List[Tuple[str, str, float]]:
    """Top-k [(chunk, source, cosine similarity)], best first. Threshold NOT applied here.

    With HNSW the result is approximate: a true nearest chunk can occasionally be missed.
    """
    rows = await session.execute(search_statement(query, k))
    return [(content, source, float(sim)) for content, source, sim in rows]


async def count_chunks(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Chunk))
