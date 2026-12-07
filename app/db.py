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
from sqlalchemy import DateTime, String, Text, delete, func, select, text
from sqlalchemy.ext.asyncio import (AsyncEngine, AsyncSession, async_sessionmaker,
                                    create_async_engine)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = int(os.getenv("EMBED_DIM", "3072"))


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


def make_engine(url: str) -> AsyncEngine:
    # pool_pre_ping: test a pooled connection before using it, so a DB restart
    # doesn't surface as an error on the next request.
    return create_async_engine(url, pool_pre_ping=True)


async def init_schema(engine: AsyncEngine) -> None:
    """Enable pgvector and create missing tables. Safe to run on every start."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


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


async def search(session: AsyncSession, query: np.ndarray, k: int) -> List[Tuple[str, str, float]]:
    """Top-k [(chunk, source, cosine similarity)], best first. Threshold NOT applied here.

    `<=>` is pgvector's cosine distance (0 = same direction, 2 = opposite),
    so similarity = 1 - distance, the same number the old NumPy version computed.
    """
    distance = Chunk.embedding.cosine_distance(query)
    stmt = (select(Chunk.content, Chunk.source, (1 - distance).label("similarity"))
            .order_by(distance)
            .limit(k))
    rows = await session.execute(stmt)
    return [(content, source, float(sim)) for content, source, sim in rows]


async def count_chunks(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Chunk))
