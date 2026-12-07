"""
Database layer: async engine, the `documents` and `chunks` tables, and schema setup.

    documents  one row per ingested file: name, SHA-256 of its bytes, who may read it
    chunks     one row per (already redacted) chunk, with its page and its embedding

The embedding is a pgvector column of fixed length EMBED_DIM, which must match what the
embedding model returns (main.py asks Gemini for exactly EMBED_DIM numbers).
"""

import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import (DateTime, ForeignKey, Index, Select, String, Text, delete, func,
                        select, text)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import (AsyncEngine, AsyncSession, async_sessionmaker,
                                    create_async_engine)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(512), unique=True)    # also used in citations
    # SHA-256 of the original file bytes: identifies content without storing it.
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    allowed_roles: Mapped[List[str]] = mapped_column(ARRAY(Text))       # e.g. {all} or {hr}
    page_count: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now())


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    # ON DELETE CASCADE: deleting a document deletes its chunks in the same statement.
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page: Mapped[int]                                                # 1-based page number
    chunk_index: Mapped[int]                                         # position in the document
    content: Mapped[str] = mapped_column(Text)                       # redacted text only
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
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:
            index.create(sync_conn, checkfirst=True)


async def _check_columns(conn) -> None:
    """create_all never alters an existing table, so a table from an older app version
    would otherwise fail later with a confusing driver error."""
    for table in Base.metadata.sorted_tables:
        # to_regclass resolves the name through search_path, i.e. the same table that
        # create_all checked and that the app's queries will use.
        rows = await conn.execute(text(
            "SELECT attname FROM pg_attribute "
            "WHERE attrelid = to_regclass(:name) AND attnum > 0 AND NOT attisdropped"),
            {"name": table.name})
        missing = set(table.columns.keys()) - {r[0] for r in rows}
        if missing:
            raise RuntimeError(
                f"table `{table.name}` is missing columns {sorted(missing)}: it was created by an "
                "older version of the app. Drop it (this deletes its data), restart, "
                "and re-ingest your documents.")


async def init_schema(engine: AsyncEngine) -> None:
    """Enable pgvector and create missing tables and indexes. Safe to run on every start.

    Fails fast if existing tables don't match the code (missing columns, or a vector
    column built for a different EMBED_DIM).
    """
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        await _check_columns(conn)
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


# ---------------------------------------------------------------- documents
async def find_document_by_hash(session: AsyncSession, content_hash: str) -> Optional[Document]:
    return await session.scalar(select(Document).where(Document.content_hash == content_hash))


async def replace_document(session: AsyncSession, *, filename: str, content_hash: str,
                           allowed_roles: Sequence[str], page_count: int,
                           chunks: Sequence[Tuple[int, str]], vectors: np.ndarray) -> bool:
    """Make this the only version of `filename`: delete any older one (its chunks go with it
    via ON DELETE CASCADE), then insert the document and its chunks.

    One transaction: readers see the old version or the new one, never a mix, and a failure
    rolls back to the old version. Returns True if an older version was replaced.
    """
    # Serialise ingests of the SAME filename: without this, two concurrent requests could
    # both delete, then both insert. The lock is released at commit.
    await session.execute(select(func.pg_advisory_xact_lock(func.hashtext(filename))))
    removed = await session.execute(delete(Document).where(Document.filename == filename))

    document = Document(filename=filename, content_hash=content_hash,
                        allowed_roles=list(allowed_roles), page_count=page_count)
    session.add(document)
    await session.flush()                       # sends the INSERT so document.id is known
    session.add_all(
        Chunk(document_id=document.id, page=page, chunk_index=i, content=content, embedding=v)
        # strict=True: a length mismatch raises instead of silently dropping chunks.
        for i, ((page, content), v) in enumerate(zip(chunks, vectors, strict=True))
    )
    await session.commit()
    return removed.rowcount > 0


# ---------------------------------------------------------------- search
def search_statement(query: np.ndarray, k: int, roles: Sequence[str]) -> Select:
    """The top-k query over chunks the given roles may read.

    `ORDER BY distance LIMIT k` is the shape the HNSW index can serve. `<=>` is pgvector's
    cosine distance (0 = same direction, 2 = opposite), so similarity = 1 - distance.
    `&&` (overlap) keeps a chunk if its document allows ANY of the caller's roles.
    """
    distance = Chunk.embedding.cosine_distance(query)
    return (select(Chunk.content, Document.filename, Chunk.page,
                   (1 - distance).label("similarity"))
            .join(Document, Chunk.document_id == Document.id)
            .where(Document.allowed_roles.overlap(list(roles)))
            .order_by(distance)
            .limit(k))


async def search(session: AsyncSession, query: np.ndarray, k: int,
                 roles: Sequence[str]) -> List[Tuple[str, str, int, float]]:
    """Top-k [(chunk, filename, page, cosine similarity)], best first. No threshold here.

    With HNSW the result is approximate: a true nearest chunk can occasionally be missed.
    The role filter is applied to the index's candidates, so with very selective roles
    fewer than k rows can come back.
    """
    rows = await session.execute(search_statement(query, k, roles))
    return [(content, filename, page, float(sim)) for content, filename, page, sim in rows]


async def count_chunks(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Chunk))


async def count_chunks_by_filename(session: AsyncSession,
                                   filenames: Sequence[str]) -> Dict[str, int]:
    """filename -> number of stored chunks (0 for a file with no stored document)."""
    rows = await session.execute(
        select(Document.filename, func.count(Chunk.id))
        .outerjoin(Chunk, Chunk.document_id == Document.id)
        .where(Document.filename.in_(list(filenames)))
        .group_by(Document.filename))
    stored = {name: count for name, count in rows}
    return {name: stored.get(name, 0) for name in filenames}
