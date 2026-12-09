"""
Shared test setup: a real PostgreSQL + pgvector test database.

URL: TEST_DATABASE_URL if set, otherwise built from POSTGRES_USER / POSTGRES_PASSWORD
(environment or .env) pointing at the compose database `policy_rag_test` on localhost.
If the database can't be reached, DB tests are skipped (the URL is never printed,
because it contains the password).
"""

import asyncio
import os
from pathlib import Path

import pytest
from sqlalchemy import text

from app import db

ROOT = Path(__file__).resolve().parent.parent
# Serve a tiny fake frontend build, so the page tests need no Node. Set before app.main is
# imported (it reads FRONTEND_DIR once). The real build is checked in test_frontend_build.
os.environ["FRONTEND_DIR"] = str(ROOT / "tests" / "fixtures" / "frontend_dist")


def _dotenv() -> dict:
    """Minimal .env reader (KEY=VALUE lines), so tests need no extra dependency."""
    path = ROOT / ".env"
    if not path.exists():
        return {}
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            pairs[key.strip()] = value.strip()
    return pairs


def _test_db_url() -> str | None:
    if os.getenv("TEST_DATABASE_URL"):
        return os.environ["TEST_DATABASE_URL"]
    env = {**_dotenv(), **os.environ}
    user, password = env.get("POSTGRES_USER"), env.get("POSTGRES_PASSWORD")
    if not (user and password):
        return None
    port = env.get("POSTGRES_PORT", "5432")
    # 127.0.0.1, not "localhost": on Windows "localhost" tries IPv6 first and each
    # connection waits for that to fail before falling back.
    return f"postgresql+asyncpg://{user}:{password}@127.0.0.1:{port}/policy_rag_test"


class _MaskedURL(str):
    """The real URL as a string (for create_engine), but its repr hides it: pytest prints the
    repr of the arguments in a failing `assert run_with_session(db_url, ...)`, and the URL
    contains the database password."""
    def __repr__(self) -> str:
        return "'<test database URL>'"


TEST_DB_URL = _MaskedURL(_test_db_url()) if _test_db_url() else None


async def _reset_db(url: str) -> None:
    engine = db.make_engine(url)
    try:
        await db.init_schema(engine)
        async with engine.begin() as conn:
            await conn.execute(text("TRUNCATE documents, chunks RESTART IDENTITY"))
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def _db_available() -> str:
    """Checked once per test run, so a missing database costs one timeout, not one per test."""
    if TEST_DB_URL is None:
        pytest.skip("No test database configured (set POSTGRES_* in .env or TEST_DATABASE_URL)")
    try:
        asyncio.run(_reset_db(TEST_DB_URL))
    except (OSError, ConnectionError) as e:
        pytest.skip(f"Test database not reachable ({type(e).__name__}); "
                    "run: docker compose up -d db")
    return TEST_DB_URL


@pytest.fixture
def db_url(_db_available) -> str:
    """A reachable, empty test database (tables emptied before each test), or skip."""
    asyncio.run(_reset_db(_db_available))
    return _db_available


def run_with_session(url: str, fn):
    """Run `await fn(session)` on a fresh engine in its own event loop; return the result."""
    async def main():
        engine = db.make_engine(url)
        try:
            async with db.make_sessionmaker(engine)() as session:
                return await fn(session)
        finally:
            await engine.dispose()
    return asyncio.run(main())


async def add_doc(session, filename, chunks, vectors, roles=("all",), content_hash=None):
    """Store a test document; `chunks` are plain strings (page 1) or (page, text) pairs."""
    pairs = [c if isinstance(c, tuple) else (1, c) for c in chunks]
    return await db.replace_document(
        session, filename=filename, content_hash=content_hash or f"hash-of-{filename}",
        allowed_roles=list(roles), page_count=max(p for p, _ in pairs),
        chunks=pairs, vectors=vectors)


def vec(*values: float):
    """A test embedding: the given values, zero-padded to the column length."""
    import numpy as np
    v = np.zeros(db.EMBED_DIM, dtype=np.float32)
    v[:len(values)] = values
    return v


# ---------------------------------------------------------------- API client with fakes
@pytest.fixture
def no_backoff(monkeypatch):
    """Retries wait 0 s (the backoff itself is tested in test_gemini_retry.py)."""
    from app import gemini_retry
    monkeypatch.setattr(gemini_retry, "BACKOFF_BASE_S", 0)


@pytest.fixture
def client(db_url, monkeypatch, no_backoff):
    """API client on an empty test database. `with` runs the app's startup/shutdown.
    Gemini and the cross-encoder are faked (tests/fakes.py); the real reranker is covered
    by test_rerank.py. The LLM is unset: a test that reaches it must call use_llm()."""
    from fastapi.testclient import TestClient

    import app.main as rag
    from tests.fakes import fake_embed, fake_rerank

    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "rerank_scores", fake_rerank)
    monkeypatch.setattr(rag.rerank, "get_reranker", lambda: None)
    monkeypatch.setattr(rag.rerank, "is_loaded", lambda: True)
    with TestClient(rag.app) as c:
        yield c


@pytest.fixture
def use_llm(monkeypatch):
    """use_llm(*script, reply=fn) installs a FakeLLM as the streaming chat model."""
    import app.main as rag
    from tests.fakes import FakeLLM

    def install(*script, reply=None):
        fake = FakeLLM(*script, reply=reply)
        monkeypatch.setattr(rag, "stream_llm", fake)
        return fake
    return install
