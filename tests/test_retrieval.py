"""Hybrid retrieval: keyword query, RRF, roles, and the searches on real Postgres (fake embedder)."""

import asyncio
import threading
import time

import numpy as np
import pytest

from app import db, retrieval, roles
from app.retrieval import Candidate, keyword_query, rrf
from tests.conftest import add_doc, run_with_session, vec


# ---------------------------------------------------------------- keyword query
@pytest.mark.parametrize("question, expected", [
    ("How many casual leave days?", "How or many or casual or leave or days"),
    ("What is CFG-ENG-01?", "What or is or CFG-ENG-01"),           # code kept whole
    ('asset "NTPL-LT-2027-0381"', "asset or NTPL-LT-2027-0381"),    # quotes stripped
    ("leave -sick", "leave or sick"),                               # no NOT operator
    ("sick or casual leave", "sick or casual or leave"),            # the word "or" dropped
    ("leave Leave LEAVE", "leave"),                                 # duplicates dropped
    ("?!", ""),
])
def test_keyword_query(question, expected):
    assert keyword_query(question) == expected


# ---------------------------------------------------------------- RRF
def hit(chunk_id, score=0.0):
    return db.Hit(f"chunk {chunk_id}", "f.pdf", 1, score, chunk_id)


def test_rrf_on_a_hand_made_example():
    """vector: A B C   keyword: C D   (k = 60, ranks from 1)

    A = 1/61   B = 1/62   C = 1/63 + 1/61   D = 1/62
    C is first: found by both. B and D tie; the lower chunk_id goes first.
    """
    A, B, C, D = 1, 2, 3, 4
    fused = rrf([hit(A, 0.9), hit(B, 0.8), hit(C, 0.7)], [hit(C), hit(D)], k=60)

    assert [c.chunk_id for c in fused] == [C, A, B, D]
    scores = {c.chunk_id: c.rrf_score for c in fused}
    assert scores[C] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[A] == pytest.approx(1 / 61)
    assert scores[B] == scores[D] == pytest.approx(1 / 62)
    c = fused[0]
    assert (c.vector_rank, c.vector_similarity, c.keyword_rank) == (3, 0.7, 1)
    d = fused[3]
    assert (d.vector_rank, d.vector_similarity, d.keyword_rank) == (None, None, 2)


def test_rrf_keeps_only_the_limit():
    fused = rrf([hit(i) for i in range(1, 31)], [hit(i) for i in range(31, 41)], limit=20)
    assert len(fused) == 20


# ---------------------------------------------------------------- roles
def test_role_tags():
    assert roles.tags_for("all") == ("all",)
    assert roles.tags_for("hr") == ("all", "hr")
    with pytest.raises(ValueError, match="unknown role 'admin'"):
        roles.tags_for("admin")


# ---------------------------------------------------------------- searches (real Postgres)
def test_keyword_search_filters_by_role_inside_sql(db_url):
    async def scenario(s):
        await add_doc(s, "public.pdf", ["Laptop asset NTPL-LT-2027-0381 is assigned."],
                      np.stack([vec(1)]), roles=["all"])
        await add_doc(s, "onboarding.pdf", ["Asset NTPL-LT-2027-0381 issued to the new hire."],
                      np.stack([vec(1)]), roles=["hr"])
        q = keyword_query("NTPL-LT-2027-0381")
        return ({h.filename for h in await db.keyword_search(s, q, 20, ["all"])},
                {h.filename for h in await db.keyword_search(s, q, 20, ["all", "hr"])})

    everyone, hr_staff = run_with_session(db_url, scenario)
    assert everyone == {"public.pdf"}
    assert hr_staff == {"public.pdf", "onboarding.pdf"}


def test_keyword_search_ranks_more_matching_words_higher(db_url):
    async def scenario(s):
        await add_doc(s, "leave.pdf", ["Annual leave is 24 days.",
                                       "Casual leave is 8 days per year."],
                      np.stack([vec(1), vec(1)]))
        return await db.keyword_search(s, keyword_query("How many casual leave days?"), 20, ["all"])

    hits = run_with_session(db_url, scenario)
    assert [h.content for h in hits] == ["Casual leave is 8 days per year.",
                                        "Annual leave is 24 days."]
    assert hits[0].score > hits[1].score


def test_keyword_query_can_use_the_gin_index(db_url):
    """Same idea as the HNSW EXPLAIN test. A GIN index only supports BITMAP scans, so plain
    seq and index scans are switched off for this transaction; the planner must then read
    chunks through a bitmap scan on the GIN index. On a large table it chooses this by cost."""
    from sqlalchemy.dialects import postgresql

    async def scenario(s):
        await add_doc(s, "a.pdf", ["CFG-ENG-01 laptops"], np.stack([vec(1)]))
        await s.execute(db.text("SET LOCAL enable_seqscan = off"))
        await s.execute(db.text("SET LOCAL enable_indexscan = off"))
        sql = db.keyword_search_statement("CFG-ENG-01", 20, ["all"]).compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
        return "\n".join((await s.execute(db.text(f"EXPLAIN {sql}"))).scalars())

    plan = run_with_session(db_url, scenario)
    assert "Bitmap Index Scan on ix_chunks_content_tsv" in plan


def length_rerank(question, texts):
    """Fake cross-encoder: prefers chunks mentioning the code in the question."""
    return [10.0 if "CFG-ENG-01" in t else -float(i) for i, t in enumerate(texts)]


def test_exact_code_is_found_by_keyword_search_despite_a_poor_vector_rank(db_url):
    """25 decoys point the same way as the question; the CFG-ENG-01 chunk points elsewhere,
    so it is NOT in the vector top 20. Keyword search still finds it at rank 1, RRF keeps it,
    and the reranker puts it first.

    Needs 20 candidates: the decoys also match "laptop", so ~20 of them are in BOTH lists and
    outscore a keyword-only rank 1 in RRF (2/(60+r) > 1/61 for r up to ~60). With the
    default 15 the code would be cut. On the real corpus codes still score 1.00 with 15
    (Step 5 eval), but this is the trade-off of a smaller candidate count."""
    async def scenario(s):
        await add_doc(s, "decoys.pdf", [f"General laptop guidance part {i}." for i in range(25)],
                      np.stack([vec(1, 0.01 * i) for i in range(25)]))
        await add_doc(s, "it.pdf", ["Engineering laptops use configuration CFG-ENG-01."],
                      np.stack([vec(0, 1)]))
        return await retrieval.retrieve(s, "Which laptop is CFG-ENG-01?", ["all"],
                                        embed_query=lambda q: vec(1, 0), rerank=length_rerank,
                                        n_candidates=20)

    result = run_with_session(db_url, scenario)
    code = next(c for c in result.candidates if "CFG-ENG-01" in c.content)
    assert code.vector_rank is None                 # outside the vector top 20
    assert code.keyword_rank == 1
    assert result.candidates[0] is code             # reranked to the top
    assert len(result.candidates) == 20
    assert set(result.timings_ms) == {"embed", "keyword", "vector", "rerank"}


def test_embedding_and_keyword_search_run_concurrently(db_url, monkeypatch):
    """Both fakes wait at a barrier that opens only when BOTH have started. If retrieve()
    ran them one after the other, the first would wait alone until the timeout and the
    barrier would break (BrokenBarrierError). No wall-clock threshold, so a busy machine
    can't make it fail; the timeout only bounds how long a real failure takes."""
    both_started = threading.Barrier(2, timeout=5)
    real_keyword_search = db.keyword_search

    async def keyword_search_at_barrier(*args):
        # Wait in a worker thread, so the event loop stays free to start the embedding.
        await asyncio.to_thread(both_started.wait)
        return await real_keyword_search(*args)

    def embed_at_barrier(question):
        both_started.wait()                         # blocking, like the Gemini SDK call
        return vec(1, 0)

    monkeypatch.setattr(db, "keyword_search", keyword_search_at_barrier)

    result = run_with_session(db_url, lambda s: retrieval.retrieve(
        s, "leave", ["all"], embed_query=embed_at_barrier, rerank=length_rerank))
    assert result.candidates == []                  # empty database: it simply completed
    assert not both_started.broken


def test_no_candidates_means_no_rerank_call(db_url):
    def rerank_must_not_run(question, texts):
        pytest.fail("reranker called with nothing to rank")

    result = run_with_session(db_url, lambda s: retrieval.retrieve(
        s, "anything", ["all"], embed_query=lambda q: vec(1, 0), rerank=rerank_must_not_run))
    assert result.candidates == []


# ---------------------------------------------------------------- roles on the real sample PDFs
HR_ONLY = {"Nexora_Compensation_Guidelines_HR_Only.pdf", "Nexora_Onboarding_Form_PII_Test.pdf"}
PROBES = ["NTPL-LT-2027-0381", "salary band BND-G3", "new joiner onboarding form",
          "compensation review increment", "How many casual leave days?", "laptop"]


@pytest.fixture(scope="module")
def sample_corpus(_db_available):
    """The 5 sample PDFs, redacted and ingested with the fake embedder from test_ingest."""
    from tests.conftest import _reset_db
    from tests.test_ingest import SAMPLE_DOCS, run_ingest
    asyncio.run(_reset_db(_db_available))
    run_ingest(_db_available, SAMPLE_DOCS)
    return _db_available


def found_files(url, tags):
    """Every filename either search returns for any probe, with the given tags."""
    from tests.test_ingest import fake_embed

    async def scenario(s):
        files = set()
        for probe in PROBES:
            query_vector = fake_embed([probe], "RETRIEVAL_QUERY")[0]
            files |= {h.filename for h in await db.vector_search(s, query_vector, 50, tags)}
            files |= {h.filename for h in await db.keyword_search(s, keyword_query(probe), 50, tags)}
        return files
    return run_with_session(url, scenario)


def test_role_all_never_receives_hr_documents_from_either_search(sample_corpus):
    assert found_files(sample_corpus, roles.tags_for("all")).isdisjoint(HR_ONLY)


def test_role_hr_receives_hr_documents(sample_corpus):
    assert HR_ONLY <= found_files(sample_corpus, roles.tags_for("hr"))
