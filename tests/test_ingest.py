"""Ingestion tests: extraction, chunking, batching (this file) and the full pipeline (below)."""

from pathlib import Path

import numpy as np
import pytest

from app import ingest

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
LEAVE_PDF = SAMPLE_DOCS / "Nexora_Leave_Policy.pdf"


# ---------------------------------------------------------------- extraction
def test_extract_pages_keeps_one_entry_per_page():
    pages = ingest.extract_pages(LEAVE_PDF)
    assert len(pages) == 4
    assert "Purpose" in pages[0]
    assert "Leave Entitlement Summary" in pages[1]


def test_footers_and_orphan_bullets_are_removed():
    pages = ingest.extract_pages(LEAVE_PDF)
    assert not any("Page 2 of 4" in p for p in pages)
    assert not any(line.strip() == "•" for p in pages for line in p.splitlines())


def test_clean_page_keeps_normal_lines():
    text = "4. Annual Leave\n•\nEmployees earn 2 days\nNexora – Leave Policy (Sample) · Page 2 of 4"
    assert ingest.clean_page(text) == "4. Annual Leave\nEmployees earn 2 days"


# ---------------------------------------------------------------- chunking
def test_chunking_overlaps():
    text = " ".join(f"w{i}" for i in range(450))
    chunks = ingest.chunk_text(text, size=200, overlap=30)
    assert len(chunks) == 3
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]   # 30-word overlap
    assert chunks[-1].split()[-1] == "w449"                     # nothing lost at the end


def test_chunks_never_cross_page_boundaries():
    pages = [" ".join(f"a{i}" for i in range(250)), "", " ".join(f"c{i}" for i in range(10))]
    chunks = ingest.chunk_pages(pages, size=200, overlap=30)

    assert [p for p, _ in chunks] == [1, 1, 3]                  # empty page 2 -> no chunk
    assert all(w.startswith("a") for w in chunks[1][1].split()) # page-1 tail stays on page 1
    assert chunks[2][1].split()[0] == "c0"                      # page 3 starts fresh


# ---------------------------------------------------------------- batching
def test_embedding_is_batched_and_keeps_order():
    calls = []

    def fake_embed(texts, task_type):
        calls.append((len(texts), task_type))
        return np.array([[float(t)] for t in texts])

    texts = [str(i) for i in range(250)]
    vectors = ingest.embed_in_batches(texts, fake_embed, batch_size=100)

    assert calls == [(100, "RETRIEVAL_DOCUMENT"), (100, "RETRIEVAL_DOCUMENT"),
                     (50, "RETRIEVAL_DOCUMENT")]
    assert vectors[:, 0].tolist() == [float(i) for i in range(250)]


def test_embedding_that_returns_too_few_vectors_fails_loudly():
    """gemini-embedding-2 once merged a list of texts into ONE vector; zip() then silently
    stored only the first chunk. A count mismatch must now be an error."""
    def merging_embed(texts, task_type):
        return np.ones((1, 3))                      # one vector, whatever the input

    with pytest.raises(ValueError, match="1 vectors for 3 texts"):
        ingest.embed_in_batches(["a", "b", "c"], merging_embed)


# ================================================================ full pipeline (real DB)
import asyncio
import json
import logging
import os
import shutil
import zlib

from app import db, pii
from tests.conftest import _reset_db

ONBOARDING = "Nexora_Onboarding_Form_PII_Test.pdf"
INSURANCE = "Nexora_Employee_Insurance_Policy.pdf"

# From the onboarding form: must never be stored (spaces removed when compared, so a
# phone number split differently still counts).
ONBOARDING_SECRETS = ["ABCPK1234F", "2345 6789 0123", "Z1234567", "001234567890",
                      "+91 98765 43210", "+91 91234 56789", "+91 99887 76655"]
ONBOARDING_PERSONAL = ["Ravi Kumar", "Shanmugam", "Lakshmi Ravi", "Anika Ravi",
                       "Karthik Venkatesh", "@example.com", "Lotus Residency", "620001",
                       "14 March 1994", "22 August 1996", "05 June 2022"]


def fake_embed(texts, task_type):
    """Deterministic, non-zero fake vectors: one 'word bucket' per text plus a constant."""
    v = np.zeros((len(texts), db.EMBED_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        v[i, zlib.crc32(t.encode()) % (db.EMBED_DIM - 1)] = 1.0
        v[i, -1] = 1.0
    return v


def too_few_embed(texts, task_type):
    """Like the old bug: one vector fewer than asked for."""
    return fake_embed(texts, task_type)[:-1]


def run_ingest(url, directory, force=False, embed_fn=fake_embed):
    async def main():
        engine = db.make_engine(url)
        try:
            await db.init_schema(engine)
            return await ingest.ingest_directory(db.make_sessionmaker(engine), directory,
                                                 embed_fn, force=force)
        finally:
            await engine.dispose()
    return asyncio.run(main())


def stored_rows(url):
    """[(filename, allowed_roles, page_count, page, content)] for every stored chunk."""
    async def main():
        engine = db.make_engine(url)
        try:
            async with db.make_sessionmaker(engine)() as s:
                rows = await s.execute(
                    db.select(db.Document.filename, db.Document.allowed_roles,
                              db.Document.page_count, db.Chunk.page, db.Chunk.content)
                    .join(db.Document, db.Chunk.document_id == db.Document.id)
                    .order_by(db.Document.filename, db.Chunk.chunk_index))
                return [tuple(r) for r in rows]
        finally:
            await engine.dispose()
    return asyncio.run(main())


def no_spaces(s):
    return s.replace(" ", "")


@pytest.fixture(scope="module")
def ingested(_db_available):
    """Ingest the 5 sample PDFs once; tests below read this snapshot."""
    asyncio.run(_reset_db(_db_available))
    reports = run_ingest(_db_available, SAMPLE_DOCS)
    return {"reports": {r.filename: r for r in reports}, "rows": stored_rows(_db_available)}


def chunks_of(ingested, filename):
    return [content for name, _, _, _, content in ingested["rows"] if name == filename]


def test_onboarding_secrets_appear_in_no_stored_chunk(ingested):
    everything = no_spaces(" ".join(content for *_, content in ingested["rows"]))
    for secret in ONBOARDING_SECRETS:
        assert no_spaces(secret) not in everything, "a secret value was stored"


def test_onboarding_personal_details_are_redacted_too(ingested):
    text = " ".join(chunks_of(ingested, ONBOARDING))
    leaked = [p for p in ONBOARDING_PERSONAL if p in text]
    assert leaked == []
    for placeholder in ["<PERSON>", "<PAN>", "<AADHAAR>", "<PASSPORT>", "<BANK_ACCOUNT>",
                        "<PHONE_NUMBER>", "<EMAIL_ADDRESS>", "<ADDRESS>", "<DATE_OF_BIRTH>"]:
        assert placeholder in text


def test_business_information_on_onboarding_form_remains(ingested):
    text = " ".join(chunks_of(ingested, ONBOARDING))
    for kept in ["Software Engineer", "G2", "Engineering", "Chennai"]:
        assert kept in text


def test_allowlisted_escalation_contacts_survive(ingested):
    text = " ".join(chunks_of(ingested, INSURANCE))
    for kept in ["Meera Krishnan", "Kavitha Suresh", "Ramesh Narayanan",
                 "hrmanager@nexora.example", "insurance@nexora.example",
                 "support@medbridge.example", "Orion Business Park"]:
        assert kept in text, f"allow-listed '{kept}' was redacted"


def test_people_not_on_the_allowlist_are_redacted(ingested):
    """Every other person named anywhere in the sample documents."""
    everything = " ".join(content for *_, content in ingested["rows"])
    for gone in ["Arjun Raman", "arjun.raman@nexora.example", "Priya Raman", "Aditya Raman",
                 "Anitha Rajan", "Vikram Menon", "Divya Srinivasan", "Suresh Iyer",
                 "Lakshmi Venkatesan", "Rajesh Subramanian"]:
        assert gone not in everything


def test_every_chunk_has_a_valid_page_and_manifest_roles(ingested):
    manifest = json.loads((SAMPLE_DOCS / "manifest.json").read_text())
    assert {name for name, *_ in ingested["rows"]} == set(manifest)
    for filename, roles, page_count, page, _ in ingested["rows"]:
        assert 1 <= page <= page_count
        assert roles == manifest[filename]


def test_footers_are_not_stored(ingested):
    assert not any("Page 1 of" in content for *_, content in ingested["rows"])


def test_report_counts_per_type_and_contains_no_values(ingested):
    report = ingested["reports"][ONBOARDING]
    assert report.status == "ingested"
    assert report.pages == 3
    for entity, expected in [("PAN", 1), ("AADHAAR", 1), ("PASSPORT", 1), ("BANK_ACCOUNT", 1),
                             ("PHONE_NUMBER", 3), ("ADDRESS", 1)]:
        assert report.redactions[entity] == expected, entity

    table = ingest.format_report(list(ingested["reports"].values()))
    assert table.splitlines()[0].split()[:7] == ["filename", "status", "pages", "chunks",
                                                 "stored", "PERSON", "PHONE_NUMBER"]
    assert all(no_spaces(s) not in no_spaces(table) for s in ONBOARDING_SECRETS)


def test_stored_chunk_counts_match_the_report(ingested):
    reports = ingested["reports"].values()
    assert all(r.stored == r.chunks > 0 for r in reports)
    assert sum(r.stored for r in reports) == len(ingested["rows"])
    assert ingest.count_mismatches(list(reports)) == []


def test_ingesting_the_same_files_again_creates_no_duplicates(ingested, _db_available):
    second = run_ingest(_db_available, SAMPLE_DOCS)
    assert {r.status for r in second} == {"skipped"}
    assert stored_rows(_db_available) == ingested["rows"]


# ---------------------------------------------------------------- isolated scenarios
@pytest.fixture
def docs_dir(tmp_path):
    """An empty folder for a custom manifest + PDFs."""
    return tmp_path


def write_manifest(directory, mapping):
    (directory / "manifest.json").write_text(json.dumps(mapping))


def test_changed_file_with_same_name_replaces_old_version(db_url, docs_dir):
    shutil.copy(LEAVE_PDF, docs_dir / "policy.pdf")
    write_manifest(docs_dir, {"policy.pdf": ["all"]})
    first = run_ingest(db_url, docs_dir)[0]

    shutil.copy(SAMPLE_DOCS / "Nexora_IT_Asset_and_Laptop_Policy.pdf", docs_dir / "policy.pdf")
    second = run_ingest(db_url, docs_dir)[0]

    rows = stored_rows(db_url)
    assert (first.status, second.status) == ("ingested", "replaced")
    assert len(rows) == second.chunks                         # old chunks gone
    assert any("Laptop" in content for *_, content in rows)
    assert not any("Casual Leave" in content for *_, content in rows)


def test_force_reingests_unchanged_files(db_url, docs_dir):
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")
    write_manifest(docs_dir, {"leave.pdf": ["all"]})
    run_ingest(db_url, docs_dir)
    forced = run_ingest(db_url, docs_dir, force=True)[0]
    assert forced.status == "replaced"
    assert len(stored_rows(db_url)) == forced.chunks


def test_too_few_vectors_writes_nothing_and_keeps_the_old_version(db_url, docs_dir):
    shutil.copy(LEAVE_PDF, docs_dir / "policy.pdf")
    write_manifest(docs_dir, {"policy.pdf": ["all"]})

    with pytest.raises(ValueError, match="vectors for"):      # fresh database: nothing stored
        run_ingest(db_url, docs_dir, embed_fn=too_few_embed)
    assert stored_rows(db_url) == []

    run_ingest(db_url, docs_dir)                              # a good version is stored
    good = stored_rows(db_url)
    shutil.copy(SAMPLE_DOCS / "Nexora_IT_Asset_and_Laptop_Policy.pdf", docs_dir / "policy.pdf")
    with pytest.raises(ValueError, match="vectors for"):      # failed replace: old one stays
        run_ingest(db_url, docs_dir, embed_fn=too_few_embed)
    assert stored_rows(db_url) == good


def zero_second_chunk(texts, task_type):
    """fake_embed, but the second text of the document comes back as an all-zero vector."""
    vectors = fake_embed(texts, task_type)
    vectors[1] = 0
    return vectors


def test_an_empty_embedding_fails_loudly_writes_nothing_and_keeps_the_old_version(
        db_url, docs_dir):
    shutil.copy(LEAVE_PDF, docs_dir / "policy.pdf")
    write_manifest(docs_dir, {"policy.pdf": ["all"]})

    with pytest.raises(db.ZeroEmbeddingError,
                       match=r"policy\.pdf: .*empty vector for chunk 2 \(page \d+\); "
                             r"nothing was written"):
        run_ingest(db_url, docs_dir, embed_fn=zero_second_chunk)
    assert stored_rows(db_url) == []                          # fresh database: nothing stored

    run_ingest(db_url, docs_dir)                              # a good version is stored
    good = stored_rows(db_url)
    shutil.copy(SAMPLE_DOCS / "Nexora_IT_Asset_and_Laptop_Policy.pdf", docs_dir / "policy.pdf")
    with pytest.raises(db.ZeroEmbeddingError):                # failed replace: old one stays
        run_ingest(db_url, docs_dir, embed_fn=zero_second_chunk)
    assert stored_rows(db_url) == good


def test_whitespace_only_chunks_are_never_embedded_or_stored(db_url, docs_dir, monkeypatch):
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")
    write_manifest(docs_dir, {"leave.pdf": ["all"]})
    monkeypatch.setattr(ingest, "chunk_pages", lambda pages: [
        (1, "Annual leave is 24 days."), (1, "   "), (2, "\n\t "), (2, "")])
    sent = []

    def recording_embed(texts, task_type):
        sent.extend(texts)
        return fake_embed(texts, task_type)

    report = run_ingest(db_url, docs_dir, embed_fn=recording_embed)[0]
    assert len(sent) == 1 and "Annual leave is 24 days." in sent[0]
    assert report.chunks == 1
    assert [content for *_, content in stored_rows(db_url)] == ["Annual leave is 24 days."]


def test_model_sees_prefixed_chunks_but_database_stores_plain_ones(db_url, docs_dir):
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")
    write_manifest(docs_dir, {"leave.pdf": ["all"]})
    sent = []

    def recording_embed(texts, task_type):
        sent.extend(texts)
        return fake_embed(texts, task_type)

    run_ingest(db_url, docs_dir, embed_fn=recording_embed)
    stored = [content for *_, content in stored_rows(db_url)]
    prefix = "title: leave.pdf | text: "

    assert sent and all(t.startswith(prefix) for t in sent)
    assert [t[len(prefix):] for t in sent] == stored          # same chunks, same order
    assert not any(c.startswith("title:") for c in stored)


def test_cli_rejects_an_unknown_embedding_model(cli_env, capsys, monkeypatch):
    from app import embedding_rules
    monkeypatch.setattr(embedding_rules, "EMBED_MODEL", "made-up-model")
    assert ingest.main([str(cli_env)]) == 1
    assert "'made-up-model' has no embedding rules" in capsys.readouterr().err
    assert stored_rows(os.environ["DATABASE_URL"]) == []      # nothing ingested


def test_pdf_missing_from_manifest_fails_before_anything_is_written(db_url, docs_dir):
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")
    shutil.copy(SAMPLE_DOCS / ONBOARDING, docs_dir / "forgotten.pdf")
    write_manifest(docs_dir, {"leave.pdf": ["all"]})

    with pytest.raises(ingest.ManifestError, match="forgotten.pdf"):
        run_ingest(db_url, docs_dir)
    assert stored_rows(db_url) == []                          # leave.pdf not ingested either


@pytest.mark.parametrize("mapping, message", [
    ({"leave.pdf": ["all"], "ghost.pdf": ["all"]}, "ghost.pdf"),
    ({"leave.pdf": []}, "non-empty list"),
    ({"leave.pdf": "all"}, "non-empty list"),
])
def test_invalid_manifest_fails_loudly(docs_dir, mapping, message):
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")
    write_manifest(docs_dir, mapping)
    with pytest.raises(ingest.ManifestError, match=message):
        ingest.load_manifest(docs_dir)


def test_cli_reports_manifest_error_without_touching_the_database(docs_dir, capsys):
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")              # no manifest.json at all
    assert ingest.main([str(docs_dir)]) == 1
    assert "manifest.json not found" in capsys.readouterr().err


def test_no_pii_reaches_the_logs(db_url, docs_dir, caplog):
    shutil.copy(SAMPLE_DOCS / ONBOARDING, docs_dir / ONBOARDING)
    write_manifest(docs_dir, {ONBOARDING: ["hr"]})
    with caplog.at_level(logging.DEBUG):                      # everything, every logger
        run_ingest(db_url, docs_dir)

    logged = no_spaces("\n".join(r.getMessage() for r in caplog.records))
    assert "redactions" in logged                             # the summary line was logged
    for value in ONBOARDING_SECRETS + ONBOARDING_PERSONAL:
        assert no_spaces(value) not in logged


# ---------------------------------------------------------------- CLI stored-count check
@pytest.fixture
def cli_env(db_url, docs_dir, monkeypatch):
    """Run ingest.main() against the test DB with the fake embedder."""
    import app.main as rag
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(rag, "embed", fake_embed)
    shutil.copy(LEAVE_PDF, docs_dir / "leave.pdf")
    write_manifest(docs_dir, {"leave.pdf": ["all"]})
    return docs_dir


def test_cli_prints_reported_and_stored_counts(cli_env, capsys):
    assert ingest.main([str(cli_env)]) == 0
    header, _, row = capsys.readouterr().out.strip().splitlines()[-3:]
    assert header.split()[3:5] == ["chunks", "stored"]
    assert row.split()[3] == row.split()[4] != "0"           # produced == stored


def test_cli_fails_loudly_when_stored_count_differs(cli_env, capsys, monkeypatch):
    async def one_short(session, filenames):
        return {name: 1 for name in filenames}                # pretend chunks went missing
    monkeypatch.setattr(db, "count_chunks_by_filename", one_short)

    assert ingest.main([str(cli_env)]) == 1
    err = capsys.readouterr().err
    assert "leave.pdf: produced" in err and "but 1 are stored" in err
