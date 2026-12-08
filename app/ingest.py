"""
Document ingestion: PDF pages -> clean -> redact PII -> chunk per page -> embed in batches.

Order matters: PII is removed from each page BEFORE chunking and embedding, so raw text
only ever exists in memory here. It is never stored, sent to Gemini, or logged.

CLI:  python -m app.ingest sample_docs/ [--force]
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pypdf import PdfReader
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app import db, embedding_rules, pii, tracing

log = logging.getLogger(__name__)

CHUNK_WORDS = int(os.getenv("RAG_CHUNK_WORDS", "200"))
OVERLAP_WORDS = int(os.getenv("RAG_OVERLAP_WORDS", "30"))       # ~15% overlap
EMBED_BATCH_SIZE = 100          # Gemini accepts at most 100 texts per embedding request

EmbedFn = Callable[[List[str], str], np.ndarray]

# A line that is only a page footer ("... · Page 3 of 16") or an orphaned list marker
# ("•", "1.") left behind when pypdf extracts bullets separately from their text.
_FOOTER_LINE = re.compile(r"^.*\bPage\s+\d+\s+of\s+\d+\s*$")
_ORPHAN_MARKER_LINE = re.compile(r"^\s*(?:•|\d+\.)\s*$")


# ---------------------------------------------------------------- extraction
def clean_page(text: str) -> str:
    lines = [line for line in text.splitlines()
             if not _FOOTER_LINE.match(line) and not _ORPHAN_MARKER_LINE.match(line)]
    return "\n".join(lines)


def extract_pages(path: Path) -> List[str]:
    """One cleaned string per page, in order. pages[0] is page 1."""
    reader = PdfReader(path)
    return [clean_page(page.extract_text() or "") for page in reader.pages]


# ---------------------------------------------------------------- chunking
def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> List[str]:
    """Split into word chunks of `size` with `overlap` words shared between neighbours."""
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_pages(pages: List[str], size: int = CHUNK_WORDS,
                overlap: int = OVERLAP_WORDS) -> List[Tuple[int, str]]:
    """[(page_number, chunk)] with page numbers from 1. Chunks never cross a page boundary."""
    return [(page_no, chunk)
            for page_no, text in enumerate(pages, start=1)
            for chunk in chunk_text(text, size, overlap)]


# ---------------------------------------------------------------- embedding
def embed_in_batches(texts: List[str], embed_fn: EmbedFn,
                     batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    """Embed many texts with as few requests as possible, keeping the input order.

    Every batch must return exactly one vector per text. A model that silently merges
    inputs (as gemini-embedding-2 does with a plain list of strings) fails here, loudly,
    before anything is written.
    """
    batches = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vectors = embed_fn(batch, "RETRIEVAL_DOCUMENT")
        if len(vectors) != len(batch):
            raise ValueError(f"embedding returned {len(vectors)} vectors for {len(batch)} texts")
        batches.append(vectors)
    return np.vstack(batches)


# ---------------------------------------------------------------- pipeline
@dataclass
class IngestReport:
    """What happened to one document. Counts only: never the redacted values."""
    filename: str
    status: str                                   # "ingested" | "replaced" | "skipped"
    pages: int = 0
    chunks: int = 0                               # chunks this run produced
    redactions: Counter = field(default_factory=Counter)   # entity type -> count
    stored: Optional[int] = None                  # chunks in the database afterwards


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _redact_pages(pages: List[str]) -> Tuple[List[str], Counter]:
    total = Counter()
    clean = []
    for page in pages:
        result = pii.redact(page)
        clean.append(result.text)
        total.update(result.counts)
    return clean, total


async def ingest_document(session: AsyncSession, *, filename: str, pages: List[str],
                          content_hash: str, allowed_roles: Sequence[str],
                          embed_fn: EmbedFn, force: bool = False) -> IngestReport:
    """The one ingestion path, used by the CLI (PDF pages) and POST /ingest (one text page).

    Same content_hash already stored -> skipped (unless force). Otherwise:
    redact each page -> chunk per page -> embed in batches -> replace the stored version.
    """
    existing = await db.find_document_by_hash(session, content_hash)
    if existing is not None:
        if not force:
            return IngestReport(filename, "skipped", pages=existing.page_count)
        if existing.filename != filename:
            raise ValueError(f"{filename}: same content is already stored as "
                             f"{existing.filename}; --force can't re-ingest it under a new name")

    # spaCy and Gemini calls are blocking: run them in worker threads (see main.py).
    redacted_pages, counts = await asyncio.to_thread(_redact_pages, pages)
    # Whitespace-only chunks are never embedded. chunk_text splits on whitespace, so it can't
    # make one today; this keeps the guarantee if redaction or the chunker changes.
    chunks = [(page, text) for page, text in chunk_pages(redacted_pages) if text.strip()]
    if not chunks:
        raise ValueError(f"{filename}: no text found")
    # Embed BEFORE touching the database: if Gemini fails, the stored version stays as it was.
    # The model sees "title: <filename> | text: <chunk>" (for gemini-embedding-2); the database
    # stores the chunk alone.
    rules = embedding_rules.current()
    texts = [rules.document(filename, chunk) for _, chunk in chunks]
    vectors = await asyncio.to_thread(embed_in_batches, texts, embed_fn)
    empty = db.zero_rows(vectors)                 # see db.MIN_EMBEDDING_NORM
    if empty:
        where = ", ".join(f"chunk {i + 1} (page {chunks[i][0]})" for i in empty)
        raise db.ZeroEmbeddingError(f"{filename}: the embedding model returned an empty vector "
                                    f"for {where}; nothing was written")

    replaced = await db.replace_document(
        session, filename=filename, content_hash=content_hash, allowed_roles=allowed_roles,
        page_count=len(pages), chunks=chunks, vectors=vectors)
    report = IngestReport(filename, "replaced" if replaced else "ingested",
                          pages=len(pages), chunks=len(chunks), redactions=counts)
    log.info("%s %s: %d pages, %d chunks, redactions %s",
             report.status, filename, report.pages, report.chunks, dict(counts))
    return report


# ---------------------------------------------------------------- manifest
class ManifestError(ValueError):
    pass


def load_manifest(directory: Path) -> Dict[str, List[str]]:
    """filename -> allowed_roles. Every PDF must be listed and every entry must exist,
    so a forgotten file fails loudly BEFORE anything is written."""
    path = directory / "manifest.json"
    if not path.exists():
        raise ManifestError(f"{path} not found")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ManifestError("manifest.json must map filename -> list of roles")

    for name, roles in manifest.items():
        if (not isinstance(roles, list) or not roles
                or not all(isinstance(r, str) and r.strip() for r in roles)):
            raise ManifestError(f"{name}: allowed_roles must be a non-empty list of role names")

    pdfs = {p.name for p in directory.glob("*.pdf")}
    unlisted = sorted(pdfs - manifest.keys())
    missing = sorted(manifest.keys() - pdfs)
    if unlisted:
        raise ManifestError(f"PDFs not in manifest.json (no roles, refusing to guess): {unlisted}")
    if missing:
        raise ManifestError(f"manifest.json lists files that don't exist: {missing}")
    return manifest


# ---------------------------------------------------------------- directory + CLI
async def ingest_directory(sessionmaker: async_sessionmaker, directory: Path,
                           embed_fn: EmbedFn, force: bool = False) -> List[IngestReport]:
    manifest = load_manifest(directory)                 # validate everything first
    reports = []
    for name in sorted(manifest):
        path = directory / name
        data = path.read_bytes()
        started = datetime.now(timezone.utc)
        try:
            async with sessionmaker() as session:
                report = await ingest_document(
                    session, filename=name, pages=extract_pages(path),
                    content_hash=sha256_hex(data), allowed_roles=manifest[name],
                    embed_fn=embed_fn, force=force)
        except Exception as e:
            tracing.record_ingest(name, started, status="failed", pages=0, chunks=0,
                                  redactions={}, error=type(e).__name__)
            raise
        tracing.record_ingest(name, started, status=report.status, pages=report.pages,
                              chunks=report.chunks, redactions=dict(report.redactions),
                              error=None)
        reports.append(report)
    # Read back what is actually stored, in a fresh session, so the check sees committed rows.
    async with sessionmaker() as session:
        stored = await db.count_chunks_by_filename(session, [r.filename for r in reports])
    for report in reports:
        report.stored = stored[report.filename]
    return reports


def count_mismatches(reports: List[IngestReport]) -> List[str]:
    """Documents whose stored chunk count differs from what this run produced.
    Skipped files produced nothing this run, so only ingested/replaced ones are checked."""
    return [f"{r.filename}: produced {r.chunks} chunks but {r.stored} are stored"
            for r in reports if r.status != "skipped" and r.stored != r.chunks]


def format_report(reports: List[IngestReport]) -> str:
    """A fixed-width summary table: one row per file, one column per PII type."""
    headers = ["filename", "status", "pages", "chunks", "stored", *pii.ENTITIES]
    rows = [[r.filename, r.status, str(r.pages),
             str(r.chunks) if r.status != "skipped" else "-",
             "?" if r.stored is None else str(r.stored),
             *(str(r.redactions.get(e, 0)) if r.status != "skipped" else "-"
               for e in pii.ENTITIES)]
            for r in reports]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]

    def line(cells):
        return "  ".join(c.ljust(w) if i < 2 else c.rjust(w)
                         for i, (c, w) in enumerate(zip(cells, widths)))
    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


async def _main_async(directory: Path, force: bool) -> List[IngestReport]:
    from app.main import embed                          # the real Gemini embedder
    engine = db.make_engine(os.environ["DATABASE_URL"])
    try:
        await db.init_schema(engine)
        return await ingest_directory(db.make_sessionmaker(engine), directory, embed, force)
    finally:
        await engine.dispose()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ingest",
                                     description="Redact and ingest the PDFs in a directory.")
    parser.add_argument("directory", type=Path, help="folder with PDFs and manifest.json")
    parser.add_argument("--force", action="store_true",
                        help="re-ingest even if the file is unchanged (e.g. after changing "
                             "the redaction rules or allow-list)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        embedding_rules.current()                       # fail fast on an unknown EMBED_MODEL
        load_manifest(args.directory)                   # ... or manifest, before loading spaCy
    except ValueError as e:                             # ManifestError is a ValueError too
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        reports = asyncio.run(_main_async(args.directory, args.force))
    finally:
        tracing.flush()                                 # at most 5 s; no-op if tracing is off
    print()
    print(format_report(reports))
    mismatches = count_mismatches(reports)
    for problem in mismatches:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
