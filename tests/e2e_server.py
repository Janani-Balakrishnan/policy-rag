"""
TEST-ONLY server for the Playwright end-to-end tests (frontend/e2e). Never in the image:
tests/ is excluded by .dockerignore, and the Dockerfile only copies app/ and sample_docs/.

The real FastAPI app (routing, gate, SSE, role filter in SQL, CSP headers, static files)
with the same kind of fakes as pytest: no Gemini key, no network, no model downloads.

- Embedder: word counts over a small vocabulary (like tests/fakes.py, with a few more
  words). A question with none of these words gets an all-zero vector, which the app
  rejects with 502: that is how the e2e test reaches the empty-embedding state.
- Reranker: +1 per shared vocabulary word, minus 0.5.
- LLM: a scripted reply chosen by words in the question:
    "interrupt" -> a few tokens, then a 503 mid-stream (the "interrupted" state)
    "uncited"   -> an answer without citations (grounded=false badge)
    otherwise   -> a canned cited answer for the topic
- "busy" in the question: the embedder raises ModelBusy -> 503 with Retry-After (3 s here).

Database: the pytest database (policy_rag_test), emptied and seeded at startup. Refuses to
run against any database whose name doesn't end in "_test". Don't run pytest at the same
time: both empty the same tables.

Run (from the repo root, after `npm run build` in frontend/):
    .venv\\Scripts\\python.exe tests\\e2e_server.py          # http://127.0.0.1:8765
"""

import asyncio
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FRONTEND_DIR", str(ROOT / "frontend" / "dist"))
os.environ["LANGSMITH_TRACING"] = "false"          # never send e2e traces
os.environ.setdefault("LOG_LEVEL", "WARNING")

import numpy as np                                  # noqa: E402
import uvicorn                                      # noqa: E402
from sqlalchemy import text                         # noqa: E402

from app import db, gemini_retry                    # noqa: E402
from app.gemini_retry import ModelBusy              # noqa: E402
import app.main as rag                              # noqa: E402
from tests.conftest import TEST_DB_URL              # noqa: E402
from tests.fakes import VOCAB, overloaded           # noqa: E402

PORT = int(os.getenv("E2E_PORT", "8765"))
E2E_VOCAB = VOCAB + ["pan", "employee", "grade", "band", "cfg-eng-01", "configuration",
                     "maternity", "insurance", "caesarean", "baby"]

# (filename, roles, [(page, text)]). Every chunk contains at least one vocabulary word.
DOCS = [
    ("leave-policy.pdf", ["all"], [
        (1, "Annual leave policy: every employee gets 24 annual leave days per calendar "
            "year, credited monthly. Up to 8 unused annual leave days carry forward to the "
            "next year; the rest lapse on 31 December."),
        (2, "Holiday and leave planning: annual leave of more than 5 days must be requested "
            "two weeks in advance through the HR portal. Managers approve or decline within "
            "three working days. During the notice period, annual leave needs written "
            "approval from the department head. Public holiday lists are published each "
            "January. Leave taken without approval is treated as unpaid leave and may lead "
            "to disciplinary action under the code of conduct."),
    ]),
    ("sick-leave.pdf", ["all"], [
        (1, "Sick leave: 12 sick leave days a year, not carried forward. A medical "
            "certificate is needed for more than 2 consecutive sick days."),
    ]),
    ("maternity-and-insurance.pdf", ["all"], [
        (1, "Maternity leave: 26 weeks of paid maternity leave for the first two children."),
        (2, "Group health insurance pays up to INR 75,000 for a caesarean delivery and up to "
            "INR 50,000 for a normal delivery."),
    ]),
    ("laptops.pdf", ["all"], [
        (1, "Laptop configuration CFG-ENG-01 (engineering): 32 GB RAM, 1 TB SSD, 14-inch "
            "screen. Every laptop is refreshed after three years."),
    ]),
    ("salary-bands.pdf", ["hr"], [
        (1, "Salary band by grade: grade G3 salary band is INR 9,00,000 to 12,00,000 a year; "
            "grade G4 salary band is INR 12,00,000 to 16,00,000."),
    ]),
    ("employee-records.pdf", ["hr"], [
        (1, "Employee NTPL-EMP-1132, grade G3. PAN: <PAN>. Joined 2021."),
    ]),
]

REPLIES = [
    ("pan", "The PAN of employee NTPL-EMP-1132 is not available: it is redacted in the "
            "documents [S1]."),
    ("salary", "The salary band for grade G3 is INR 9,00,000 to 12,00,000 a year [S1]."),
    ("cfg-eng-01", "Laptop configuration CFG-ENG-01 has 32 GB RAM, a 1 TB SSD and a 14-inch "
                   "screen [S1]. Every laptop is refreshed after three years [S1]."),
    ("maternity", "You get 26 weeks of paid maternity leave [S1]. The health insurance pays "
                  "up to INR 75,000 for a caesarean delivery [S2]."),
    ("uncited", "You get 24 annual leave days per year."),
    ("leave", "You get 24 annual leave days per year [S1], and up to 8 unused days carry "
              "forward to the next year [S1]."),
]


def _words(t: str):
    return [w.strip(".,?:()") for w in t.lower().split()]


def e2e_embed(texts, task_type, budget=None):
    if any("busy" in _words(t) for t in texts):
        raise ModelBusy("embed failed (e2e: 'busy' in the question)", [])
    rows = np.zeros((len(texts), db.EMBED_DIM), dtype=np.float32)
    for r, t in enumerate(texts):
        words = _words(t)
        rows[r, :len(E2E_VOCAB)] = [words.count(v) for v in E2E_VOCAB]
    return rows


def e2e_rerank(question, texts):
    topic = set(_words(question)) & set(E2E_VOCAB)
    return [len(topic & set(_words(t))) - 0.5 for t in texts]


def _question(prompt: str) -> str:
    m = re.search(r"<question>\n(.*?)\n</question>", prompt, re.S)
    return (m.group(1) if m else prompt).lower()


async def e2e_llm(model, prompt, time_left_s):
    q = _question(prompt)
    if "interrupt" in q:
        chunks = ["You get 24 annual ", "leave days", overloaded()]
    else:
        reply = next((r for key, r in REPLIES if key in q), "The policy covers this [S1].")
        chunks = [reply[i:i + 6] for i in range(0, len(reply), 6)]

    async def stream():
        for c in chunks:
            if isinstance(c, BaseException):
                raise c
            await asyncio.sleep(0.03)          # slow enough to see the cursor
            yield c
    return stream()


async def seed(url: str) -> None:
    engine = db.make_engine(url)
    try:
        await db.init_schema(engine)
        async with engine.begin() as conn:
            await conn.execute(text("TRUNCATE documents, chunks RESTART IDENTITY"))
        async with db.make_sessionmaker(engine)() as session:
            for filename, roles, pages in DOCS:
                await db.replace_document(
                    session, filename=filename, content_hash=f"e2e-{filename}",
                    allowed_roles=roles, page_count=max(p for p, _ in pages), chunks=pages,
                    vectors=e2e_embed([t for _, t in pages], "RETRIEVAL_DOCUMENT"))
    finally:
        await engine.dispose()


def main() -> None:
    if TEST_DB_URL is None:
        sys.exit("No test database configured (POSTGRES_* in .env or TEST_DATABASE_URL).")
    if not TEST_DB_URL.rsplit("/", 1)[-1].split("?")[0].endswith("_test"):
        sys.exit("Refusing to run: the e2e server only seeds a database named *_test.")
    if not (Path(os.environ["FRONTEND_DIR"]) / "index.html").is_file():
        sys.exit("Frontend not built: run `npm run build` in frontend/ first.")

    asyncio.run(seed(TEST_DB_URL))
    os.environ["DATABASE_URL"] = TEST_DB_URL
    rag.embed = e2e_embed
    rag.rerank_scores = e2e_rerank
    rag.stream_llm = e2e_llm
    rag.rerank.get_reranker = lambda: None
    rag.rerank.is_loaded = lambda: True
    rag.pii.get_analyzer = lambda: None             # only ingestion redacts; not used here
    gemini_retry.RETRY_AFTER_S = 3                  # a short countdown for the test
    gemini_retry.BACKOFF_BASE_S = 0
    uvicorn.run(rag.app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
