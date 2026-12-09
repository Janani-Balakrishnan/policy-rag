# policy-rag: cited answers from policy documents, with a real "not found"

A retrieval-augmented question-answering service over company policy PDFs (FastAPI,
PostgreSQL + pgvector, Gemini). Personal data is redacted before anything is embedded or
stored. Documents are filtered by the caller's role inside the SQL query. Every claim in an
answer must cite a source, and when retrieval finds nothing relevant, a gate returns a fixed
"not found" reply **without calling the LLM**. It is evaluated on a 32-question golden set,
with an LLM judge checked against human labels, traced in LangSmith, comes with a small
React web app, and runs on Docker Compose or a local Kubernetes cluster. All documents are
fictional.

## Architecture

```mermaid
flowchart LR
  subgraph ING["Ingestion: CLI or Kubernetes Job"]
    A["PDFs + manifest.json<br/>(roles per file)"] --> B["pypdf: text per page"]
    B --> C["Presidio + spaCy:<br/>redact PII"]
    C --> D["chunk per page"]
    D --> E["gemini-embedding-2"]
    E --> F[("PostgreSQL + pgvector<br/>chunks, roles, tsvector")]
  end
  subgraph QRY["Query: POST /ask or /ask/stream"]
    Q["question + role"] --> R["embed question"]
    Q --> K["keyword search<br/>(role filter in SQL)"]
    R --> V["vector search, HNSW<br/>(role filter in SQL)"]
    V --> M["rank fusion"]
    K --> M
    M --> X["cross-encoder rerank<br/>(15 candidates)"]
    X --> G{"not-found gate<br/>rerank ≥ 0.0 or vector ≥ 0.674"}
    G -- fails --> N["fixed not-found reply<br/>(no LLM call)"]
    G -- passes --> L["Gemini 3.5 Flash-Lite<br/>retry, then 3.1 Flash-Lite fallback"]
    L --> S["streamed answer<br/>with checked [S1] citations"]
  end
  F -.-> V
  F -.-> K
```

## Results

From the Step 5 evaluation ([eval/report.md](eval/report.md)), shipped configuration:
hybrid retrieval with rerank of 15 candidates, gate (rerank OR vector), `gemini-3.5-flash-lite`
with thinking `low`.

| What | Result | Caveat |
|---|---|---|
| Retrieval, 23 answerable questions | hit@5 **0.96**, MRR **0.94** | Vector search alone scored higher (hit@5 1.00, MRR 0.97) on this 37-chunk corpus. The reranker is kept because its score feeds the gate. |
| Gate: answerable questions wrongly stopped | **2/23 = 9%** (95% CI 2–27%) | Thresholds were calibrated and evaluated on the same 32 questions, so these rates are optimistic. The vector threshold sits in a 0.006 gap. |
| Gate: unanswerable questions let through | **3/9 = 33%** (95% CI 12–65%) | The LLM is the second line of defence: it replied NOT_FOUND to 2 of the 3, and the third (a redacted PAN number) now gets "not available" after a prompt fix. |
| Faithfulness (LLM judge, gemma-4-31b) | **1.00** on all 20 answers with claims; citation hit 20/20, 0 invalid citations | The judge caught 2 of 2 planted errors. It is a Google model judging Google models. |
| Judge vs human labels (10 answers) | faithfulness **9/9** agree; relevancy exact match **9/10** | One labeller, who built the system; 9 of the 10 were answers the judge found no fault with. |
| Role leakage | **0** of 3,218 retrieved chunks; 0 in every generation run | — |
| Time to first token | p50 **1.1 s**, p95 **2.0 s** | Free tier, one run of 25 questions; tail latency reflects Google's load that day. |

Tests: 389 pytest tests (the LLM and embeddings are faked; the database tests use a real
Postgres), plus 94 Vitest tests and 24 Playwright end-to-end checks for the web app.

## Traces (LangSmith)

Each sampled request is one trace, with one span per pipeline step and per model attempt
([details](#tracing-langsmith)).

![One /ask/stream request as a trace tree](docs/trace-tree.png)
*The normal path: embedding, keyword and vector search, rerank, gate, one `llm:main` call
(1.01 s) and the stream, 3.46 s in all. Tags at the bottom right: model,
prompt version, gate.*

![The retry and fallback path](docs/trace-fallback.png)
*When the main model is slow: `llm:main` and `llm:retry` each hit the 6 s first-token timeout,
then `llm:fallback` answered in 2.35 s and the answer streamed.*

![Root run metadata](docs/trace-metadata.png)
*The same run's metadata: the gate side that passed (`both`), the model that answered, prompt
version, role, thinking level, every embedding and model attempt (`embed_calls`, `llm_calls`:
here one main call, HTTP 200 in 1,014 ms) and the citation checks (3 citations, 0 invalid,
grounded). The main values are also tags (left), for filtering.*

## Run it

Needs Docker and a Gemini API key ([Google AI Studio](https://aistudio.google.com/)).

```powershell
Copy-Item .env.example .env        # then set GEMINI_API_KEY and POSTGRES_PASSWORD in .env
docker compose up -d --build       # Postgres + API on http://localhost:8000
docker compose exec api python -m app.ingest sample_docs/      # redact, embed, store the 5 PDFs
Invoke-RestMethod -Method Post http://localhost:8000/ask -ContentType "application/json" -Body '{"question":"How many days of annual leave do I get?"}'
Start-Process http://localhost:8000/   # the web app
```

To run it on Kubernetes (Docker Desktop: StatefulSet Postgres, 2 API replicas, zero-downtime
rolling updates, an ingest Job), see [Run on Kubernetes locally](#2-run-on-kubernetes-locally-docker-desktop).

## The web app

![The web app: a cited answer, its sources and how it was made](docs/ui-light.png)
*A streamed answer with a clickable citation. The cited source comes first; the other
retrieved passages sit under "Also retrieved". "How this answer was made" shows the gate,
the model call and the time per stage.*

More screenshots: [dark mode](docs/ui-dark.png), [mobile](docs/ui-mobile.png),
[not found (the LLM is not called)](docs/ui-not-found.png),
[the same question as Employee and as HR](docs/ui-employee-vs-hr.png).

How it is built (React + TypeScript, no UI kit, strict CSP, dependency age policy) and how to
run the dev server: [Frontend](#frontend).

## What I'd do next

- **Query decomposition** for questions that span documents: cross-document recall@5 is
  0.89 after reranking, against 1.00 for single-document questions.
- **A stronger reranker:** `ms-marco-MiniLM-L-6-v2` was trained on web search queries. It gave
  a casual paraphrase a score of -10.5, and it pushed one role question's page out of the top 5.
- **A held-out eval set:** the gate thresholds were calibrated and measured on the same 32
  questions. They should be re-measured on new questions, and recalibrated whenever the
  documents, embedding model or reranker change.
- **Real authentication (JWT):** the role comes from an `X-User-Role` header, a stand-in that any
  caller can set. It should come from a verified token.
- **Alembic migrations:** the schema is created with `create_all` plus hand-written
  `ALTER TABLE ... IF NOT EXISTS` steps at startup. Versioned migrations would make schema
  changes reviewable and reversible.

## Built with Claude Code

I built this project with Claude Code as a pair programmer. I set the requirements and the
rules (in [CLAUDE.md](CLAUDE.md)), reviewed every plan before code was written, and verified
the results: the tests, the evaluation numbers and the live checks.

---

## Details

The rest of this README is the detailed reference: the frontend, how a question is answered,
tracing, PII redaction, the project layout, running locally and on Kubernetes, and known
limitations.

## Frontend

- **Stack:** React 19 + TypeScript + Vite in `frontend/`. No UI kit, icon library, router or
  state library: plain CSS with light/dark variables, inline SVG icons and React state. Two
  runtime dependencies (`react`, `react-dom`); the built app is about 78 KB of gzipped JS.
- **Served by FastAPI** at `/`. A multi-stage Docker build runs `npm ci && npm run build` in a
  Node stage and copies only the built files (about 0.3 MB) into the Python image, so the final
  image has no Node.
- **Strict CSP, unchanged:** `script-src 'self'; style-src 'self'`. The build emits no inline
  script or style, there is no CDN and no web font (system fonts), and every text from the
  API is rendered as React text, never as HTML (a test fails on `innerHTML` and
  `dangerouslySetInnerHTML`). `index.html` is `no-cache`; the hashed JS/CSS files are cached
  for a year (`immutable`), since a new build gets new names.
- **Dependency age policy:** exact versions only (`save-exact`), a committed lockfile, `npm ci`
  in the image, and each version at least 14 days old when added, so a freshly published
  bad release is less likely to get in. `npm audit --omit=dev`: 0 vulnerabilities.
- **Tests:** Vitest + Testing Library for the SSE parser, citation parsing and every state
  (not found, busy with countdown, interrupted, ungrounded, empty embedding). Playwright
  runs the built app against the real API with a fake embedder, reranker and LLM
  ([tests/e2e_server.py](tests/e2e_server.py), test-only), and axe-core checks the main screens in both themes.

Dev server against the API (hot reload on :5173; `/ask`, `/documents` and `/feedback` are
proxied to the API on :8000):

```powershell
docker compose up -d --build
cd frontend; npm ci; npm run dev     # then open http://localhost:5173
```

Tests: `npm test` (Vitest), `npm run e2e` (Playwright: needs `docker compose up -d db`;
uses the test database and no API key).

## How a question is answered

1. **Role (stand-in for real auth):** the `X-User-Role` header, `all` (default) or `hr`.
   `all` sees documents tagged `all`; `hr` sees `all` + `hr`; anything else is a 400.
   > Any caller can set a header. In production the role must come from a verified identity
   > (e.g. a signed token from the company's identity provider). See `app/roles.py`.
2. **Hybrid search, role filter inside the SQL** (`allowed_roles && :tags`, never after):
   - vector: top 20 by cosine distance (HNSW index)
   - keyword: top 20 by `ts_rank_cd` on a generated `tsvector` column (GIN index). The question's
     words are joined with `or` for `websearch_to_tsquery`: as is, it would require EVERY word
     to appear, and 3 of 5 realistic questions found nothing. Codes like `LV-CL`, `CFG-ENG-01`,
     `NTPL-LT-2027-0381` are indexed whole and in parts and match exactly (`CFG-ENG-02` doesn't).
   - The query embedding (Gemini) and the keyword search run at the same time.
3. **Reciprocal rank fusion:** each chunk scores `Σ 1/(60 + rank)` over the lists it is in; the
   top 15 go on (`RERANK_CANDIDATES`: same recall as 20 in the Step 5 eval, ~25% less rerank time). Uses ranks only, so cosine and `ts_rank_cd` scales never need comparing.
4. **Rerank:** a cross-encoder (`ms-marco-MiniLM-L-6-v2` via fastembed/ONNX) reads the question
   and each chunk together and scores relevance; chunks are cut to 512 tokens. Top 5 are kept.
5. **Not-found gate (before the LLM, `app/answer.py`):** answer if the best rerank score ≥
   `RAG_MIN_RERANK_SCORE` (0.0) **or** the best vector similarity ≥ `RAG_MIN_VECTOR_SIMILARITY`
   (0.674). If both fail, the fixed not-found reply is returned and **the LLM is never called**.
   If it passes, all top-k chunks are sent, unfiltered: the scores decide *whether* to answer,
   the reranker's order decides *what* the model sees. `done` and the log line say which side
   decided: `gate` = `rerank`, `vector`, `both` or `both_failed`.
6. **Grounded prompt** (`app/prompting.py`): the top-k chunks become sources `S1..Sn` (best
   first), each wrapped as `<source id="S1" file="..." page="2">...</source>` inside one
   `<context>` block. Rules: answer only from the sources, cite every claim as `[S1]`, reply
   exactly `NOT_FOUND` if the answer isn't there, and treat source text as data, never as
   instructions. Our own tags inside a chunk or the question (`</source>`, `<context`) are
   neutralised so untrusted text can't close its block; `<PAN>`-style placeholders stay readable.
   `LLM_TEMPERATURE` (0.2), `LLM_MAX_OUTPUT_TOKENS` (1024), `LLM_THINKING_LEVEL` (low; empty = the
   model's default; minimal/low/medium/high). The fallback model has its own
   `FALLBACK_THINKING_LEVEL` (empty = its default, the way it was evaluated); each attempt uses
   the level of the model it goes to.
7. **Streaming** (`POST /ask/stream`, Server-Sent Events, `app/answer.py`):

   | event | data |
   |---|---|
   | `sources` | `[{id, filename, page, text}]` sent to the model, before any text (`[]` on not-found). `text` is the stored (redacted) chunk, for the source cards; it is in this event only, not in traces |
   | `token` | `{"text": "..."}` |
   | `done` | `answer`, `grounded`, `reason`, `gate`, `citations`, `model`, `timings_ms`, `llm_calls`, `run_id` (LangSmith, or null) |
   | `error` | `{"message", "retryable", "partial"}`: short and safe, never a stack trace |

   - **NOT_FOUND is never shown:** the start of the answer is held back while it could still be
     `NOT_FOUND` (usually one chunk). An answer that is, or starts with, `NOT_FOUND` becomes the
     fixed not-found reply in `done` (`reason: model_not_found`).
   - **Citation check:** `[Sn]` ids are parsed from the full answer. Ids that weren't sent are
     dropped from `done` and counted in a warning; no valid citation means `grounded: false`.
   - **Retrieval runs before the response starts**, so its failures are a normal 503 with
     `Retry-After`. Once streaming, failures arrive as an `error` event.
   - **Client disconnect:** Starlette cancels the generator, which closes the Gemini stream
     (the async client drops the HTTP connection) and logs `stream=client_disconnected`.
8. **`POST /ask`** runs the same pipeline and returns the finished answer as JSON, so the two
   endpoints always agree.

Every question logs one line: stage timings in ms (`embed vector keyword rerank
llm_first_token llm`), every Gemini attempt, the model, how the stream ended and how many
invalid citations were dropped. Never any text.

**Web app (`GET /`):** see [Frontend](#frontend). The page and every API response carry
`Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self';
connect-src 'self'; frame-ancestors 'none'` and `X-Content-Type-Options: nosniff`.

**`GET /documents`:** the documents the caller's role may read (`X-User-Role`), filtered in
the SQL with the same `allowed_roles && :tags` rule as search: file name, pages, chunk count
and roles, never any text. Used by the app's document library.

**`POST /search` (debug):** the same retrieval with every score per candidate (vector rank and
similarity, keyword rank, RRF score, rerank score, filename, page, text) and the timings; no
LLM call. Enabled only with `ENABLE_SEARCH_ENDPOINT=true`, otherwise 404.
> **Keep `/search` off in production.** It returns chunk text and is meant for local
> development and the Step 5 evaluation.

Other details:
- Chunks of 200 words with 30 words of overlap (~15%)
- **Embeddings: `gemini-embedding-2`, 768 dimensions** (`EMBED_MODEL`, `EMBED_DIM`). Each text
  is sent as its own `Content`: this model is multimodal and reads a plain list of strings as
  ONE input, returning ONE vector. Until that was fixed only the first chunk of every document
  was stored. Ingestion now fails if the vector count differs from the text count, and the CLI
  compares stored chunks with produced chunks.
- **Task prefixes instead of task types.** `gemini-embedding-2` ignores the `task_type` field
  (measured: identical vectors for every type; Google documents it as unsupported). The task
  goes into the text instead:
  - chunks: `title: <filename> | text: <chunk>` (the real filename gives document context)
  - questions: `task: search result | query: <question>`

  The prefix is only what the model sees; stored chunks stay unprefixed. The rules live in one
  place, `app/embedding_rules.py`, chosen by `EMBED_MODEL`: `gemini-embedding-001` gets no
  prefix and the `task_type` field instead. An unknown model stops the API and the CLI at
  startup. Changing the model or a template changes every vector: re-ingest with `--force`.
- Models (env vars): `EMBED_MODEL` (gemini-embedding-2), `CHAT_MODEL` (gemini-3.5-flash-lite with `LLM_THINKING_LEVEL=low`: as faithful as the other models in the Step 5 eval and the fastest to first token, see [eval/report.md](eval/report.md)), `CHAT_FALLBACK_MODEL` (gemini-3.1-flash-lite, used when the main model keeps failing)
- Embedding length `EMBED_DIM` (default 768) is both the pgvector column size and the
  `output_dimensionality` requested from Gemini. Shortened embeddings are normalised to length 1
  in `embed()`. Changing `EMBED_DIM` needs a new `chunks` table and a re-ingest; the app refuses
  to start (with a clear message) if the table and `EMBED_DIM` disagree.
- Search uses an HNSW index (`vector_cosine_ops`, m=16, ef_construction=64): approximate
  nearest neighbours, much faster than a full scan on large tables, with occasional misses.
  On small tables Postgres may still choose a plain scan, which is correct and fine.
- **Timeouts, retry, fallback, deadline** (`app/gemini_retry.py`):
  - embeddings: `EMBED_TIMEOUT_S` (10) per request;
  - the streamed answer: a first-token limit per attempt, then `LLM_STREAM_IDLE_TIMEOUT_S` (10)
    between chunks. The first-token limit is per model, like the thinking level:
    `LLM_FIRST_TOKEN_TIMEOUT_S` (6) for the main model and its retry,
    `FALLBACK_FIRST_TOKEN_TIMEOUT_S` (15) for the fallback. Why: in the Step 5 eval
    ([eval/report.md](eval/report.md), section 4) gemini-3.5-flash-lite at thinking low had a
    time to first token of p50 1.1 s and p95 2.0 s, so 6 s is 3x its p95, and a LangSmith trace
    showed a retry waiting the full 15 s the old shared limit allowed. A request still silent
    after 6 s is better sent again. gemini-3.1-flash-lite is slower (median 3.8 s) and is the
    last attempt, so it keeps 15 s: cutting it short could only turn a slow answer into a 503;
  - on 429, 503, 504 or a timeout BEFORE the first token: one retry on the same model after
    0.5-1 s (exponential backoff with jitter), then `CHAT_FALLBACK_MODEL` once. 400/401/403
    and other errors are never retried. Embeddings never fall back: another model's vectors
    can't be compared with the stored ones;
  - AFTER the first token: never a retry or another model (the user has seen part of the
    answer); an error or idle timeout sends an `error` event and closes the stream;
  - the whole request is capped at `ASK_DEADLINE_S` (45): each attempt gets the time left
    minus 0.5 s, no attempt starts with under 1 s left, and the deadline also covers streaming;
  - `LLM_FALLBACK_RESERVE_S` (20): the retry only runs if the fallback still keeps 20 s after it;
  - a 429 whose suggested delay (Google's `RetryInfo`, e.g. `retryDelay: "20142s"` for a used-up
    daily quota) is longer than the time left skips the retry and goes straight to the
    fallback; the log shows `retry:skipped_quota`. Without a deadline (the ingest CLI) it
    still retries;
  - when everything fails: `/ask` returns 503 `{"detail": "The model is busy, please try
    again"}` with `Retry-After: 10`; `/ask/stream` sends an `error` event.

  **Time budget** (retrieval measured at ~2.5 s, deadline 45 s):

  | Case | What happens | Time left for the fallback |
  |---|---|---|
  | Before Step 4: one 30 s limit, no reserve | main 30 s, retry gets the rest | ~1 s (measured: `main:504:28269ms,retry:504:12311ms,fallback:200:1007ms`) |
  | Main hangs to the 15 s first-token limit | retry would leave < 20 s: skipped | ~27 s |
  | Main fails fast (429/503 in < 1 s) | retry runs; if it hangs 15 s | ~25 s |
  | Same with 15 s limits but no reserve | main 15 + retry 15 | ~11 s |

  The fallback's own first-token limit is still 15 s; the rest is for streaming its answer.
  - google-genai 3.x sends requests with `httpx2`, whose timeout errors are not `httpx`
    subclasses; both are recognised.
- `/ask` always returns the top-k `scores`, the `gate` decision and a `reason` (`below_threshold`, `model_not_found`, or `null` for an answer)

> **Both gate thresholds are provisional.** They were calibrated in Step 5 (`python -m eval.run
> calibrate`, tables in `eval/results/calibration.md`) on only 32 golden questions and evaluated
> on the same ones, so the results are optimistic. Rule: the lowest false-answer rate with
> false not-found ≤ 10%. Of three gates (rerank only, vector only, either), "either" won:
> false not-found 2/23 (9%), false answer 3/9 (33%, Wilson 95% 12–65%). The rerank-only gate
> at 0.0 wrongly said "not found" for 9/23 (every casual paraphrase). The vector value is
> **fragile**: it sits in a 0.006 gap (answerable 0.671, unanswerable 0.677); any rerank value
> from -1.46 to 2.50 gave the same result. Re-calibrate after changing the embedding model,
> the reranker or the documents.

**Re-calibrating:** run `python -m eval.run retrieval` then `python -m eval.run calibrate`
(no LLM calls; one embedding request for uncached questions). With `/search` enabled you can
also see `rerank_score`, `top_vector_similarity` and `gate` for any single question.

**Reranker model, pinned:** fastembed always downloads the latest commit of a model repo, so
`app/reranker_model.py` downloads the files at a fixed commit and checks the weights' sha256;
the Docker build does this, and the container runs with `HF_HUB_OFFLINE=1`. Locally the model
is fetched once into `models/` (gitignored).

## Tracing (LangSmith)

Optional. With `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` set, each sampled `/ask` or
`/ask/stream` request becomes one trace: a root run with child spans `embed_question`,
`keyword_search`, `vector_search`, `rerank`, `gate`, one `llm:main` / `llm:retry` /
`llm:fallback` span per Gemini attempt (model and status), and `stream`. Each ingestion CLI
run sends one trace per document. Code: `app/tracing.py`.

| Setting | Local (`.env.example`) | Kubernetes |
|---|---|---|
| `LANGSMITH_PROJECT` | `policy-rag-local` | `policy-rag-prod` |
| `LANGSMITH_SAMPLE_RATE` (share of requests traced) | 1.0 | 0.1 |
| `TRACE_CONTENT` | true | false |

**What is sent:**
- **Always:** role, model, gate decision, not-found reason, grounded, citation counts, scores,
  stage timings, the attempt log (e.g. `main:503:1204ms,fallback:200:850ms`), prompt version,
  source filenames and pages, ingestion counts.
- **Root run tags,** for filtering in the UI: `model:…`, `prompt:…` and `gate:…`.
- **Only with `TRACE_CONTENT=true`:**
  - the question and the answer, both after the same Presidio redaction as the documents
  - the chunk text, which was already redacted at ingestion
  - With `TRACE_CONTENT=false` a trace carries metadata and timings only.

**What is never sent:** API keys, request headers and the database URL. Span inputs are
built explicitly, never captured from function arguments. The SDK itself adds runtime info
and `LANGSMITH_*` environment variables whose names don't contain key, secret, token or
password; a test checks that filter. Errors are recorded as the exception type only, because
a database error's message carries the query.

**Never in the way of a request:**
- Every LangSmith call, and the redaction, runs on one background thread behind a bounded
  queue. A slow or failing LangSmith can't delay or break an answer; its errors are logged
  once per kind.
- A request that ends in a 503, a timeout or an error event still closes its trace, with
  error status and the reason.
- On shutdown, pending traces are flushed for at most 5 s.

**Feedback:** when a request is traced, its `done` event and the `/ask` JSON carry a
`run_id`, and the web app shows 👍/👎. `POST /feedback` (`run_id`, `score` 1 or 0,
optional `comment`, redacted) sends it to LangSmith. When tracing is off, `/feedback`
returns 404.

**So far only the fictional sample documents and test questions have been traced.** Before
tracing real users: keep `TRACE_CONTENT=false` unless people have been told, and check
LangSmith's data region and retention.

## PDF ingestion and PII redaction

```powershell
docker compose exec api python -m app.ingest sample_docs/            # skips unchanged files
docker compose exec api python -m app.ingest sample_docs/ --force    # after changing redaction rules
```

Per PDF: read page by page (pypdf) → drop page footers → **redact PII** → chunk each page
(chunks never cross pages) → embed in batches of up to 100 → replace any older version of the
file in one transaction. Raw text exists only in memory; it is never stored, sent to Gemini or
logged. The CLI ends with a table of redaction **counts** per type (never the values).
`POST /ingest` (plain text, one "page") runs through the same pipeline.

- **Roles:** `sample_docs/manifest.json` maps each filename to `allowed_roles`. A PDF missing from
  the manifest (or an entry with no file) stops the run before anything is written.
  `/ask` searches the documents the caller's `X-User-Role` may read (a stand-in for real auth).
- **Re-ingest:** a file whose SHA-256 is already stored is skipped. A changed file with the same
  name replaces the old version. `--force` re-ingests unchanged files.
- **Redacted types → placeholders:** `PERSON`, `PHONE_NUMBER`, `EMAIL_ADDRESS`, `PAN`, `AADHAAR`,
  `PASSPORT`, `BANK_ACCOUNT`, `ADDRESS`, `DATE_OF_BIRTH`, e.g. `<PAN>`. Names come from spaCy
  `en_core_web_lg` plus a "labelled form field" recognizer (spaCy misses names in table rows);
  the Indian IDs, addresses and dates of birth use custom recognizers in `app/pii.py`.
- **Allow-list:** `app/pii_allowlist.json` lists role mailboxes, business addresses and the
  escalation-matrix contacts that must survive. It is matched exactly, not by domain, because
  personal work addresses (firstname.lastname@company) must still be redacted.
  > **The name allow-list is specific to the fictional sample data.** For real documents,
  > replace it with your own escalation contacts, or empty it and keep only role mailboxes.
- **Reranker speed:** `RERANK_THREADS` (default 1) should equal the CPUs the container may
  use: docker-compose sets 2 (Docker Desktop's VM has 2), k8s sets 1 (its CPU limit).
  Measured for 20 pairs on 2 CPUs: unset 2,105 ms, 1 thread 2,367, **2 threads 1,648**,
  4 threads 1,996. Pairs go through in batches of `RERANK_BATCH_SIZE` (8): ~1,507 ms with
  2 threads, because each batch is padded only to its own longest pair.
- **Memory:** the spaCy model needs ~1 GB RAM, the reranker ~150 MB more; each loads in a few
  seconds, once per process. `/healthz` answers immediately; `/readyz` returns 503
  ("PII model loading" / "reranker model loading") until both are ready.
  Measured: ~950 MB resident after both models load; in the cluster ~1.0 GiB of
  non-file memory after real requests. The k8s pods request 1Gi and are limited to 1536Mi.

## Project layout

```
app/main.py           FastAPI app: /ingest, /ask, /ask/stream, /documents, /, /healthz, /readyz
app/answer.py         the answer pipeline shared by /ask and /ask/stream (events, timeouts)
app/prompting.py      grounded prompt, source delimiters, citation check, NOT_FOUND gate
app/db.py             `documents` + `chunks` tables, replace_document() / search() with pgvector
app/ingest.py         PDF pipeline + CLI: extract, redact, chunk per page, embed in batches
app/pii.py            Presidio setup, custom recognizers, redact()
app/embedding_rules.py  per-model text prefixes / task_type for embeddings
app/retrieval.py      hybrid search: keyword query, RRF, retrieve() with stage timings
app/rerank.py         cross-encoder reranker (fastembed), loaded once
app/reranker_model.py pinned reranker files: commit + sha256, fetched at build time
app/roles.py          role -> visible document tags (X-User-Role stand-in for auth)
app/gemini_retry.py   Gemini timeouts, one retry, fallback model, deadline, stream opening
app/tracing.py        LangSmith tracing: sampled, redacted, queued off the request path
app/pii_allowlist.json  text that must survive redaction (config, not code)
sample_docs/          fictional policy PDFs + manifest.json (filename -> allowed_roles)
tests/conftest.py     test database setup (real Postgres, database `policy_rag_test`)
tests/e2e_server.py   TEST-ONLY server for Playwright: the real app, fakes, seeded test DB
tests/fixtures/       a tiny fake frontend build, so the page tests need no Node
tests/fakes.py        fake embeddings, reranker and streaming LLM used by the API tests
tests/test_main.py    API tests, run without an API key (embeddings and LLM are faked)
tests/test_stream.py  SSE events, NOT_FOUND, citations, timeouts, disconnect, web app headers
tests/test_prompting.py  prompt delimiters, injection, citation parsing, NOT_FOUND gate
tests/test_db.py      vector-store tests against pgvector
tests/test_pii.py     redaction tests (real Presidio + spaCy)
tests/test_embedding_rules.py  prefix rules per model
tests/test_retrieval.py  keyword query, RRF, role filtering in both searches, concurrency
tests/test_rerank.py     pinned-model checks + a smoke test with the real model
tests/test_gemini_retry.py  retry policy with fakes + the real SDK against a server that hangs
tests/test_ingest.py  extraction, chunking, manifest and full-pipeline tests on the sample PDFs
tests/test_tracing.py LangSmith traces with a fake client: tree, redaction, failures, shutdown
frontend/src/         React app: api/ (SSE parser, client), lib/ (citations, attempts),
                      components/, styles/, test/ (Vitest)
frontend/e2e/         Playwright: smoke, axe accessibility, README screenshots
docs/                 README screenshots
docker-compose.yml    PostgreSQL 16 + pgvector, and the API
db/init/              SQL run once when the database volume is created
.env.example          every setting, no real values
Dockerfile            two stages: Node builds the web app, Python runs the API
k8s/kustomization.yaml  kubectl apply -k k8s/: namespace, image tag, settings ConfigMap
k8s/config.env        non-secret settings (become the ConfigMap rag-config-<hash>)
k8s/postgres.yaml     Postgres StatefulSet + PVC, headless Service, init SQL ConfigMap
k8s/deployment.yaml   API: 2 replicas, rolling update, probes, limits, non-root, read-only root
k8s/service.yaml      ClusterIP: stable internal address + load balancing
k8s/pdb.yaml          PodDisruptionBudget: keep at least 1 API pod during voluntary evictions
k8s/networkpolicy.yaml  only API + ingest pods may reach Postgres (NOT enforced on Docker Desktop)
k8s/hpa.yaml          autoscale 2-10 pods at 70% CPU (INACTIVE: needs metrics-server)
k8s/ingest/           the ingest Job (applied on its own; see below)
scripts/k8s-secrets.ps1  Secrets from .env, never printing a value
scripts/k8s-up.ps1 / k8s-down.ps1  build + deploy + ingest / stop (keeps data unless -Purge)
```

## 1. Run locally

Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY` and `POSTGRES_PASSWORD`. Then the
easiest way is the whole stack in Docker:

```powershell
docker compose up -d --build                           # Postgres + API on localhost:8000
docker compose ps                                      # db should show (healthy)
```

Tests need only the database container (they use a separate database, `policy_rag_test`):

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
docker compose up -d db
python -m pytest -q                                    # 389 passed (DB tests skip if Postgres is down)
```

To run the API outside Docker (e.g. with `--reload`), set the variables in your shell and use
`127.0.0.1` as the database host:

```powershell
$env:GEMINI_API_KEY = "your_key"
$env:DATABASE_URL = "postgresql+asyncpg://policy_rag:<password>@127.0.0.1:5432/policy_rag"
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs (Swagger UI, generated from the code as OpenAPI). Try:

```bash
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" \
  -d '{"source":"leave-policy.pdf","text":"Employees get 24 days of annual leave per year. Unused leave up to 10 days can be carried forward."}'

curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do I get?"}'      # answer + source + scores

curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"What is the laptop refresh policy?"}'           # fixed not-found reply

curl -N -X POST localhost:8000/ask/stream -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do I get?"}'      # Server-Sent Events
```

Or open http://localhost:8000/ for the web app.

## 2. Run on Kubernetes locally (Docker Desktop)

Uses Docker Desktop's built-in Kubernetes (Settings > Kubernetes > Enable, kubeadm), context
`docker-desktop`. Its node uses Docker's own image store, so a locally built image needs no
registry. Stop Docker Compose first if it runs (both would use memory in the same VM).

```powershell
.\scripts\k8s-up.ps1                          # build, Secrets, apply, wait, ingest (~2 min)
kubectl port-forward -n policy-rag svc/rag-api 8001:80   # keep open; API on localhost:8001
.\scripts\k8s-down.ps1                        # stop; keeps the namespace, Secrets and data
.\scripts\k8s-down.ps1 -Purge                 # also deletes the database volume
```

**What runs** (namespace `policy-rag`, `kubectl apply -k k8s/`):

| Object | Details |
|---|---|
| `postgres` StatefulSet | `pgvector/pgvector:pg16`, 1Gi PVC `data-postgres-0`, headless Service, `pg_isready` probes, runs as uid 999 with a read-only root |
| `rag-api` Deployment | 2 replicas, image `policy-rag-api:<tag>` (never `latest`), `IfNotPresent`, RollingUpdate `maxUnavailable: 0` / `maxSurge: 1` |
| `rag-api` Service | ClusterIP port 80 -> 8000; reached with `kubectl port-forward` (no Ingress controller) |
| `ingest` Job | `python -m app.ingest sample_docs/`, `backoffLimit: 1` |
| PodDisruptionBudget | `minAvailable: 1` for the API |
| NetworkPolicy | Postgres only from `app=rag-api` and `app=rag-ingest` pods |
| HPA | `k8s/hpa.yaml` is kept but **not applied** (see below) |

**Secrets** never go in git or on a command line. `scripts/k8s-secrets.ps1` reads only
`GEMINI_API_KEY`, `LANGSMITH_API_KEY` (optional), `POSTGRES_USER`, `POSTGRES_PASSWORD` and
`POSTGRES_DB` from `.env`. It builds `DATABASE_URL` for the in-cluster host `postgres`, with the
password URL-encoded. Each value goes into its own file in a new folder under your temp folder,
which is deleted in `finally`. Then `kubectl create secret --from-file ... --dry-run=client -o
yaml | kubectl apply -f -` creates or updates the Secret. Before printing kubectl's output, the
script checks that no secret value, raw or base64, appears in it. Everything that isn't secret
is in `k8s/config.env`. The ConfigMap made from it carries a content hash in its name, so
changing a setting rolls the pods.

**API pod design:**
- **Probes:**
  - `startupProbe` on `/healthz`: up to 120 s; liveness starts only after it passes.
  - `livenessProbe` on `/healthz`: restart after 60 s of no answer.
  - `readinessProbe` on `/readyz`: in the Service only with the key set, both models loaded
    and the database reachable.
  - `/healthz` answers *before* the models finish loading (they load in the background). On
    a busy node, a `/healthz` reply was seen taking over 3 s while spaCy loaded, so liveness
    has 5 s timeouts and needs 4 failures in a row.
- **Waiting for Postgres:** an init container (`wait-for-postgres`, same image) waits until
  Postgres accepts TCP connections. Without it, the first deploy started the API before the
  headless Service had a DNS entry for Postgres; `init_schema` failed and every pod restarted
  once.
- **Schema setup with 2 replicas:** both pods (and the ingest Job) run `init_schema` at
  startup. It holds a Postgres advisory lock (`pg_advisory_xact_lock`), so the second waits
  instead of failing on `duplicate key ... pg_type_typname_nsp_index`. Tests reproduce that
  error without the lock.
- **Resources:**
  - Measured ~950 MB resident after spaCy (~650 MB) and the reranker load; in the cluster,
    1,029 MiB of non-file memory after real requests.
  - Request 1Gi / limit 1536Mi; CPU request 250m / limit 1, `RERANK_THREADS=1`.
  - With one CPU, reranking 15 candidates takes ~1.5 s (vs ~1.1 s p50 with 2 threads in
    Compose).
  - The node has 2 CPUs; system pods reserve 850m, so the API's CPU request is kept low
    enough for 3 API pods during a rolling update, plus Postgres and the Job.
- **Security context:**
  - `runAsNonRoot` with numeric uid 10001 (Kubernetes can only verify a number);
    `allowPrivilegeEscalation: false`; all capabilities dropped; seccomp `RuntimeDefault`.
  - `readOnlyRootFilesystem: true` with an `emptyDir` on `/tmp`. `XDG_CACHE_HOME=/tmp/cache`
    gives tldextract (used by Presidio) a writable cache.
  - No service-account token is mounted, because the app never calls the Kubernetes API.
- **Graceful shutdown:**
  - `preStop: sleep 5` gives the Service time to drop the pod from its endpoints before
    uvicorn stops.
  - `terminationGracePeriodSeconds: 60` lets a streamed answer (45 s deadline) finish.
- **Tracing:** `TRACE_CONTENT=false` and `LANGSMITH_SAMPLE_RATE=0.1`, in project
  `policy-rag-prod`.

**How the PDFs reach the Job:** `sample_docs/` (5 fictional PDFs + `manifest.json`) is copied
into the image. That's fine for demo data. Real documents would come from object storage (S3,
GCS, Azure Blob), for example downloaded by an init container into an `emptyDir`, or read by
an ingestion worker; never baked into an image. **The image therefore contains
`Nexora_Onboarding_Form_PII_Test.pdf`, a fictional onboarding form with fake personal data**
(PAN, Aadhaar, passport, bank account) used to test redaction. `.dockerignore` keeps `.env`,
`eval/cache/` and `eval/results/` out of the build context. The Job is applied separately
(`k8s/ingest/`): a Job runs once and its pod template can't be changed. So `k8s-up.ps1`
deletes the old Job and creates a new one. Unchanged PDFs are skipped (same SHA-256, no
embedding calls). The image tag appears in both `k8s/kustomization.yaml` and
`k8s/ingest/kustomization.yaml`; `k8s-up.ps1` refuses to run if they differ.

**Rolling update:** build the new tag, change `newTag` in both kustomizations, then
`kubectl apply -k k8s/`. One new pod starts and becomes Ready before an old one is removed.

**Limits of this setup (say them in an interview):**
- **Postgres as a StatefulSet is for the demo.** Production would use a managed database
  (Cloud SQL, RDS, Azure Database) with automated backups, point-in-time recovery and
  failover. One Postgres pod is a single point of failure: deleting it was a ~8 s outage. The
  data survives on the PVC, but there are no backups.
- **`/readyz` depends on the database.** A Postgres outage longer than ~15 s (3 failed
  readiness checks) takes *every* API pod out of the Service, and requests get "no
  endpoints". That's acceptable here, because no request can be answered without the
  database, but it means one dependency can empty the Service.
- **The NetworkPolicy is not enforced:** Docker Desktop's Kubernetes has no network plugin
  that implements policies. Checked: a pod labelled `app=not-allowed` still connected to
  `postgres:5432`. The same file works on clusters that enforce policies (Calico, Cilium,
  GKE, EKS with a policy engine).
- **The HPA is inactive.** It needs metrics-server, which Docker Desktop doesn't include, so
  `hpa.yaml` isn't in the kustomization. Without metrics-server, `kubectl top` doesn't work
  either; pod memory was read from the cgroup:
  `kubectl exec <pod> -- cat /sys/fs/cgroup/memory.peak`.
- **`kubectl port-forward svc/...` attaches to ONE pod.** If that pod is deleted, the forward
  breaks even though the Service is fine. The resilience checks below therefore send their
  requests from a pod inside the cluster, through the Service.

**Verified on Docker Desktop (v1.32.2), Step 7:**
- **Deploy:** all pods Ready. The ingest Job stored 37 chunks (4 + 19 + 5 + 6 + 3).
- **Answers:** `/ask` returned an answer with citations, and a not-found question was stopped
  by the gate.
- **Pod deletion:** one API pod was deleted under a loop of 1 request/s from inside the
  cluster; 31/31 returned 200, and the new pod was Ready in ~22 s.
- **Rolling update:**
  - With only gate-stopped questions: 50/50 returned 200.
  - With 1 in 10 questions going to the LLM: 29/31 returned 200. The 2 failures were the
    app's own 503 after main, retry and fallback all timed out or failed on Google's side;
    none was dropped by the rollout.
- **Postgres pod deletion:** a new pod on the same PVC still had 37 chunks.
- **Cold restart:** `k8s-down` then `k8s-up` gave 0 restarts, and the Job skipped all 5
  unchanged PDFs.

## kubectl cheat sheet

All commands take `-n policy-rag` (or set it once: `kubectl config set-context --current --namespace=policy-rag`).

| Command | What it does |
|---|---|
| `kubectl apply -k k8s/` | Create or update everything in the kustomization |
| `kubectl diff -k k8s/` | Show what an apply would change, without changing anything |
| `kubectl kustomize k8s/` | Print the final YAML kustomize produces |
| `kubectl get pods,svc,pvc,jobs` | List the main resources |
| `kubectl get pods -w` | Watch pods change state live |
| `kubectl describe pod <name>` | Details + events (probe failures, OOMKilled, image errors) |
| `kubectl get events --sort-by=.lastTimestamp` | Recent events in the namespace |
| `kubectl logs <pod> -c rag-api` / `-f` / `--previous` | Logs / follow / the crashed container's logs |
| `kubectl logs job/ingest` | The ingest report |
| `kubectl exec -it <pod> -c rag-api -- sh` | Shell inside a container |
| `kubectl exec postgres-0 -- sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'` | SQL shell in the cluster database |
| `kubectl port-forward svc/rag-api 8001:80` | Reach the API on localhost:8001 |
| `kubectl rollout status deploy/rag-api` | Watch an update finish |
| `kubectl rollout history deploy/rag-api` / `rollout undo deploy/rag-api` | Versions / roll back to the previous one |
| `kubectl rollout restart deploy/rag-api` | Replace all pods (same spec), one by one |
| `kubectl delete pod <name>` | Kill a pod; its controller makes a new one |
| `kubectl exec <pod> -- cat /sys/fs/cgroup/memory.peak` | Peak memory (bytes) without metrics-server |
| `.\scripts\k8s-down.ps1` / `-Purge` | Stop, keeping data / delete everything including data |

## Core concepts in one line each

- **Pod:** smallest unit; one or more containers sharing a network address.
- **Deployment:** keeps N identical pods running; does rolling updates and rollbacks.
- **Service:** stable name/IP that load-balances to ready pods (selected by label).
- **Ingress:** routes outside HTTP(S) traffic to Services by host/path, with TLS.
- **HPA:** changes the replica count based on CPU, memory or custom metrics.
- **Liveness probe:** fails → container restarted. **Readiness probe:** fails → no traffic sent to that pod.
- **Requests / limits:** reserved resources / hard ceiling (memory over limit → container killed).
- **ConfigMap / Secret:** non-sensitive config / credentials, injected as env vars or files.
- **StatefulSet + PVC:** pods with stable names (postgres-0) and their own volume, which outlives the pod.
- **Headless Service:** DNS name that resolves straight to the pod IPs (no load balancing); lists only Ready pods.
- **Job:** runs a pod to completion (retries up to `backoffLimit`); its pod template can't be changed afterwards.
- **Init container:** runs to completion before the app container starts (here: wait for Postgres).
- **Startup probe:** holds off liveness until the app has started once.
- **PodDisruptionBudget:** limits how many pods voluntary evictions (drain, upgrades) may take down at once.
- **NetworkPolicy:** pod-level firewall rules; only work if the network plugin enforces them.
- **Kustomize:** builds the final YAML from a folder (namespace, image tags, generated ConfigMaps) without templates.

## Known limitations (good interview points)

Reranking costs about 2 s per question for 15 candidates on Docker Desktop with 2 CPUs
(time grows with candidates x chunk length; see `RERANK_CANDIDATES`). Ingestion also runs
**inside the API process**: a large PDF ties up a worker (spaCy + Gemini calls)
while it is processed, and every API pod carries the ~1 GB spaCy model. In production, ingestion
would move to a separate worker fed by a queue, so API pods stay small and the HPA can scale them
on query load alone. The schema is also created with `create_all` (no migrations yet); Alembic
would be the next step before the tables change again.

**Retrieval quality on this corpus** (Step 5 eval, 23 answerable golden questions; `eval/`):

- **Vector-only retrieval scored best** here (hit@5 1.00, MRR 0.97) ahead of hybrid + rerank
  (0.96, 0.94). The corpus is tiny (37 chunks; an `all` user sees 33), so 15 candidates are
  almost half of it and a plain nearest-neighbour search is hard to beat. This says nothing
  about a large corpus, where keyword search (exact codes) and the reranker earn their cost.
- **The reranker demotes g22** ("within how many days must the full and final settlement be
  completed?"): vector search ranks the right chunk (Compensation p.3) 3rd, but the
  cross-encoder prefers the IT and Leave "separation" chunks and pushes it out of the top 5.
- **Long multi-part questions get low rerank scores.** "I'm resigning: what happens to my
  laptop, my leave and my insurance?" (g19) retrieves the right pages, yet every candidate
  scores below 0, because each chunk answers only one part. A score threshold then reads
  it as "not found".
- **The reranker was trained on web search queries** (MS MARCO) and scores casual
  paraphrases very low: "I already have diabetes, will the plan pay straight away?" (g18)
  gets -10.5 for the right chunk, the same as unrelated text. This is why the not-found gate
  also accepts a high vector similarity.
- **Future improvement: a stronger reranker.** Evaluate a larger or multilingual cross-encoder
  (or an LLM-based reranker) on the golden set; the eval scripts make the comparison cheap.
- **Future improvement: query decomposition.** Split a multi-part question into sub-questions,
  retrieve and rerank each, and merge the results before answering. Not built yet.
