# Tiny RAG demo with a real "not found" fallback

A small FastAPI service: ingest text, ask questions, get cited answers from Gemini.
If nothing relevant is retrieved, it returns a fixed "not found" reply **without calling the LLM**.
Chunks and embeddings are stored in PostgreSQL with pgvector, so they survive restarts.
Includes Docker Compose for local runs and Kubernetes manifests (Deployment with probes, Service, HPA).

## How the not-found fallback works

1. **Threshold check (before the LLM):** the question is embedded and pgvector returns the top-k
   chunks by cosine distance (`<=>`; similarity = 1 − distance). Only chunks with similarity
   ≥ `RAG_MIN_SIMILARITY` are kept.
   If none pass, the API returns `NOT_FOUND_MESSAGE` and the LLM is never called.
2. **Model check (after the LLM):** if chunks pass but don't contain the answer, the prompt tells
   Gemini to reply exactly `NOT_FOUND`, which the API converts into the same fixed message.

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
- Temperature 0.2; document text wrapped in delimiters and treated as data (prompt-injection defence)
- Models (env vars): `EMBED_MODEL` (gemini-embedding-2), `CHAT_MODEL` (gemini-3.8-flash), `CHAT_FALLBACK_MODEL` (gemini-3.1-flash-lite, used when the main model is overloaded)
- Embedding length `EMBED_DIM` (default 768) is both the pgvector column size and the
  `output_dimensionality` requested from Gemini. Shortened embeddings are normalised to length 1
  in `embed()`. Changing `EMBED_DIM` needs a new `chunks` table and a re-ingest; the app refuses
  to start (with a clear message) if the table and `EMBED_DIM` disagree.
- Search uses an HNSW index (`vector_cosine_ops`, m=16, ef_construction=64): approximate
  nearest neighbours, much faster than a full scan on large tables, with occasional misses.
  On small tables Postgres may still choose a plain scan, which is correct and fine.
- Gemini errors return a clean 503 with `Retry-After` instead of a 500
- `/ask` always returns the top-k `scores`, and a `reason` (`below_threshold` or `model_not_found`) when not found

> **The 0.65 threshold was measured on broken data** (and before the task prefixes): only the first chunk of each
> document was stored. It is kept on purpose for now and will be recalibrated in Step 5 with the
> real policy PDFs and the 30 evaluation questions.

**Calibrating the threshold:** ingest your documents, ask ~10 questions they answer and ~10 they don't,
and look at the `scores` returned. Pick a threshold between the two groups. Don't guess.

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
  Until callers have authenticated roles, `/ask` searches only `["all"]` documents.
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
- **Memory:** the spaCy model needs ~1 GB RAM and loads in a few seconds, once per process.
  `/healthz` answers immediately; `/readyz` returns 503 "PII model loading" until it is ready.
  The k8s memory limit (512Mi) is too small for this.

## Project layout

```
app/main.py           FastAPI app: /ingest, /ask, /healthz, /readyz
app/db.py             `documents` + `chunks` tables, replace_document() / search() with pgvector
app/ingest.py         PDF pipeline + CLI: extract, redact, chunk per page, embed in batches
app/pii.py            Presidio setup, custom recognizers, redact()
app/embedding_rules.py  per-model text prefixes / task_type for embeddings
app/pii_allowlist.json  text that must survive redaction (config, not code)
sample_docs/          fictional policy PDFs + manifest.json (filename -> allowed_roles)
tests/conftest.py     test database setup (real Postgres, database `policy_rag_test`)
tests/test_main.py    API tests, run without an API key (embeddings and LLM are faked)
tests/test_db.py      vector-store tests against pgvector
tests/test_pii.py     redaction tests (real Presidio + spaCy)
tests/test_embedding_rules.py  prefix rules per model
tests/test_ingest.py  extraction, chunking, manifest and full-pipeline tests on the sample PDFs
docker-compose.yml    PostgreSQL 16 + pgvector, and the API
db/init/              SQL run once when the database volume is created
.env.example          every setting, no real values
Dockerfile
k8s/deployment.yaml   2 replicas, rolling update, probes, resource limits, key from a Secret
k8s/service.yaml      stable internal address + load balancing
k8s/hpa.yaml          autoscale 2-10 pods at 70% CPU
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
python -m pytest -q                                    # 107 passed (DB tests skip if Postgres is down)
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
```

## 2. Run on Kubernetes locally (minikube)

> **Not updated for Postgres yet:** the Deployment has no `DATABASE_URL`, so pods won't start
> until a database is added to the cluster. Use Docker Compose (section 1) for now.

Install Docker Desktop, `kubectl` and `minikube`, then:

```bash
minikube start
minikube addons enable metrics-server            # needed for the HPA to read CPU

eval $(minikube docker-env)                      # build the image inside minikube's Docker
docker build -t rag-demo:1.0 .

kubectl create secret generic rag-secrets --from-literal=gemini-api-key=$GEMINI_API_KEY
kubectl apply -f k8s/

kubectl get pods -w                              # wait for 2/2 Running and READY 1/1
kubectl port-forward svc/rag-api 8000:80         # then use localhost:8000 as above
```

## kubectl cheat sheet

| Command | What it does |
|---|---|
| `kubectl apply -f k8s/` | Create or update everything in the folder |
| `kubectl get pods` / `deploy` / `svc` / `hpa` | List resources |
| `kubectl describe pod <name>` | Details + events (probe failures, image pull errors) |
| `kubectl logs <pod>` / `-f` | Container logs / follow live |
| `kubectl exec -it <pod> -- sh` | Shell inside a container |
| `kubectl port-forward svc/rag-api 8000:80` | Reach a Service from your laptop |
| `kubectl scale deploy rag-api --replicas=3` | Manual scaling |
| `kubectl set image deploy/rag-api rag-api=rag-demo:1.1` | Rolling update to a new image |
| `kubectl rollout status deploy/rag-api` | Watch an update finish |
| `kubectl rollout undo deploy/rag-api` | Roll back to the previous version |
| `kubectl delete -f k8s/` | Remove everything |

## Core concepts in one line each

- **Pod:** smallest unit; one or more containers sharing a network address.
- **Deployment:** keeps N identical pods running; does rolling updates and rollbacks.
- **Service:** stable name/IP that load-balances to ready pods (selected by label).
- **Ingress:** routes outside HTTP(S) traffic to Services by host/path, with TLS.
- **HPA:** changes the replica count based on CPU, memory or custom metrics.
- **Liveness probe:** fails → container restarted. **Readiness probe:** fails → no traffic sent to that pod.
- **Requests / limits:** reserved resources / hard ceiling (memory over limit → container killed).
- **ConfigMap / Secret:** non-sensitive config / credentials, injected as env vars or files.

## Known limitation (good interview point)

Ingestion runs **inside the API process**: a large PDF ties up a worker (spaCy + Gemini calls)
while it is processed, and every API pod carries the ~1 GB spaCy model. In production, ingestion
would move to a separate worker fed by a queue, so API pods stay small and the HPA can scale them
on query load alone. The schema is also created with `create_all` (no migrations yet); Alembic
would be the next step before the tables change again.
