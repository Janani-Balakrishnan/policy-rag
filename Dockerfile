# ---------------------------------------------------------------- stage 1: web app
# Node exists ONLY in this stage: the final image gets the built files (about 250 KB of
# HTML/JS/CSS) and nothing else, no Node and no node_modules.
FROM node:22-slim AS frontend
WORKDIR /build
# Lockfile first: `npm ci` installs exactly the locked versions, and this layer is reused
# until package.json / package-lock.json change.
COPY frontend/package.json frontend/package-lock.json frontend/.npmrc ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------- stage 2: the API
FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Reranker model: downloaded at BUILD time at a pinned commit, sha256 verified
# (app/reranker_model.py), so a running container never downloads a model. That file is
# copied on its own first, so a code change doesn't re-download the 91 MB model.
ENV RERANK_MODEL_DIR=/srv/models/ms-marco-MiniLM-L-6-v2
COPY app/reranker_model.py ./app/reranker_model.py
RUN python app/reranker_model.py "$RERANK_MODEL_DIR"
# From here on, the Hugging Face library may not touch the network at all.
ENV HF_HUB_OFFLINE=1

COPY app ./app
# The built web app, served by FastAPI at / (FRONTEND_DIR defaults to /srv/frontend/dist).
COPY --from=frontend /build/dist ./frontend/dist
# Demo PDFs + manifest for the Kubernetes ingest Job (k8s/ingest/job.yaml). Fictional data,
# including an onboarding form with FAKE personal data used to test redaction. Real documents
# would come from object storage, not the image.
COPY sample_docs ./sample_docs

# Run as a non-root user with a fixed NUMERIC id: Kubernetes' runAsNonRoot can only verify a
# number (a user name could map to root inside the image).
RUN useradd --uid 10001 --create-home appuser
USER 10001

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
