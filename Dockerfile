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

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
