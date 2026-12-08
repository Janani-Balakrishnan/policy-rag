"""
Cross-encoder reranking with ms-marco-MiniLM-L-6-v2, run by fastembed (ONNX Runtime, CPU).

A cross-encoder reads the question and one chunk TOGETHER and outputs one relevance score.
That is more accurate than comparing two separately made embeddings, but needs one model
run per (question, chunk) pair, so it only reranks the ~20 candidates hybrid search found.

Scores are raw logits: unbounded, higher = more relevant. Clearly unrelated pairs score
around -10; the not-found threshold (RAG_MIN_RERANK_SCORE in main.py) is compared to these.

The model is loaded once per process (get_reranker), like the PII model: main.py starts the
load in the background at startup and /readyz waits for it.
"""

import os
import threading
from pathlib import Path
from typing import List, Optional

from app import reranker_model

MODEL_DIR = Path(os.getenv("RERANK_MODEL_DIR", "models/ms-marco-MiniLM-L-6-v2"))
# Longest (question + chunk) the model reads, in tokens. 512 is this model's limit
# (BERT position embeddings); longer input is cut from the end of the CHUNK, so the
# question is always read whole. Lower values are faster but may cut off the answer.
MAX_TOKENS = int(os.getenv("RERANK_MAX_TOKENS", "512"))
# ONNX Runtime threads for one rerank call. Set it to the CPUs the container may use:
# more threads than CPUs only compete for them. Left unset, ONNX Runtime picks its own
# number, which was slower than 2 on a 2-CPU Docker Desktop VM (2,105 vs 1,648 ms for 20
# pairs; 4 threads: 1,996 ms). Default 1 is safe anywhere; docker-compose sets 2.
THREADS = int(os.getenv("RERANK_THREADS", "1"))
# Pairs per model run. Each batch is padded to its longest pair, so smaller batches waste
# less work on padding: 8 was ~140 ms faster than one batch of 20 with 2 threads.
BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "8"))

_lock = threading.Lock()
_model = None


def get_reranker():
    """Load on first use; later calls return the same model. Thread-safe (see pii.py)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                if not reranker_model.is_complete(MODEL_DIR):    # local dev: fetch once
                    reranker_model.fetch(MODEL_DIR)
                model = TextCrossEncoder(model_name=reranker_model.REPO,
                                         specific_model_path=str(MODEL_DIR),
                                         threads=THREADS)
                # Make the cut explicit instead of relying on fastembed's default.
                # "longest_first" trims the longer text of the pair: the chunk.
                model.model.tokenizer.enable_truncation(max_length=MAX_TOKENS,
                                                        strategy="longest_first")
                _model = model
    return _model


def is_loaded() -> bool:
    return _model is not None


def rerank(question: str, texts: List[str]) -> List[float]:
    """One score per text, in the same order. Blocking (CPU): call it in a worker thread."""
    if not texts:
        return []
    return [float(s) for s in get_reranker().rerank(question, texts, batch_size=BATCH_SIZE)]


def max_tokens() -> Optional[int]:
    """The truncation limit actually in effect (for tests and /search output)."""
    truncation = get_reranker().model.tokenizer.truncation
    return truncation["max_length"] if truncation else None
