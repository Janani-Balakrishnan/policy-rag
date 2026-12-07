"""
The reranker model files, pinned: an exact commit of the Hugging Face repo, plus the sha256
of the ONNX weights, checked after every download.

fastembed itself always downloads the LATEST commit of a model repo, so a silent upstream
change could alter every rerank score. Instead, these files are downloaded here at a fixed
commit, and fastembed loads them from the folder (`specific_model_path`), never the network.

Used by the Dockerfile at build time (before the rest of the app is copied, so code changes
don't re-download the model) and by rerank.py when a local folder is missing:

    python app/reranker_model.py <folder>

This file only needs huggingface_hub (installed with fastembed), not the app.
"""

import hashlib
import sys
from pathlib import Path

REPO = "Xenova/ms-marco-MiniLM-L-6-v2"     # ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2
REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
ONNX_FILE = "onnx/model.onnx"
ONNX_SHA256 = "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870"
# What fastembed reads: the weights, the tokenizer and its settings.
FILES = [ONNX_FILE, "config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):     # 1 MB at a time
            digest.update(block)
    return digest.hexdigest()


def fetch(folder: Path) -> Path:
    """Download the pinned files into `folder` and verify the weights. Returns `folder`."""
    from huggingface_hub import hf_hub_download
    folder = Path(folder)
    for name in FILES:
        hf_hub_download(REPO, name, revision=REVISION, local_dir=folder)
    actual = sha256_of(folder / ONNX_FILE)
    if actual != ONNX_SHA256:
        (folder / ONNX_FILE).unlink()                  # never leave unverified weights behind
        raise RuntimeError(f"{REPO}@{REVISION}: {ONNX_FILE} has sha256 {actual}, "
                           f"expected {ONNX_SHA256}. Refusing to use it.")
    return folder


def is_complete(folder: Path) -> bool:
    return all((Path(folder) / name).is_file() for name in FILES)


if __name__ == "__main__":
    target = fetch(Path(sys.argv[1]))
    print(f"{REPO}@{REVISION[:12]} -> {target} (sha256 verified)")
