"""
A small disk cache for paid API results (embeddings now; answers and judgments later).

The key is a SHA-256 of everything that can change the result (model, settings, full
input), serialised as canonical JSON (sorted keys, no extra spaces). So:
  - the same request always maps to the same file, whatever order the parts were given in;
  - any change (one character of the prompt, another model) is a different key: a stale
    result can never be reused by mistake.

Values are JSON files under eval/cache/<namespace>/<key>.json (eval/cache/ is gitignored).
Never put API keys or request headers into a key's parts: only what defines the result.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

CACHE_DIR = Path(__file__).parent / "cache"


def cache_key(**parts: Any) -> str:
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, namespace: str, root: Path = CACHE_DIR):
        self.dir = root / namespace

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> Optional[Any]:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, value: Any) -> None:
        """Write to a temp file, then rename: an interrupted run never leaves a half file
        that a later run would read as a valid result."""
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
