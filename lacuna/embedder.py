"""Embeddings behind one encode() call, with two backends.

local (default): the lazily-loaded SentenceTransformer singleton — free and
fast once warm, but torch cannot ship inside a Vercel function bundle.
azure: an embeddings deployment on the same Azure AI Foundry resource
(LACUNA_EMBED_DEPLOYMENT, e.g. text-embedding-3-small), hit over raw REST
like llm.py. Used on Vercel automatically.

Both paths return L2-normalized vectors so cosine similarity stays a plain
dot product everywhere in the codebase. A small hash-keyed cache absorbs
repeat encodes of the same idea/query text within a process.
"""

import functools
import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

_cache: dict[str, "object"] = {}
_CACHE_MAX = 4096


@functools.lru_cache(maxsize=1)
def get_embedder() -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    from .config import EMBED_MODEL

    return SentenceTransformer(EMBED_MODEL)


def _encode_local(texts: list[str]):
    return get_embedder().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )


_azure_session = None


def _encode_azure(texts: list[str]):
    import time

    import numpy as np
    import requests

    from .config import API_KEY, AZURE_ENDPOINT, EMBED_DEPLOYMENT

    global _azure_session
    url = AZURE_ENDPOINT.replace("chat/completions", "embeddings")
    rows: list = []
    for i in range(0, len(texts), 96):
        batch = [t[:6000] for t in texts[i : i + 96]]
        ATTEMPTS = 10
        for attempt in range(1, ATTEMPTS + 1):
            # Keep-alive session = replica stickiness: while a fresh Azure
            # deployment propagates, some gateway replicas 404 it — but a
            # connection that landed on a good replica keeps working. Reuse it;
            # on 404, rebuild the session so the next attempt rerolls the
            # replica. Bounded: a genuinely wrong deployment name still fails
            # in seconds.
            if _azure_session is None:
                _azure_session = requests.Session()
            try:
                r = _azure_session.post(
                    url,
                    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                    json={"model": EMBED_DEPLOYMENT, "input": batch},
                    timeout=60,
                )
                if attempt < ATTEMPTS:
                    if r.status_code == 404:
                        _azure_session = None  # reroll the replica
                        time.sleep(0.3)
                        continue
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(2 * attempt)
                        continue
                r.raise_for_status()
                break
            except requests.RequestException:
                _azure_session = None
                if attempt == ATTEMPTS:
                    raise
                time.sleep(1.5)
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        rows.extend(d["embedding"] for d in data)
    matrix = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def encode(texts: list[str]):
    """Returns L2-normalized embeddings so cosine similarity reduces to a dot product."""
    import numpy as np

    from .config import EMBED_BACKEND

    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    missing = [(i, t) for i, (k, t) in enumerate(zip(keys, texts)) if k not in _cache]
    if missing:
        fresh = (_encode_azure if EMBED_BACKEND == "azure" else _encode_local)(
            [t for _, t in missing]
        )
        if len(_cache) > _CACHE_MAX:
            _cache.clear()
        for (i, _), row in zip(missing, fresh):
            _cache[keys[i]] = row
    return np.stack([_cache[k] for k in keys])


def similarity_matrix(matrix):
    return matrix @ matrix.T


def similarity(a, b) -> float:
    return float(a @ b)
