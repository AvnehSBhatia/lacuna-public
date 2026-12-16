"""Persistent cross-run paper corpus — the retrieval layer's long-term memory.

Every paper any run ever pulls from arXiv is upserted here with its embedding.
Retrieval then works RAG-style: semantic hits from the local corpus merge into
the candidate pool instantly (no network, no rate limit), and when arXiv is
429-blocking the machine the corpus alone can carry a run.

Two storage backends, both append-only so writes are O(1) at any size:

local files (default):
  papers.jsonl  - one JSON object per paper (line N <-> vector row N)
  vectors.f32   - raw little-endian float32 rows
  corpus.lock   - flock'd write gate (server, tests, scripts are separate
                  processes; same reasoning as the arXiv pace lock)

Redis (storage.REMOTE, i.e. deployed on Vercel): numbered chunks under a
dim-prefixed namespace — corpus:{dim}:chunks counts them, corpus:{dim}:m:{i}
holds a JSON list of papers, corpus:{dim}:v:{i}} the base64 float32 block.
Each add() writes one new chunk (INCR is the only coordination needed), and
readers batch-fetch only chunks they haven't seen. The dim prefix means an
embedding-backend switch starts a fresh corpus instead of mixing vector spaces.

Readers reload lazily when the store grows. Vectors are L2-normalized by the
embedder, so similarity is a plain dot product (matrix @ query).
"""

import base64
import json
import threading
import zlib

import numpy as np

from . import storage
from .arxiv_client import Paper
from .config import CORPUS, CORPUS_DIR, CORPUS_MIN_SIM

_lock = threading.Lock()
_ids: dict[str, int] = {}
_meta: list[dict] = []
_matrix: np.ndarray | None = None
_loaded_bytes = 0  # local backend: size of papers.jsonl we've ingested
_loaded_chunks = 0  # redis backend: chunk count we've ingested

_META = CORPUS_DIR / "papers.jsonl"
_VECS = CORPUS_DIR / "vectors.f32"


def _key(arxiv_id: str) -> str:
    return arxiv_id.split("v")[0]


_dim: int | None = None  # active vector space (remote mode); rows never mix dims

# Remote chunk wire format v2 — sized for Upstash's request cap and priced in
# commands and bytes: metadata is columnar (one array per field) and
# zlib-compressed (~4-5x smaller than row-wise JSON), vectors are float16
# (2x smaller; unit vectors lose nothing that survives a dot product).
# Prefixes keep v1 chunks readable: "z:" = columnar+zlib, "h:" = float16.
_META_KEYS = ("arxiv_id", "title", "abstract", "authors", "url")


def _pack_meta(metas: list[dict]) -> str:
    def col(k, m):
        v = m.get(k, [] if k == "authors" else "")
        return (v or "")[:900] if k == "abstract" else v  # bound stored abstract size
    cols = {k: [col(k, m) for m in metas] for k in _META_KEYS}
    return "z:" + base64.b64encode(zlib.compress(json.dumps(cols).encode(), 6)).decode()


def _unpack_meta(raw: str) -> list[dict]:
    if raw.startswith("z:"):
        cols = json.loads(zlib.decompress(base64.b64decode(raw[2:])))
        n = len(cols["arxiv_id"])
        return [{k: cols[k][i] for k in _META_KEYS} for i in range(n)]
    return json.loads(raw)  # v1: plain JSON list


def _pack_vecs(block: np.ndarray) -> str:
    return "h:" + base64.b64encode(block.astype(np.float16).tobytes()).decode()


def _unpack_vecs(raw: str, n: int) -> np.ndarray | None:
    if raw.startswith("h:"):
        flat = np.frombuffer(base64.b64decode(raw[2:]), dtype=np.float16).astype(np.float32)
    else:
        flat = np.frombuffer(base64.b64decode(raw), dtype=np.float32).copy()
    if not n or flat.size % n:
        return None
    block = flat.reshape(n, -1)
    norms = np.linalg.norm(block, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return block / norms  # re-normalize after the fp16 round-trip


def _ingest(meta: list[dict], block: np.ndarray) -> None:
    """Append rows to the in-memory index, deduped by versionless id."""
    global _matrix
    if _matrix is not None and block.shape[1] != _matrix.shape[1]:
        return  # foreign vector space; never mix
    keep = [i for i, m in enumerate(meta) if _key(m["arxiv_id"]) not in _ids]
    if not keep:
        return
    block = block[keep]
    _matrix = block if _matrix is None else np.vstack([_matrix, block])
    for i in keep:
        _ids[_key(meta[i]["arxiv_id"])] = len(_meta)
        _meta.append(meta[i])


def _set_dim(dim: int) -> None:
    """Pin the active vector space; switching backends resets the in-memory
    index so 384-dim and 1536-dim rows can never share a matrix."""
    global _dim, _matrix, _loaded_chunks
    if _dim == dim:
        return
    _dim = dim
    _ids.clear()
    _meta.clear()
    _matrix = None
    _loaded_chunks = 0


def _reload_remote() -> None:
    global _loaded_chunks
    try:
        if _dim is None:
            raw = storage.get("corpus:dim")  # written by the last append
            if not raw:
                return
            _set_dim(int(raw))
        ns = f"corpus:{_dim}"
        total = int(storage.get(f"{ns}:chunks") or 0)
        if total <= _loaded_chunks:
            return
        cmds = []
        for i in range(_loaded_chunks, total):
            cmds.append(["GET", f"{ns}:m:{i}"])
            cmds.append(["GET", f"{ns}:v:{i}"])
        results = storage.pipeline(cmds)
        for j in range(0, len(results) - 1, 2):
            m_raw, v_raw = results[j], results[j + 1]
            if not m_raw or not v_raw:
                continue  # chunk counter raced ahead of its data; next reload gets it
            meta = _unpack_meta(m_raw)
            block = _unpack_vecs(v_raw, len(meta))
            if meta and block is not None:
                _ingest(meta, block)
        _loaded_chunks = total
    except (storage.StorageError, ValueError, json.JSONDecodeError, OSError):
        pass  # corpus is best-effort


def _reload_local() -> None:
    global _loaded_bytes
    try:
        size = _META.stat().st_size
    except OSError:
        return
    if size <= _loaded_bytes:
        return
    try:
        lines = _META.read_text().splitlines()
        meta = [json.loads(ln) for ln in lines if ln.strip()]
        raw = np.fromfile(_VECS, dtype=np.float32)
    except (OSError, json.JSONDecodeError):
        return
    if not meta:
        return
    dim = raw.size // len(meta)
    if dim == 0 or raw.size % len(meta):
        return  # files out of alignment (interrupted write); skip until next append fixes it
    _meta.clear()
    _ids.clear()
    global _matrix
    _matrix = None
    _ingest(meta, raw.reshape(len(meta), dim))
    _loaded_bytes = size


def _reload() -> None:
    (_reload_remote if storage.REMOTE else _reload_local)()


def size() -> int:
    if not CORPUS:
        return 0
    # Remote: a dedicated paper counter, never a full corpus reload. Cold
    # /api/stats used to pipeline-GET every chunk (p90 4.9s on the landing page).
    if storage.REMOTE:
        n = _remote_count()
        if n is not None:
            return n
    with _lock:
        _reload()
        return len(_meta)


def _remote_count() -> int | None:
    """Paper count from Redis without loading vectors."""
    try:
        dim = storage.get("corpus:dim")
        if not dim:
            return 0
        cached = storage.get(f"corpus:{dim}:n")
        if cached is not None:
            return int(cached)
        ns = f"corpus:{dim}"
        total = int(storage.get(f"{ns}:chunks") or 0)
        n = 0
        for i in range(0, total, 40):
            raws = storage.pipeline(
                [["GET", f"{ns}:m:{j}"] for j in range(i, min(i + 40, total))]
            )
            for raw in raws:
                if raw:
                    n += len(_unpack_meta(raw))
        storage.set(f"{ns}:n", str(n))
        return n
    except (storage.StorageError, ValueError, json.JSONDecodeError, OSError, TypeError):
        return None


def _append_remote(fresh: list[Paper]) -> int:
    dim = int(np.asarray(fresh[0].embedding).shape[0])
    ns = f"corpus:{dim}"
    # ~1MB REST request cap on the free tier; chunk to stay well under it
    # (fp16 b64 ≈ dim*2*1.34 bytes per paper).
    per = max(1, 450_000 // (dim * 2))
    written = 0
    for i in range(0, len(fresh), per):
        batch = fresh[i : i + per]
        block = np.stack([np.asarray(p.embedding, dtype=np.float32) for p in batch])
        idx = int(storage._cmd("INCR", f"{ns}:chunks")) - 1
        storage.pipeline([
            ["SET", "corpus:dim", dim],
            ["SET", f"{ns}:m:{idx}", _pack_meta([p.to_dict() for p in batch])],
            ["SET", f"{ns}:v:{idx}", _pack_vecs(block)],
        ])
        # Only bump the paper counter once it exists — otherwise INCRBY from 0
        # would undercount the historical corpus. size() backfills on miss.
        try:
            if storage._cmd("EXISTS", f"{ns}:n"):
                storage._cmd("INCRBY", f"{ns}:n", len(batch))
        except storage.StorageError:
            pass
        written += 1
    return written


def _append_local(fresh: list[Paper]) -> int:
    import fcntl

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_DIR / "corpus.lock", "a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        try:
            with open(_META, "a") as mf, open(_VECS, "ab") as vf:
                for p in fresh:
                    mf.write(json.dumps(p.to_dict()) + "\n")
                    vf.write(np.asarray(p.embedding, dtype=np.float32).tobytes())
        finally:
            fcntl.flock(gate, fcntl.LOCK_UN)
    return 0


def add(papers: list[Paper]) -> int:
    """Upsert papers (deduped by versionless id). Papers whose .embedding is
    already set (the relevance filter caches them) cost nothing to add; the
    rest are embedded in one batch. Returns how many were new."""
    if not CORPUS or not papers:
        return 0
    with _lock:
        _reload()
        fresh: list[Paper] = []
        seen: set[str] = set()
        for p in papers:
            k = _key(p.arxiv_id)
            if k in _ids or k in seen:
                continue
            seen.add(k)
            fresh.append(p)
        if not fresh:
            return 0

        missing = [p for p in fresh if p.embedding is None]
        if missing:
            from . import embedder

            rows = embedder.encode([f"{p.title}. {p.abstract}" for p in missing])
            for p, row in zip(missing, rows):
                p.embedding = row

        if storage.REMOTE:
            dim = int(np.asarray(fresh[0].embedding).shape[0])
            if dim != _dim:
                _set_dim(dim)
                _reload_remote()  # dedupe against the right namespace
                fresh = [p for p in fresh if _key(p.arxiv_id) not in _ids]
                if not fresh:
                    return 0

        try:
            (_append_remote if storage.REMOTE else _append_local)(fresh)
        except (OSError, storage.StorageError):
            return 0  # corpus is best-effort; never fail retrieval over it

        _ingest(
            [p.to_dict() for p in fresh],
            np.stack([np.asarray(p.embedding, dtype=np.float32) for p in fresh]),
        )
        global _loaded_bytes, _loaded_chunks
        if storage.REMOTE:
            _loaded_chunks += 1
        else:
            try:
                _loaded_bytes = _META.stat().st_size
            except OSError:
                pass
        return len(fresh)


def consolidate() -> int:
    """Rewrite the remote corpus into maximally-full chunks. The per-add append
    model fragments into many small chunks (the indexer makes hundreds); every
    cold start GETs all of them, so consolidation cuts both stored key overhead
    and per-cold-start command count. Returns the new chunk count."""
    if not storage.REMOTE:
        return 0
    with _lock:
        if _dim is None:
            raw = storage.get("corpus:dim")
            if not raw:
                return 0
            _set_dim(int(raw))
        _reload_remote()
        if _matrix is None or not _meta:
            return 0
        ns = f"corpus:{_dim}"
        old = int(storage.get(f"{ns}:chunks") or 0)
        per = max(1, 450_000 // (_dim * 2))
        metas, matrix = list(_meta), _matrix
        k = 0
        for i in range(0, len(metas), per):
            storage.pipeline([
                ["SET", f"{ns}:m:{k}", _pack_meta(metas[i : i + per])],
                ["SET", f"{ns}:v:{k}", _pack_vecs(np.asarray(matrix[i : i + per]))],
            ])
            k += 1
        cleanup = [["SET", f"{ns}:chunks", k]]
        for j in range(k, old):
            cleanup.append(["DEL", f"{ns}:m:{j}"])
            cleanup.append(["DEL", f"{ns}:v:{j}"])
        storage.pipeline(cleanup)
        global _loaded_chunks
        _loaded_chunks = k
        return k


def get_vectors(arxiv_ids: list[str]) -> dict[str, "np.ndarray"]:
    """Stored embeddings for the given papers (versionless), for any that are
    indexed. Used by the reputation layer to seed strike propagation."""
    if not CORPUS:
        return {}
    with _lock:
        _reload()
        if _matrix is None:
            return {}
        out = {}
        for aid in arxiv_ids:
            i = _ids.get(_key(aid))
            if i is not None:
                out[_key(aid)] = _matrix[i]
        return out


def search(query: str, k: int = 25, min_sim: float | None = None) -> list[Paper]:
    """Top-k semantically similar papers from the corpus, embeddings attached
    so downstream diversity selection reuses them without re-encoding."""
    if not CORPUS:
        return []
    with _lock:
        _reload()
        if _matrix is None or not _meta:
            return []
        matrix, meta = _matrix, list(_meta)

    from . import embedder

    floor = CORPUS_MIN_SIM if min_sim is None else min_sim
    target = embedder.encode([query])[0].astype(np.float32)
    if target.shape[0] != matrix.shape[1]:
        if not storage.REMOTE:
            return []  # local files hold a different backend's vectors
        # The active backend's vector space is the truth: switch namespaces
        # and reload the matching corpus.
        with _lock:
            _set_dim(int(target.shape[0]))
            _reload_remote()
            if _matrix is None or not _meta:
                return []
            matrix, meta = _matrix, list(_meta)
    sims = matrix @ target
    order = np.argsort(-sims)[:k]
    out: list[Paper] = []
    for i in order:
        if float(sims[i]) < floor:
            break
        m = meta[int(i)]
        p = Paper(
            arxiv_id=m["arxiv_id"], title=m["title"], abstract=m["abstract"],
            authors=m.get("authors", []), url=m.get("url", ""),
        )
        p.embedding = matrix[int(i)]
        out.append(p)
    return out
