"""Paper reputation: human strikes as a persistent, propagating relevance signal.

When users strike a retrieved paper as irrelevant, that judgment shouldn't die
with the run. Each strike makes the paper a negative seed whose "badness" flows
through the embedding-similarity graph — a personalized-PageRank-with-restart
flavor, one hop: a candidate's badness is how similar it is to known-struck
papers, weighted by how often each was struck. So a paper struck repeatedly
(across users, globally) sinks, and papers strongly similar to known-bad ones
sink with it, even if never struck themselves.

Strikes are weak, idiosyncratic signals individually, so this is deliberately
conservative: it only DROPS a candidate when badness clears a threshold that
takes ~2 direct strikes or strong similarity to a heavily-struck paper. A
single strike never removes a paper (one person's off-topic is another's core
read), and dropping never empties the pool below the diversity target.

Store: Redis hash `paper:rep` (id -> {w, vec}) when remote, else a local json.
Vectors are the struck papers' embeddings (fp16), pulled from the corpus.
Best-effort throughout: reputation must never break or slow retrieval.
"""

import base64
import json
import threading

import numpy as np

from . import storage
from .config import CORPUS, REPUTATION, REPUTATION_DROP, REPUTATION_MIN_SIM, WRITE_BASE

_lock = threading.Lock()
_LOCAL = WRITE_BASE / ".arxiv_cache" / "reputation.json"


def _key(arxiv_id: str) -> str:
    return arxiv_id.split("v")[0]


def _load_raw() -> dict:
    if not REPUTATION:
        return {}
    try:
        if storage.REMOTE:
            flat = storage._cmd("HGETALL", "paper:rep") or []
            return {flat[i]: json.loads(flat[i + 1]) for i in range(0, len(flat) - 1, 2)}
        if _LOCAL.exists():
            return json.loads(_LOCAL.read_text())
    except (storage.StorageError, OSError, json.JSONDecodeError, ValueError):
        pass
    return {}


def record_strikes(struck_ids: list[str]) -> int:
    """Register human strikes: bump each paper's weight and cache its vector
    (from the corpus) for propagation. Returns how many were recorded."""
    if not REPUTATION or not struck_ids:
        return 0
    from . import corpus

    keys = [_key(s) for s in struck_ids]
    vecs = corpus.get_vectors(keys) if CORPUS else {}
    with _lock:
        raw = _load_raw()
        for k in keys:
            entry = raw.get(k) or {}
            entry["w"] = float(entry.get("w", 0.0)) + 1.0
            if k in vecs and "vec" not in entry:
                entry["vec"] = base64.b64encode(
                    np.asarray(vecs[k], dtype=np.float16).tobytes()
                ).decode()
            raw[k] = entry
        try:
            if storage.REMOTE:
                storage._cmd("HSET", "paper:rep", *[x for k in keys for x in (k, json.dumps(raw[k]))])
            else:
                _LOCAL.parent.mkdir(parents=True, exist_ok=True)
                _LOCAL.write_text(json.dumps(raw))
        except (storage.StorageError, OSError):
            return 0
    return len(keys)


def _seed_matrix(raw: dict):
    """(ids, weights, vec-matrix) for penalized papers that carry a vector."""
    ids, ws, vs = [], [], []
    for k, e in raw.items():
        v = e.get("vec")
        if not v:
            continue
        try:
            arr = np.frombuffer(base64.b64decode(v), dtype=np.float16).astype(np.float32)
        except (ValueError, TypeError):
            continue
        ids.append(k); ws.append(float(e.get("w", 1.0))); vs.append(arr)
    if not vs:
        return [], None, None
    dim = min(len(a) for a in vs)
    mat = np.stack([a[:dim] for a in vs])
    return ids, np.asarray(ws), mat


def badness(cand_ids: list[str], cand_matrix) -> "np.ndarray":
    """Per-candidate badness = w for an exact strike + propagated similarity to
    struck seeds (only counting sim above REPUTATION_MIN_SIM, so propagation
    stays local). Returned aligned to cand_ids; all-zeros when nothing applies."""
    n = len(cand_ids)
    out = np.zeros(n, dtype=np.float32)
    if not REPUTATION:
        return out
    raw = _load_raw()
    if not raw:
        return out
    key_w = {k: float(e.get("w", 1.0)) for k, e in raw.items()}
    # direct: a candidate that is itself a struck paper
    for i, cid in enumerate(cand_ids):
        out[i] += key_w.get(_key(cid), 0.0)
    # propagated: similarity to struck seeds that carry vectors
    ids, ws, seed = _seed_matrix(raw)
    if seed is not None and cand_matrix is not None and cand_matrix.shape[1] == seed.shape[1]:
        sims = np.asarray(cand_matrix) @ seed.T           # (cands, seeds)
        sims[sims < REPUTATION_MIN_SIM] = 0.0             # keep propagation local
        seed_key = set(ids)
        prop = sims @ ws
        # don't double-count a candidate's own exact-strike weight in propagation
        for i, cid in enumerate(cand_ids):
            if _key(cid) in seed_key:
                # exact seed similarity to itself is 1.0*w — already in `direct`
                prop[i] -= key_w.get(_key(cid), 0.0)
        out += np.maximum(prop, 0.0)
    return out


def filter_candidates(papers: list, embed_fn) -> list:
    """Drop candidates whose badness clears REPUTATION_DROP, but never below the
    diversity target — if too many would go, keep the least-bad. `embed_fn`
    returns the candidate embedding matrix (papers already carry embeddings from
    the relevance filter, so this is usually a no-op read)."""
    from .config import DIVERSE_K

    if not REPUTATION or not papers:
        return papers
    try:
        raw = _load_raw()
        if not raw:
            return papers
        mat = embed_fn(papers)
        b = badness([p.arxiv_id for p in papers], mat)
    except Exception:
        return papers  # never break retrieval over reputation
    keep = [p for p, bb in zip(papers, b) if bb < REPUTATION_DROP]
    dropped = len(papers) - len(keep)
    if dropped and len(keep) >= DIVERSE_K:
        return keep
    if dropped:  # would over-prune: keep the least-bad up to max(DIVERSE_K, len(keep))
        order = np.argsort(b)
        target = max(DIVERSE_K, len(keep))
        return [papers[i] for i in sorted(order[:target])]
    return papers
