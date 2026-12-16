"""arXiv retrieval and diversity-based selection.

Retrieves a broad candidate pool for the user's idea, then picks one paper per
embedding cluster so the final set covers distinct approaches instead of being
the ten nearest neighbors of the query.
"""

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import arxiv
import requests
import numpy as np

from . import embedder
from .config import (
    ARXIV_BACKOFF_SECONDS,
    ARXIV_PACE_FILE,
    ARXIV_CACHE,
    ARXIV_CACHE_DIR,
    ARXIV_CACHE_TTL_DAYS,
    ARXIV_MAX_RESULTS,
    ARXIV_MIN_INTERVAL,
    DIVERSE_K,
)

# arXiv rate-limits per IP, not per client or process. Stage fan-out runs
# searches from thread pools, and the server, tests, and scripts are separate
# processes - so pacing must be machine-global: a flock'd timestamp file under
# the cache dir. Every arXiv request on this machine passes through it.
_request_lock = threading.Lock()


def _paced():
    from . import storage

    if storage.REMOTE:
        # Serverless: no shared filesystem, so the pacing slot is a Redis
        # SET NX PX. Bounded wait — arXiv rate-limits per egress IP and
        # instances may not even share one, so this is best-effort spacing,
        # with the shared cache + corpus absorbing most retrievals anyway.
        import random

        # Capped attempts: pacing is best-effort (instances may not share an
        # egress IP) and each try is a Redis command — don't spend dozens of
        # them queueing for a slot.
        for _ in range(6):
            try:
                if storage.setnx_px("arxiv:pace", "1", int(ARXIV_MIN_INTERVAL * 1000)):
                    return
            except storage.StorageError:
                time.sleep(ARXIV_MIN_INTERVAL)
                return
            time.sleep(0.6 + random.random() * 0.6)
        return

    import fcntl

    with _request_lock:
        try:
            # One pace file per machine, not per cache dir: the server, the CLI and
            # the benchmark share one egress IP, so they must share one clock.
            with open(_PACE_FILE, "a+") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    fh.seek(0)
                    try:
                        last = float(fh.read().strip() or 0)
                    except ValueError:
                        last = 0.0
                    wait = last + ARXIV_MIN_INTERVAL - time.time()
                    if wait > 0:
                        time.sleep(wait)
                    fh.seek(0)
                    fh.truncate()
                    fh.write(str(time.time()))
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
        except OSError:
            # Lock file unavailable: fall back to in-process spacing.
            time.sleep(ARXIV_MIN_INTERVAL)


_PACE_FILE = ARXIV_PACE_FILE
_BLOCK_FILE = _PACE_FILE.with_name(_PACE_FILE.name + ".blocked")
# After a 429, arXiv keeps refusing for a while; more requests only extend the
# block. Searches inside this window fail at once and callers fall back to the
# cache and the corpus.


class ArxivRateLimited(RuntimeError):
    pass


def _blocked_until() -> float:
    try:
        return float(_BLOCK_FILE.read_text().strip() or 0)
    except (OSError, ValueError):
        return 0.0


def _mark_blocked() -> None:
    try:
        _BLOCK_FILE.write_text(str(time.time() + ARXIV_BACKOFF_SECONDS))
    except OSError:
        pass


# The indexer sets this so its synthetic frontier queries populate the disk
# cache and the corpus, but NOT the shared Redis query cache — nobody will ever
# re-search "studied perturbed", so it would just be dead storage on the paid
# tier. Real user queries (the server) leave it False.
skip_remote_cache = False

# Redis query-cache TTL: entries are served-stale-on-failure within this window,
# so it bounds growth without blinding the fallback. 45 days.
_REDIS_CACHE_TTL = 45 * 86400


def _cache_path(key: str):
    return ARXIV_CACHE_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.json"


def _pack_payload(payload: dict) -> str:
    import base64
    import zlib

    return "z:" + base64.b64encode(zlib.compress(json.dumps(payload).encode(), 6)).decode()


def _unpack_payload(raw: str) -> dict | None:
    import base64
    import zlib

    try:
        if raw.startswith("z:"):
            return json.loads(zlib.decompress(base64.b64decode(raw[2:])))
        return json.loads(raw)  # legacy uncompressed
    except (ValueError, zlib.error):
        return None


def _parse_cached(data: dict) -> tuple[list["Paper"], bool] | None:
    try:
        papers = []
        for d in data["papers"]:
            p = Paper(d["arxiv_id"], d["title"], d["abstract"], d.get("authors", []), d.get("url", ""))
            p.source, p.venue = d.get("source", "arxiv"), d.get("venue", "arXiv")
            p.year, p.citations = d.get("year"), d.get("citations", 0)
            papers.append(p)
    except (KeyError, TypeError):
        return None
    fresh = (time.time() - data.get("at", 0)) < ARXIV_CACHE_TTL_DAYS * 86400
    return papers, fresh


def _cache_read(key: str) -> tuple[list["Paper"], bool] | None:
    """Return (papers, is_fresh) for a cached query, or None if absent/corrupt.

    Two tiers: the local disk cache first (on Vercel that's /tmp — free hits
    while an instance is warm), then the shared Redis cache so every instance
    benefits from every instance's fetches. Entries carry their own timestamp
    rather than a Redis TTL, so a stale entry still serves as a fallback when
    arXiv itself is refusing us."""
    if not ARXIV_CACHE:
        return None
    try:
        parsed = _parse_cached(json.loads(_cache_path(key).read_text()))
        if parsed:
            return parsed
    except (OSError, json.JSONDecodeError):
        pass
    from . import storage

    if storage.REMOTE:
        try:
            raw = storage.get(f"arxiv:q:{hashlib.sha1(key.encode()).hexdigest()[:20]}")
            data = _unpack_payload(raw) if raw else None
            if isinstance(data, dict):
                parsed = _parse_cached(data)
                if parsed:
                    # Warm this instance's disk tier, keeping the original
                    # timestamp so a stale entry doesn't masquerade as fresh.
                    _cache_write(key, parsed[0], local_only=True, at=data.get("at"))
                    return parsed
        except storage.StorageError:
            pass
    return None


def _cache_write(key: str, papers: list["Paper"], local_only: bool = False, at: float | None = None) -> None:
    if not ARXIV_CACHE or not papers:
        return
    # Abstracts are the bulk of the payload and only the gist is needed for
    # screening/cards; cap them to bound both cache and corpus storage.
    def slim(p: "Paper") -> dict:
        d = p.to_dict()
        d["abstract"] = (d.get("abstract") or "")[:900]
        return d

    payload = {"key": key, "at": at or time.time(), "papers": [slim(p) for p in papers]}
    try:
        ARXIV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _cache_path(key)
        tmp = path.with_suffix(f".tmp{threading.get_ident()}")
        tmp.write_text(json.dumps(payload))
        tmp.replace(path)
    except OSError:
        pass  # cache is best-effort; never fail a search over it
    if local_only or skip_remote_cache:
        return
    from . import storage

    if storage.REMOTE:
        try:
            storage.set(f"arxiv:q:{hashlib.sha1(key.encode()).hexdigest()[:20]}",
                        _pack_payload(payload), ttl_seconds=_REDIS_CACHE_TTL)
        except storage.StorageError:
            pass


class Paper:
    def __init__(self, arxiv_id: str, title: str, abstract: str, authors: list[str], url: str):
        self.arxiv_id = arxiv_id
        self.title = title
        self.abstract = abstract
        self.authors = authors
        self.url = url
        self.embedding: np.ndarray | None = None
        # Optional fields are populated by venue_client; keeping them on the
        # common record makes local/Redis persistence and existing UI cards
        # backwards-compatible with arXiv-only records.
        self.source, self.venue, self.year, self.citations = "arxiv", "arXiv", None, 0

    def to_dict(self) -> dict:
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "abstract": self.abstract,
            "authors": self.authors,
            "url": self.url,
            "source": self.source,
            "venue": self.venue,
            "year": self.year,
            "citations": self.citations,
        }


class ArxivFetcher:
    def search(self, query: str, max_results: int | None = None) -> list[Paper]:
        """Cached arXiv search: fresh cache hits skip the network entirely, and a
        stale entry is served when the live request fails or comes back empty
        (arXiv 429-blocks whole IPs; stale results beat blind stages)."""
        max_results = min(max_results or ARXIV_MAX_RESULTS, 100)
        key = f"q|{query.strip().lower()}|{max_results}"
        cached = _cache_read(key)
        if cached and cached[1]:
            return cached[0]

        try:
            papers = self._search_live(query, max_results)
        except Exception:
            if cached:
                return cached[0]
            raise
        if not papers and cached:
            return cached[0]
        _cache_write(key, papers)
        if papers:
            # Feed the cross-run corpus from every retrieval touchpoint (main
            # fetch, deep dives, dataset research). Deduped and best-effort;
            # runs off-thread so searches never wait on indexing.
            def _index(batch=list(papers)):
                try:
                    from . import corpus

                    corpus.add(batch)
                except Exception:
                    pass

            threading.Thread(target=_index, daemon=True).start()
        return papers

    def _search_live(self, query: str, max_results: int) -> list[Paper]:
        # The library's own retries would bypass the shared pace lock (each client
        # keeps its own clock), so it gets none and every attempt goes through
        # _paced(). A 429 is not retried: it starts the shared back-off instead.
        if time.time() < _blocked_until():
            raise ArxivRateLimited("arXiv rate limit back-off in effect")
        client = arxiv.Client(page_size=max_results, delay_seconds=0.0, num_retries=0)
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        err: Exception | None = None
        for _attempt in range(2):
            _paced()
            try:
                return [
                    Paper(
                        arxiv_id=result.get_short_id(),
                        title=result.title.replace("\n", " ").strip(),
                        abstract=result.summary.replace("\n", " ").strip(),
                        authors=[a.name for a in result.authors[:6]],
                        url=str(result.entry_id),
                    )
                    for result in client.results(search)
                ]
            except arxiv.HTTPError as e:
                if e.status == 429:
                    _mark_blocked()
                    raise ArxivRateLimited("arXiv answered 429") from e
                err = e
            except (arxiv.UnexpectedEmptyPageError, requests.exceptions.ConnectionError) as e:
                err = e
        raise err

    def get(self, arxiv_id: str) -> Paper:
        key = f"id|{_clean_id(arxiv_id)}"
        cached = _cache_read(key)
        if cached:  # id lookups are immutable enough that stale is fine too
            return cached[0][0]
        if time.time() < _blocked_until():
            raise ArxivRateLimited("arXiv rate limit back-off in effect")
        client = arxiv.Client(delay_seconds=0.0, num_retries=0)
        _paced()
        try:
            results = list(client.results(arxiv.Search(id_list=[_clean_id(arxiv_id)])))
        except arxiv.HTTPError as e:
            if e.status == 429:
                _mark_blocked()
                raise ArxivRateLimited("arXiv answered 429") from e
            raise
        if not results:
            raise ValueError(f"arXiv paper not found: {arxiv_id}")
        r = results[0]
        paper = Paper(
            arxiv_id=r.get_short_id(),
            title=r.title.replace("\n", " ").strip(),
            abstract=r.summary.replace("\n", " ").strip(),
            authors=[a.name for a in r.authors[:6]],
            url=str(r.entry_id),
        )
        _cache_write(key, [paper])
        return paper


def _clean_id(arxiv_id: str) -> str:
    return arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id


def select_diverse(papers: list[Paper], k: int | None = None) -> list[Paper]:
    """Cluster the candidate pool and return one representative paper per cluster.

    Greedy leader clustering on normalized embeddings; leaders are the highest
    ranked (most relevant) paper in each group. Falls back to spreading by rank
    when there are too few papers to cluster.
    """
    k = k or DIVERSE_K
    if len(papers) <= k:
        return list(papers)

    if all(p.embedding is not None for p in papers):
        matrix = np.stack([p.embedding for p in papers])
    else:
        matrix = embedder.encode([f"{p.title}. {p.abstract}" for p in papers])
        for p, row in zip(papers, matrix):
            p.embedding = row

    sim = matrix @ matrix.T
    assigned = np.zeros(len(papers), dtype=bool)
    groups: list[list[int]] = []

    for i in range(len(papers)):
        if assigned[i]:
            continue
        members = [j for j in range(i, len(papers)) if not assigned[j] and sim[i, j] >= _threshold()]
        for j in members:
            assigned[j] = True
        groups.append(members)

    groups.sort(key=len, reverse=True)

    representatives = [papers[g[0]] for g in groups[:k]]
    if len(representatives) < k:
        taken = {p.arxiv_id for p in representatives}
        for p in papers:
            if len(representatives) >= k:
                break
            if p.arxiv_id not in taken:
                representatives.append(p)
                taken.add(p.arxiv_id)
    return representatives


def _threshold() -> float:
    from .config import CLUSTER_EPS

    return CLUSTER_EPS


def mmr_diversify(matrix: np.ndarray, k: int, lambda_: float = 0.7) -> list[int]:
    """Maximal Marginal Relevance selection over a relevance-ranked embedding matrix."""
    n = matrix.shape[0]
    k = min(k, n)
    selected = [0]
    candidate = set(range(1, n))
    while len(selected) < k and candidate:
        best_idx, best_score = None, -np.inf
        for c in candidate:
            rel = 1.0 - float(matrix[0] @ matrix[c])
            div = max(float(matrix[s] @ matrix[c]) for s in selected)
            score = lambda_ * (1 - rel) - (1 - lambda_) * div
            if score > best_score:
                best_score, best_idx = score, c
        selected.append(best_idx)
        candidate.remove(best_idx)
    return sorted(selected)
