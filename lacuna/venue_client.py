"""Fail-open retrieval of peer-reviewed venue metadata.

OpenAlex provides broad scholarly coverage and OpenReview adds public conference
submissions.  Both are enrichment only: a provider outage never displaces the
arXiv-first path, and both share the existing on-disk cache.
"""
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .arxiv_client import Paper
from .config import ARXIV_CACHE_DIR, OPENALEX_API_KEY, VENUE_CACHE_TTL_DAYS, VENUE_MAX_RESULTS, VENUE_RETRIEVAL, VENUE_TIMEOUT_S

_MAJOR = ("neurips", "iclr", "icml", "aaai", "acl", "emnlp", "cvpr", "eccv", "iccv", "kdd", "www", "nature", "science")
# These are public, stable OpenReview submission invitations.  Keeping this
# bounded makes venue enrichment predictable; OpenReview failures are isolated
# per conference below.
_OPENREVIEW_INVITATIONS = (
    ("NeurIPS", 2024, "NeurIPS.cc/2024/Conference/-/Submission"),
    ("ICLR", 2024, "ICLR.cc/2024/Conference/-/Submission"),
    ("ICML", 2024, "ICML.cc/2024/Conference/-/Submission"),
    ("ACL", 2024, "aclweb.org/ACL/2024/Conference/-/Submission"),
)


def _path(query: str) -> Path:
    key = hashlib.sha1(("venue|" + query.lower().strip()).encode()).hexdigest()[:20]
    return ARXIV_CACHE_DIR / ("venue-" + key + ".json")


def _decode(rows: list[dict]) -> list[Paper]:
    result = []
    for d in rows:
        try:
            p = Paper(d["arxiv_id"], d["title"], d.get("abstract", ""), d.get("authors", []), d.get("url", ""))
            p.source, p.venue = d.get("source", "venue"), d.get("venue", "")
            p.year, p.citations = d.get("year"), int(d.get("citations") or 0)
            p.doi = d.get("doi", "")
            result.append(p)
        except (KeyError, TypeError, ValueError):
            continue
    return result


def _cache(query: str) -> tuple[list[Paper], bool] | None:
    try:
        raw = json.loads(_path(query).read_text())
        papers = _deduplicate(_decode(raw.get("papers", [])))
        return papers, time.time() - raw.get("at", 0) < VENUE_CACHE_TTL_DAYS * 86400
    except (OSError, ValueError, TypeError):
        return None


def _save(query: str, papers: list[Paper]) -> None:
    try:
        ARXIV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        for p in papers:
            row = p.to_dict()
            row.update(
                source=getattr(p, "source", "venue"), venue=getattr(p, "venue", ""),
                year=getattr(p, "year", None), citations=getattr(p, "citations", 0),
                doi=getattr(p, "doi", ""),
            )
            rows.append(row)
        _path(query).write_text(json.dumps({"at": time.time(), "papers": rows}))
    except OSError:
        pass


def _text(value) -> str:
    """Read OpenReview v1 scalars and v2 ``{'value': ...}`` fields."""
    if isinstance(value, dict):
        value = value.get("value", "")
    return value.strip() if isinstance(value, str) else ""


def _authors(value) -> list[str]:
    if isinstance(value, dict):
        value = value.get("value", [])
    if not isinstance(value, list):
        return []
    return [_text(author) for author in value if _text(author)][:20]


def _openalex(query: str, limit: int) -> list[Paper]:
    r = requests.get(
        "https://api.openalex.org/works",
        params={"search": query, "per-page": limit, "select": "id,title,publication_year,authorships,primary_location,abstract_inverted_index,cited_by_count,doi",
                **({"api_key": OPENALEX_API_KEY} if OPENALEX_API_KEY else {})},
        timeout=VENUE_TIMEOUT_S,
        headers={"User-Agent": "Lacuna research ideation (mailto:research@example.invalid)"},
    )
    r.raise_for_status()
    out = []
    for w in r.json().get("results", []):
        loc = w.get("primary_location") or {}
        source = (loc.get("source") or {}).get("display_name") or ""
        inv = w.get("abstract_inverted_index") or {}
        words = [None] * (max((i for v in inv.values() for i in v), default=-1) + 1)
        for word, positions in inv.items():
            for i in positions:
                if isinstance(i, int) and 0 <= i < len(words):
                    words[i] = word
        title = _text(w.get("title"))
        if not title:
            continue
        doi = _text(w.get("doi"))
        p = Paper(
            "openalex:" + (w.get("id") or title), title,
            " ".join(x for x in words if x)[:2500] or "Peer-reviewed metadata record; abstract unavailable.",
            [_text(a.get("author", {}).get("display_name")) for a in w.get("authorships", [])[:20] if _text(a.get("author", {}).get("display_name"))],
            doi or w.get("id") or "",
        )
        p.source, p.venue, p.year, p.citations, p.doi = "openalex", source, w.get("publication_year"), w.get("cited_by_count", 0), doi
        out.append(p)
    return out


def _openreview_invitation(venue: str, year: int, invitation: str, query: str, limit: int) -> list[Paper]:
    """Fetch one public conference group; malformed notes are skipped."""
    r = requests.get(
        "https://api.openreview.net/notes",
        params={"invitation": invitation, "limit": limit}, timeout=VENUE_TIMEOUT_S,
        headers={"User-Agent": "Lacuna research ideation"},
    )
    r.raise_for_status()
    tokens = {token.lower() for token in re.findall(r"[A-Za-z0-9_-]+", query) if len(token) > 3}
    out = []
    for note in r.json().get("notes", []):
        content = note.get("content") or {}
        title, abstract = _text(content.get("title")), _text(content.get("abstract"))
        note_id = _text(note.get("id"))
        if not title or not note_id:
            continue
        note_venue = _text(content.get("venue")) or _text(content.get("venueid")) or venue
        note_year = next((int(match) for match in re.findall(r"(?:19|20)\d{2}", note_venue + " " + invitation) if 1900 <= int(match) <= 2100), year)
        doi = _text(content.get("doi"))
        p = Paper(
            "openreview:" + note_id, title, abstract or "OpenReview submission; abstract unavailable.",
            _authors(content.get("authors")), "https://openreview.net/forum?id=" + note_id,
        )
        p.source, p.venue, p.year, p.citations, p.doi = "openreview", note_venue, note_year, 0, doi
        p._query_score = sum(token in (title + " " + abstract).lower() for token in tokens)
        out.append(p)
    return out


def _openreview(query: str, limit: int) -> list[Paper]:
    # Conference requests run together, so one unavailable group does not make
    # OpenReview consume four sequential timeout windows.
    out = []
    with ThreadPoolExecutor(max_workers=len(_OPENREVIEW_INVITATIONS)) as pool:
        futures = [pool.submit(_openreview_invitation, venue, year, invitation, query, limit) for venue, year, invitation in _OPENREVIEW_INVITATIONS]
        for future in as_completed(futures):
            try:
                out.extend(future.result())
            except (requests.RequestException, ValueError, KeyError, TypeError):
                pass
    return sorted(out, key=lambda p: getattr(p, "_query_score", 0), reverse=True)[:limit]


def _normal_title(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (title or "").lower()))


def _normal_doi(paper: Paper) -> str:
    doi = getattr(paper, "doi", "") or ""
    if not doi and "doi.org/" in (getattr(paper, "url", "") or "").lower():
        doi = getattr(paper, "url", "")
    return re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", doi.lower()).strip().rstrip("/.")


def _deduplicate(papers: list[Paper]) -> list[Paper]:
    """Merge repeated provider IDs, DOIs, or normalized titles deterministically."""
    seen_ids, seen_dois, seen_titles, unique = set(), set(), set(), []
    for paper in papers:
        provider_id = (getattr(paper, "arxiv_id", "") or "").lower()
        doi, title = _normal_doi(paper), _normal_title(getattr(paper, "title", ""))
        if provider_id in seen_ids or (doi and doi in seen_dois) or (title and title in seen_titles):
            continue
        if provider_id:
            seen_ids.add(provider_id)
        if doi:
            seen_dois.add(doi)
        if title:
            seen_titles.add(title)
        unique.append(paper)
    return unique


def search(query: str, max_results: int | None = None) -> list[Paper]:
    """Return cached venue papers; a network failure serves stale cache or []."""
    if not VENUE_RETRIEVAL:
        return []
    cached = _cache(query)
    if cached and cached[1]:
        return cached[0]
    try:
        limit = min(max_results or VENUE_MAX_RESULTS, 25)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = (pool.submit(_openalex, query, limit), pool.submit(_openreview, query, min(limit, 12)))
            papers = []
            for future in futures:
                try:
                    papers.extend(future.result())
                except (requests.RequestException, ValueError, KeyError, TypeError):
                    pass
        papers = _deduplicate(papers)
        papers.sort(key=lambda p: (any(v in getattr(p, "venue", "").lower() for v in _MAJOR), getattr(p, "citations", 0)), reverse=True)
        papers = papers[:limit]
        if papers:
            _save(query, papers)
        return papers or (cached[0] if cached else [])
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return cached[0] if cached else []
