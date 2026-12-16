"""Prior-work search and overlap verdict for the novelty check (deep dive).

The deployed deep dive searched arXiv alone with five LLM-written queries. Two
problems showed up when we measured it (eval/README.md):

* arXiv's API ranks by plain term matching, so a query full of function words
  ("a model that learns to ...") drifts to unrelated papers, and a question
  written in Chinese or Hindi matches nothing at all.
* arXiv holds only preprints; work published straight to a journal or
  conference is invisible to it.

This module writes the queries in English whatever language the idea is in,
strips function words before they reach arXiv, adds OpenAlex (a free index of
about 250M works with relevance search that handles full sentences), reranks
the merged pool by embedding similarity, and asks the model for an explicit
overlap label: already_published, partial, or none_found.
"""

from __future__ import annotations

import difflib
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from . import embedder
from .arxiv_client import ArxivFetcher, Paper
from .config import OPENALEX_API_KEY, OPENALEX_QUERIES
from .llm import LLMClient, english_only

OVERLAP_LABELS = ("already_published", "partial", "none_found")

_STOP = set(
    """a an the of for to in on at by with from into onto over under via using use used uses
    and or but nor not no is are was were be been being this that these those it its their our
    we you they he she can could should would will may might must do does did done how what
    which who whom whose when where why than then so such as also both each either any all
    more most less least very new novel approach method methods based towards toward study""".split()
)

_OPENALEX = "https://api.openalex.org/works"
_UA = {"User-Agent": "Lacuna research ideation (+https://lacuna.exealabs.org)"}


# Planner prompt versions, compared on the 24 development ideas only (eval/tune_arxiv.py).
# v1 asked for 3-6 word queries and v2 for 6-12; both were too generic for arXiv's
# term-matching ranker, and the previous check's unbounded keyword strings found more
# sources. v3 keeps that prompt's long queries, in English, and sends them verbatim.
PLAN_VERSION = "3"
QUERY_RULES_V1 = (
    "2. queries: 5 English keyword queries of 3 to 6 words each, no boolean operators, no "
    "filler words: one for the exact concept; two for the individual components or "
    "technique pairings; one phrased the way an EXISTING paper applying the idea's core "
    "technique to its problem would title itself; one for an analogous technique from an "
    "adjacent field.\n\n"
)
QUERY_RULES_V2 = (
    "2. queries: 5 English keyword strings of 6 to 12 words each, no boolean operators. Keep "
    "the idea's most distinctive technical terms, the words a paper doing exactly this would "
    "use: one for the exact concept; two for the individual components or technique pairings; "
    "one phrased the way an EXISTING paper applying the idea's core technique to its problem "
    "would title itself; one for an analogous technique from an adjacent field.\n\n"
)


QUERY_RULES_V3 = (
    "2. queries: 5 English arXiv search queries: one for the exact concept, two for the "
    "individual components or technique pairings, one phrased the way an EXISTING paper already "
    "applying the idea's core technique to its problem domain would title itself (this is the "
    "query most likely to expose prior art), and one analogous-technique query from an adjacent "
    "field. Queries are keyword strings with the idea's specific technical terms, no boolean "
    "operators.\n\n"
)
RULES = {"1": QUERY_RULES_V1, "2": QUERY_RULES_V2, "3": QUERY_RULES_V3}


def english_queries(client: LLMClient, idea_text: str) -> dict:
    """One call: an English restatement of the idea plus five keyword queries.

    The restatement is what OpenAlex and the embedding reranker see, so an idea
    typed in any language is matched against English literature.
    """
    system = (
        "You turn research ideas into literature-search queries. The idea may be written "
        "in any language; everything you return must be in English. Respond as strict JSON."
    )
    user = (
        f"Idea: \"{idea_text}\"\n\n"
        "1. idea_en: restate the idea in one plain English sentence (problem + core approach), "
        "keeping its technical terms.\n"
        + RULES[PLAN_VERSION] +
        'Return JSON: {"idea_en": "...", "queries": ["...", "...", "...", "...", "..."]}'
    )
    with english_only():
        out = client.chat_json(system, user, temperature=0.4, required_keys=["idea_en", "queries"])
    queries = [q.strip() for q in out.get("queries", []) if isinstance(q, str) and q.strip()][:5]
    return {"idea_en": str(out.get("idea_en") or idea_text).strip(), "queries": queries}


def keyword_query(query: str, max_terms: int = 12) -> str:
    """Strip function words so arXiv's term matching ranks on content words."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", query)
    kept = [w for w in words if w.lower() not in _STOP]
    return " ".join(kept[:max_terms]) or query


def arxiv_query(query: str) -> str:
    """v1/v2 queries lose ranking signal to function words; v3 strings go as written."""
    return query if PLAN_VERSION == "3" else keyword_query(query, 8 if PLAN_VERSION == "1" else 12)


def search_arxiv(queries: list[str], per_query: int = 8) -> list[Paper]:
    fetcher = ArxivFetcher()
    out: list[Paper] = []
    for q in queries:  # arXiv is paced by a global lock; threads would only queue
        try:
            for p in fetcher.search(arxiv_query(q), max_results=per_query):
                p.source = "arxiv"
                out.append(p)
        except Exception:
            continue
    return out


def _arxiv_id_from(ids: dict, doi: str) -> str | None:
    for value in (doi or "", (ids or {}).get("doi") or ""):
        m = re.search(r"10\.48550/arxiv\.([0-9]{4}\.[0-9]{4,5})", value, re.I)
        if m:
            return m.group(1)
    return None


def _abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    n = max((i for v in inv.values() for i in v if isinstance(i, int)), default=-1) + 1
    words = [""] * n
    for word, positions in inv.items():
        for i in positions:
            if isinstance(i, int) and 0 <= i < n:
                words[i] = word
    return " ".join(w for w in words if w)


def search_openalex(query: str, limit: int = 10) -> list[Paper]:
    """OpenAlex relevance search. Accepts full sentences; best-effort (never raises)."""
    params = {
        "search": query[:400],
        "per-page": limit,
        "select": "id,ids,doi,title,publication_year,abstract_inverted_index,primary_location",
    }
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    for attempt in range(3):
        try:
            r = requests.get(_OPENALEX, params=params, headers=_UA, timeout=15)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        except Exception:
            if attempt == 2:
                return []
            time.sleep(1.0)
    else:
        return []
    out = []
    for w in r.json().get("results", []):
        title = " ".join(str(w.get("title") or "").split())
        if not title:
            continue
        arxiv_id = _arxiv_id_from(w.get("ids") or {}, w.get("doi") or "")
        loc = w.get("primary_location") or {}
        venue = (loc.get("source") or {}).get("display_name") or ""
        url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (w.get("doi") or w.get("id") or "")
        p = Paper(arxiv_id or "openalex:" + str(w.get("id", "")).rsplit("/", 1)[-1], title,
                  _abstract(w.get("abstract_inverted_index"))[:2500], [], url)
        p.source, p.venue, p.year = "openalex", venue, w.get("publication_year")
        out.append(p)
    return out


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def merge(papers: list[Paper]) -> list[Paper]:
    """Deduplicate by arXiv id, then by normalized title; the first record wins."""
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    out = []
    for p in papers:
        pid = p.arxiv_id.split("v")[0] if not p.arxiv_id.startswith("openalex:") else p.arxiv_id
        nt = _norm_title(p.title)
        if pid in seen_ids or nt in seen_titles:
            continue
        seen_ids.add(pid)
        seen_titles.add(nt)
        out.append(p)
    return out


def openalex_queries(plan: dict) -> list[str]:
    """The OpenAlex searches for a plan: its first OPENALEX_QUERIES keyword queries."""
    return list(plan["queries"])[:OPENALEX_QUERIES] or [plan["idea_en"]]


def gather(
    client: LLMClient,
    idea_text: str,
    sources: tuple[str, ...] = ("arxiv", "openalex"),
    plan: dict | None = None,
) -> dict:
    """Queries -> arXiv + OpenAlex -> merged pool. `plan` reuses earlier queries."""
    plan = plan or english_queries(client, idea_text)
    queries = plan["queries"]
    found: list[Paper] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = []
        if "openalex" in sources:
            oa_queries = openalex_queries(plan)
            futs.append(pool.submit(lambda: [p for q in oa_queries for p in search_openalex(q, 8)]))
        if "arxiv" in sources:
            futs.append(pool.submit(search_arxiv, queries))
        for f in futs:
            found.extend(f.result())
    return {**plan, "pool": merge(found)}


def rank(text: str, pool: list[Paper], k: int = 8) -> list[Paper]:
    if not pool:
        return []
    target = embedder.encode([text])[0]
    matrix = embedder.encode([f"{p.title}. {p.abstract}" for p in pool])
    order = np.argsort(matrix @ target)[::-1]
    return [pool[int(i)] for i in order[:k]]


def assess(
    client: LLMClient,
    idea_text: str,
    candidates: list[Paper],
    source_paper: Paper | None = None,
) -> dict:
    """The novelty verdict, with an explicit overlap label the UI can act on."""
    listing = "\n".join(
        f"[{i + 1}]{' (SOURCE PAPER)' if source_paper and i == 0 else ''} {p.title}"
        f"{' (' + str(getattr(p, 'venue', '')) + ')' if getattr(p, 'venue', '') else ''}\n"
        f"Abstract: {(p.abstract or 'not available')[:700]}"
        for i, p in enumerate(candidates)
    )
    source_note = ""
    if source_paper:
        source_note = (
            "\n\nThis idea was generated FROM candidate [1], its source paper, so [1] is expected "
            "to be close. Judge overlap against the OTHER candidates: label already_published only "
            "if another work already does what the idea adds beyond [1]. Classify contribution_type "
            "as replication, extension, or new-direction relative to [1]."
        )
    system = (
        "You perform rigorous prior-art assessments for student research ideas. The idea may be "
        "written in any language; write your verdict in the same language as the idea. Only "
        "reference works from the numbered list. The list is a small sample of the literature: "
        "absence of a match is weak evidence of novelty. Respond as strict JSON."
    )
    user = (
        f"Research idea under assessment: \"{idea_text}\"\n\n"
        f"Retrieved candidate prior work:\n{listing or '(nothing retrieved)'}\n\n"
        "First decide overlap:\n"
        "- already_published: a listed work already does the idea's core, meaning the same problem "
        "AND the same core approach. A different dataset, scale or minor variation still counts.\n"
        "- partial: a listed work shares the problem or the core approach but not both, or does a "
        "clearly weaker version.\n"
        "- none_found: no listed work comes close.\n"
        "Give match_index, the number of the single closest work, for already_published or partial "
        "(null for none_found).\n"
        "Then for each genuinely close work give similar_because / different_because, and give "
        "confidence (EXACTLY one of Low, Medium, Medium-High, High: how confident you are that the "
        "idea is novel), main_risk, verdict (2 sentences max), contribution_type.\n"
        "If the idea applies a well-established technique to a well-studied problem, assume similar "
        "work likely exists even if not listed: cap confidence at Medium and name the likely overlap "
        "in main_risk. If a candidate is a benchmark or dataset paper, check whether it already "
        "provides the setup the idea claims as its gap; if so, narrow the gap and lower confidence."
        f"{source_note}\n\n"
        'Return JSON: {"overlap": "partial", "match_index": 2, "closest_works": [{"index": 2, '
        '"similar_because": "...", "different_because": "..."}], "confidence": "Medium", '
        '"main_risk": "...", "verdict": "...", "contribution_type": "extension"}'
    )
    out = client.chat_json(system, user, temperature=0.3,
                           required_keys=["overlap", "confidence", "verdict"])
    overlap = str(out.get("overlap") or "").strip().lower().replace(" ", "_")
    if overlap not in OVERLAP_LABELS:
        overlap = "partial" if "partial" in overlap else ("already_published" if "already" in overlap else "none_found")
    idx = out.get("match_index")
    idx = idx if isinstance(idx, int) and 1 <= idx <= len(candidates) else None
    if overlap == "none_found":
        idx = None
    return {"raw": out, "overlap": overlap, "match_index": idx}


def title_match(a: str, b: str, threshold: float = 0.9) -> bool:
    na, nb = _norm_title(a), _norm_title(b)
    return bool(na and nb) and (na == nb or difflib.SequenceMatcher(None, na, nb).ratio() >= threshold)
