"""Is the source found because the idea copies its words? BM25 versus Lacuna's reranker.

For every English test idea we rebuild the v2_full pool from the caches exactly as
run_prior_work.py does (cached plan, cached arXiv results, cached OpenAlex results), with
every search path patched so that no request can leave the machine, and check the rebuilt
pool against the stored row (pool size and the 8 shown ids). Then:

* BM25 over the pool (title + abstract; lowercase alphanumeric tokens, stopwords removed),
  queried with the raw idea text: how often is the source rank 1 / in the top 8?
* Lacuna's embedding reranker (pw.rank on the plan's English restatement): the same,
  from the stored row's gold_rank.
* Cosine margin: cos(idea_en, source) - cos(idea_en, best other paper in the pool). The
  best other paper is always among the 8 shown, so only the shown works and the source are
  embedded (about 1000 short texts with the Azure deployment the benchmark uses).

    .venv/bin/python eval/leakage.py            # writes eval/results/leakage.json
    .venv/bin/python eval/leakage.py --no-embed # skip the cosine margin
"""

import argparse
import json
import math
import os
import re
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

os.environ.setdefault("LACUNA_EMBED_BACKEND", "azure")
os.environ.setdefault("LACUNA_ARXIV_CACHE_TTL_DAYS", "36500")  # a cached search is never refetched
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

import run_prior_work as R  # noqa: E402  (sets LACUNA_CORPUS=0 and the cache dir)
from lacuna import arxiv_client  # noqa: E402
from lacuna import prior_work as pw  # noqa: E402

RESULTS = ROOT / "eval" / "results"

# ---------------------------------------------------------------- no network for searches
NET = Counter()  # attempted searches that would have gone to the network


def _no_get(*a, **k):
    NET["requests.get"] += 1
    raise RuntimeError("network disabled in leakage/stability")


def _no_arxiv(self, query, max_results):
    NET["arxiv_live"] += 1
    raise RuntimeError("arXiv disabled (cache only)")


def _no_openalex(query, limit=10):
    NET["openalex_uncached:" + query[:60]] += 1
    return []  # what the original run got from a zero-hit search (never cached)


def block_network():
    import requests
    requests.get = _no_get  # OpenAlex search and openalex_answers both use requests.get
    arxiv_client.ArxivFetcher._search_live = _no_arxiv
    pw.search_openalex = _no_openalex  # cached_openalex falls through to this on a miss
    R.openalex_answers = lambda q: True  # only used for the openalex_blocked flag


def test_items():
    return R.load_items(Namespace(set="ideas", split="test", lang="en", limit=0))


def offline_pool(item):
    """(plan, pool) for v2_full, rebuilt from the caches as run_prior_work.run_item does."""
    plan = R.cached_plan(None, item["text"])  # client unused when the plan is cached
    if plan.get("_made_here"):
        raise RuntimeError("plan not cached for " + item["key"])
    ax = pw.merge(pw.search_arxiv(plan["queries"]))
    oa = pw.merge([p for q in pw.openalex_queries(plan) for p in R.cached_openalex(q, 8)])
    return plan, pw.merge(ax + oa)


def stored_rows(path, cond):
    rows = {}
    for line in Path(path).open():
        r = json.loads(line)
        if r.get("cond") == cond and not (r.get("arxiv_blocked") or r.get("openalex_blocked")):
            rows[r["key"]] = r  # last row wins, as a --redo-blocked rerun appends
    return rows


# ---------------------------------------------------------------- BM25
_EXTRA_STOP = set("""i me my myself ours ourselves your yours yourself yourselves him his himself her
hers herself itself them theirs themselves am have has had having if because until while about
against between through during before after above below up down out off again further once here
there only own same too just don now s t own whether within without across among per""".split())
STOP = pw._STOP | _EXTRA_STOP


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP]


def bm25_scores(query, docs, k1=1.2, b=0.75):
    toks = [tokens(d) for d in docs]
    n = len(toks)
    avg = sum(len(t) for t in toks) / max(n, 1) or 1.0
    df = Counter(w for t in toks for w in set(t))
    idf = {w: math.log((n - c + 0.5) / (c + 0.5) + 1.0) for w, c in df.items()}
    q = tokens(query)
    out = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w in tf:
                f = tf[w]
                s += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
        out.append(s)
    return out


def rank_of(scores, i):
    """1 + number of documents scoring strictly higher (ties favour the source)."""
    return 1 + sum(1 for s in scores if s > scores[i])


def doc_text(p):
    return f"{p.title}. {p.abstract}"


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "leakage.json"))
    args = ap.parse_args()
    block_network()
    rows = stored_rows(RESULTS / "test_en.oa.jsonl", "v2_full")
    items = test_items()
    per = []
    mismatch = []
    for it in items:
        row = rows.get(it["key"])
        plan, pool = offline_pool(it)
        gi = [i for i, p in enumerate(pool) if R.is_gold(p, it["gold"])]
        shown_ids = [s["id"] for s in row["shown"]] if row else None
        rec = {"key": it["key"], "pool": len(pool), "in_pool": bool(gi),
               "rerank_rank": row.get("gold_rank") if row else None}
        if row and (len(pool) != row["pool_size"] or bool(gi) != row["in_pool"]):
            mismatch.append({"key": it["key"], "pool": len(pool), "stored_pool": row["pool_size"]})
        if gi:
            g = gi[0]
            docs = [doc_text(p) for p in pool]
            raw = bm25_scores(it["text"], docs)
            en = bm25_scores(plan["idea_en"], docs)
            rec.update({"bm25_rank": rank_of(raw, g), "bm25_rank_idea_en": rank_of(en, g)})
            if not args.no_embed and row:
                by_id = {p.arxiv_id: p for p in pool}
                shown = [by_id[i] for i in shown_ids if i in by_id]
                cand = shown + ([pool[g]] if pool[g] not in shown else [])
                from lacuna import embedder
                v = embedder.encode([plan["idea_en"]])[0]
                m = embedder.encode([doc_text(p) for p in cand])
                cos = m @ v
                gpos = cand.index(pool[g])
                others = [float(c) for j, c in enumerate(cos) if j != gpos]
                rec["cos_source"] = round(float(cos[gpos]), 4)
                rec["cos_runner_up"] = round(max(others), 4) if others else None
                rec["margin"] = round(float(cos[gpos]) - max(others), 4) if others else None
                # Does the fresh embedding reproduce the stored order of the 8 shown?
                order = sorted(range(len(shown)), key=lambda j: -float(cos[j]))
                rec["order_reproduced"] = order == list(range(len(shown)))
        per.append(rec)

    n = len(per)
    inpool = [r for r in per if r["in_pool"]]

    def cnt(f):
        return sum(1 for r in per if f(r))

    def frac(k, d):
        return {"k": k, "n": d, "rate": round(k / d, 3) if d else None, "wilson95": wilson(k, d)}

    summ = {
        "items": n,
        "source_in_pool": frac(len(inpool), n),
        "bm25_raw_idea": {"rank1": frac(cnt(lambda r: r.get("bm25_rank") == 1), n),
                          "top8": frac(cnt(lambda r: (r.get("bm25_rank") or 99) <= 8), n)},
        "bm25_idea_en": {"rank1": frac(cnt(lambda r: r.get("bm25_rank_idea_en") == 1), n),
                         "top8": frac(cnt(lambda r: (r.get("bm25_rank_idea_en") or 99) <= 8), n)},
        "lacuna_rerank": {"rank1": frac(cnt(lambda r: r.get("rerank_rank") == 1), n),
                          "top8": frac(cnt(lambda r: r.get("rerank_rank") is not None), n)},
        "among_in_pool": {
            "n": len(inpool),
            "bm25_raw_rank1": cnt(lambda r: r.get("bm25_rank") == 1),
            "bm25_raw_top8": cnt(lambda r: (r.get("bm25_rank") or 99) <= 8),
            "rerank_rank1": cnt(lambda r: r.get("rerank_rank") == 1),
            "rerank_top8": cnt(lambda r: r.get("rerank_rank") is not None),
            "both_rank1": cnt(lambda r: r.get("bm25_rank") == 1 and r.get("rerank_rank") == 1),
            "bm25_rank1_only": cnt(lambda r: r.get("bm25_rank") == 1 and r.get("rerank_rank") != 1),
            "rerank_rank1_only": cnt(lambda r: r.get("bm25_rank") != 1 and r.get("rerank_rank") == 1),
        },
        "median_pool": sorted(r["pool"] for r in per)[n // 2],
        "pool_rebuild_mismatches": mismatch,
        "network_attempts": dict(NET),
    }
    margins = [r["margin"] for r in per if r.get("margin") is not None]
    if margins:
        ms = sorted(margins)
        q = lambda f: round(ms[min(len(ms) - 1, int(f * len(ms)))], 4)
        summ["cosine_margin"] = {
            "n": len(ms), "median": q(0.5), "p10": q(0.1), "p25": q(0.25), "p75": q(0.75), "p90": q(0.9),
            "positive": sum(1 for m in ms if m > 0),
            "over_0.05": sum(1 for m in ms if m > 0.05),
            "over_0.10": sum(1 for m in ms if m > 0.10),
            "mean_cos_source": round(sum(r["cos_source"] for r in per if "cos_source" in r) / len(ms), 4),
            "mean_cos_runner_up": round(sum(r["cos_runner_up"] for r in per if "cos_source" in r) / len(ms), 4),
            "shown_order_reproduced": sum(1 for r in per if r.get("order_reproduced")),
        }
    Path(args.out).write_text(json.dumps({"summary": summ, "items": per}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
