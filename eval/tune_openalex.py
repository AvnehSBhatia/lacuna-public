"""How many OpenAlex searches does a check need? Development ideas only, offline.

Replays the cached plans and cached OpenAlex/arXiv results of the 24 dev ideas (filled by
the dev run of run_prior_work.py), so it spends no OpenAlex budget. For each subset of the
six OpenAlex searches (the English sentence plus five queries) it reports how often the
source paper is in the OpenAlex pool and how often it is among the 8 works shown after the
arXiv and OpenAlex pools are merged and reranked, as Lacuna does.

Usage: LACUNA_EMBED_BACKEND=azure .venv/bin/python eval/tune_openalex.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from run_prior_work import K, _CACHE, _ckey, cached_plan, is_gold  # noqa: E402

from lacuna import prior_work as pw  # noqa: E402
from lacuna.llm import LLMClient  # noqa: E402

SUBSETS = {
    "all six": ["s", 0, 1, 2, 3, 4],
    "sentence only": ["s"],
    "sentence + exact": ["s", 0],
    "sentence + exact + title": ["s", 0, 3],
    "sentence + exact + parts + title": ["s", 0, 1, 2, 3],
    "five queries, no sentence": [0, 1, 2, 3, 4],
    "first query": [0],
    "first two queries": [0, 1],
    "first three queries": [0, 1, 2],
    "first four queries": [0, 1, 2, 3],
}


def cached_only(query, limit=8):
    """OpenAlex results from the cache, or None if absent. Empty searches are never
    cached, so absent means either empty or never run; the dev run has run them all."""
    from lacuna.arxiv_client import Paper
    f = _CACHE / "openalex" / (_ckey("oa", query, str(limit)) + ".json")
    if not f.exists():
        return None
    out = []
    for d in json.loads(f.read_text()):
        p = Paper(d["arxiv_id"], d["title"], d["abstract"], d["authors"], d["url"])
        p.source, p.venue, p.year, p.citations = d["source"], d["venue"], d["year"], d["citations"]
        out.append(p)
    return out


def main():
    data = ROOT / "eval" / "data"
    papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (data / "papers.jsonl").open()}
    dev = [json.loads(l) for l in (data / "ideas.jsonl").open()]
    dev = [r for r in dev if papers[r["arxiv_id"]]["split"] == "dev"]
    client = LLMClient()
    tally = {name: {"oa": 0, "shown": 0, "searches": len(sub)} for name, sub in SUBSETS.items()}
    n = 0
    missing_total = [0]
    for r in dev:
        gold = {"arxiv_id": r["arxiv_id"], "title": papers[r["arxiv_id"]]["title"]}
        plan = cached_plan(client, r["idea_en"])
        texts = {"s": plan["idea_en"], **{i: q for i, q in enumerate(plan["queries"])}}
        results = {k: cached_only(t) for k, t in texts.items()}
        empty = [k for k, v in results.items() if v is None]
        if len(empty) == len(results):
            print("no OpenAlex results cached:", r["arxiv_id"])
            continue
        missing_total[0] += len(empty)
        results = {k: (v or []) for k, v in results.items()}
        ax = pw.merge(pw.search_arxiv(plan["queries"]))  # served from the arXiv cache
        n += 1
        for name, sub in SUBSETS.items():
            oa = pw.merge([p for k in sub if k in results for p in results[k]])
            shown = pw.rank(plan["idea_en"], pw.merge(ax + oa), k=K)
            tally[name]["oa"] += any(is_gold(p, gold) for p in oa)
            tally[name]["shown"] += any(is_gold(p, gold) for p in shown)
    print(f"\n{n} dev ideas; {missing_total[0]} of their {6 * n} OpenAlex searches returned nothing")
    print(f"{'OpenAlex searches':<34} {'n':>2}  {'source in OpenAlex pool':>24}  {'source shown (merged)':>22}")
    for name, t in tally.items():
        print(f"{name:<34} {t['searches']:>2}  {t['oa']:>17} of {n:<4}  {t['shown']:>15} of {n}")


if __name__ == "__main__":
    main()
