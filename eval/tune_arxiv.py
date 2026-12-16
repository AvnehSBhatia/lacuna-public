"""Dev-only tuning of the arXiv half of the prior-work check.

Compares query forms on one question: is the source paper in the arXiv pool?
Uses the cached query plans from run_prior_work.py, so every variant searches the
same five queries per idea. Test items are never touched.

Usage: .venv/bin/python eval/tune_arxiv.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LACUNA_ARXIV_CACHE_DIR", str(ROOT / "eval" / "cache"))

from lacuna import prior_work as pw  # noqa: E402
from lacuna.arxiv_client import ArxivFetcher  # noqa: E402

sys.path.insert(0, str(ROOT / "eval"))
from run_prior_work import _CACHE, _ckey, is_gold  # noqa: E402

DATA = ROOT / "eval" / "data"
papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").open()}
ideas = [json.loads(l) for l in (DATA / "ideas.jsonl").open()]
dev = [r for r in ideas if papers[r["arxiv_id"]]["split"] == "dev"]

VARIANTS = {
    "stripped_8": (True, 8),
    "verbatim_8": (False, 8),
    "stripped_20": (True, 20),
    "verbatim_20": (False, 20),
}
import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--plan-version", default="1", help="planner prompt version (prior_work.PLAN_VERSION)")
ap.add_argument("--variants", default=",".join(VARIANTS))
args = ap.parse_args()
pw.PLAN_VERSION = args.plan_version
VARIANTS = {k: v for k, v in VARIANTS.items() if k in args.variants.split(",")}
from run_prior_work import cached_plan  # noqa: E402
from lacuna.llm import LLMClient  # noqa: E402

client = LLMClient()
fetcher = ArxivFetcher()
hits = {v: 0 for v in VARIANTS}
sizes = {v: 0 for v in VARIANTS}
for r in dev:
    plan = cached_plan(client, r["idea_en"])  # cached per prompt version
    gold = papers[r["arxiv_id"]]
    row = []
    for name, (strip, per) in VARIANTS.items():
        pool = []
        for q in plan["queries"]:
            try:
                pool += fetcher.search(pw.keyword_query(q, 8 if args.plan_version == "1" else 40) if strip else q,
                                       max_results=per)
            except Exception as e:
                print("  search failed:", type(e).__name__, e)
        pool = pw.merge(pool)
        hit = any(is_gold(p, gold) for p in pool)
        hits[name] += hit
        sizes[name] += len(pool)
        row.append(f"{name}={'Y' if hit else '.'}({len(pool)})")
    print(r["arxiv_id"], " ".join(row), flush=True)
n = len(dev)
print("\nvariant        found      mean pool")
for v in VARIANTS:
    print(f"{v:<14} {hits[v]:>2}/{n}    {sizes[v] / n:5.1f}")
