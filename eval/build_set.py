"""Sample recent arXiv papers for the prior-work detection benchmark.

Every paper was submitted in Oct-Nov 2026, after the training cutoff of the
language model Lacuna runs on, so a model without retrieval cannot know it.
Usage: .venv/bin/python eval/build_set.py  ->  eval/data/papers.jsonl
"""
import json
import random
import re
import time
from pathlib import Path

import arxiv

CATS = ["cs.CL", "cs.LG", "cs.CV", "cs.RO", "cs.CR", "q-bio.BM", "cond-mat.mtrl-sci",
        "astro-ph.GA", "physics.flu-dyn", "econ.EM", "stat.ME", "eess.AS"]
PER_CAT = 10
WINDOW = "[202610010000 TO 202611302359]"
SKIP = re.compile(r"\b(survey|review|tutorial|proceedings|workshop|erratum|corrigendum|position paper|challenge report)\b", re.I)
OUT = Path(__file__).parent / "data" / "papers.jsonl"


def main():
    rng = random.Random(2027)
    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
    rows = []
    for cat in CATS:
        search = arxiv.Search(query=f"cat:{cat} AND submittedDate:{WINDOW}", max_results=200,
                              sort_by=arxiv.SortCriterion.SubmittedDate)
        pool = []
        for r in client.results(search):
            if r.primary_category != cat:
                continue
            title = " ".join(r.title.split())
            abstract = " ".join(r.summary.split())
            if SKIP.search(title) or SKIP.search(abstract[:200]) or len(abstract) < 600:
                continue
            pool.append({"arxiv_id": r.get_short_id().split("v")[0], "title": title, "abstract": abstract,
                         "category": cat, "published": r.published.isoformat()[:10]})
        picks = rng.sample(pool, min(PER_CAT, len(pool)))
        for i, p in enumerate(picks):
            p["split"] = "dev" if i < 2 else "test"
        rows.extend(picks)
        print(cat, len(pool), "eligible,", len(picks), "picked", flush=True)
        time.sleep(3)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "papers ->", OUT)


if __name__ == "__main__":
    main()
