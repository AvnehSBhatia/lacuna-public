"""Sample recent journal and conference papers that have no arXiv version.

The main benchmark's sources are all arXiv preprints, which favors arXiv search by
construction. This set asks whether the check finds work that only exists in a
journal or a conference: published 1 Oct - 30 Nov 2026 (after the model's release),
English, with an abstract, no arXiv location in OpenAlex, and no arXiv paper with
the same title. Three papers from each of twelve fields.

Needs LACUNA_OPENALEX_KEY (one list query of about 600 records, $0.0001 per call).
Usage: .venv/bin/python eval/build_venue_set.py  ->  eval/data/venue_papers.jsonl
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lacuna import prior_work as pw  # noqa: E402
from lacuna.arxiv_client import ArxivFetcher  # noqa: E402
from lacuna.config import OPENALEX_API_KEY  # noqa: E402

OUT = Path(__file__).parent / "data" / "venue_papers.jsonl"
ARXIV_SOURCE = "S4306400194"  # OpenAlex source id of arXiv
FIELDS = ["Computer Science", "Engineering", "Medicine", "Materials Science", "Physics and Astronomy",
          "Chemistry", "Environmental Science", "Biochemistry, Genetics and Molecular Biology",
          "Earth and Planetary Sciences", "Economics, Econometrics and Finance", "Psychology",
          "Agricultural and Biological Sciences"]
PER_FIELD = 3


def abstract_text(inv):
    if not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


def fetch(page, seed):
    params = {
        "filter": ",".join([
            "from_publication_date:2026-10-01", "to_publication_date:2026-11-30", "has_abstract:true",
            "type:article", "language:en", "primary_location.source.type:journal|conference",
            f"locations.source.id:!{ARXIV_SOURCE}",
        ]),
        "sample": 200, "seed": seed, "per_page": 200, "page": page,
        "select": "id,title,publication_date,primary_location,doi,abstract_inverted_index,primary_topic,locations",
    }
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    r = requests.get("https://api.openalex.org/works", params=params, timeout=60,
                     headers={"User-Agent": "Lacuna benchmark builder"})
    r.raise_for_status()
    return r.json()["results"]


def main():
    if not OPENALEX_API_KEY:
        sys.exit("Set LACUNA_OPENALEX_KEY in .env first.")
    rng = random.Random(2027)
    pool = []
    for seed in (2027, 2028, 2029):
        pool += fetch(1, seed)
    by_field = defaultdict(list)
    seen = set()
    for w in pool:
        if w["id"] in seen or not w.get("title"):
            continue
        seen.add(w["id"])
        if any("arxiv" in json.dumps(loc).lower() for loc in w.get("locations") or []):
            continue
        abstract = abstract_text(w.get("abstract_inverted_index"))
        if len(abstract) < 600 or len(w["title"]) < 25:
            continue
        field = ((w.get("primary_topic") or {}).get("field") or {}).get("display_name", "")
        if field in FIELDS:
            src = (w.get("primary_location") or {}).get("source") or {}
            by_field[field].append({
                "openalex_id": w["id"].rsplit("/", 1)[-1], "title": w["title"].strip(), "abstract": abstract,
                "venue": src.get("display_name", ""), "venue_type": src.get("type", ""),
                "date": w["publication_date"], "doi": w.get("doi"), "field": field,
            })
    fetcher = ArxivFetcher()
    rows = []
    for field in FIELDS:
        cands = by_field[field][:]
        rng.shuffle(cands)
        kept = 0
        for c in cands:
            if kept == PER_FIELD:
                break
            # Drop papers that also exist on arXiv under the same title.
            hits = fetcher.search(f'ti:"{pw.keyword_query(c["title"], 10)}"', max_results=5)
            if any(pw.title_match(h.title, c["title"]) for h in hits):
                print("on arXiv, skipped:", c["title"][:70])
                continue
            rows.append(c)
            kept += 1
        print(f"{field}: {kept} of {len(cands)} candidates")
        time.sleep(0.5)
    # Development split: one paper per field in the first four fields; the rest is test.
    first_of_field = set()
    for r in rows:
        dev = FIELDS.index(r["field"]) < 4 and r["field"] not in first_of_field
        first_of_field.add(r["field"])
        r["split"] = "dev" if dev else "test"
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} papers -> {OUT}")


if __name__ == "__main__":
    main()
