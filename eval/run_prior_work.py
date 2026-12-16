"""Prior-work detection benchmark: can the novelty check find the paper that already did an idea?

Items are ideas rewritten from arXiv papers submitted in Oct-Nov 2026 (eval/data/ideas.jsonl).
For each item and each retrieval condition we record whether the source paper was retrieved,
where it ranked among the works shown to the user, and the overlap label the verdict gave.

Conditions
  llm_only     the model alone, asked to name a paper that already does the idea
  arxiv_naive  the idea text pasted into arXiv search, top 8 as arXiv ranks them
  deployed     the deep dive as deployed before this work: 5 LLM queries on arXiv, embedding rerank
  v2_arxiv     new English queries, function words stripped, arXiv only, rerank
  v2_openalex  new English restatement + queries on OpenAlex only, rerank
  v2_full      v2_arxiv and v2_openalex merged, rerank (the new deep dive)
All retrieval conditions show the top 8 works to the same verdict prompt (prior_work.assess).

Usage:
  .venv/bin/python eval/run_prior_work.py --set ideas --split dev --lang en --out eval/results/dev_en.jsonl
  .venv/bin/python eval/run_prior_work.py --set ideas --split test --lang xx --out eval/results/test_xx.jsonl
  .venv/bin/python eval/run_prior_work.py --set controls --out eval/results/controls.jsonl
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LACUNA_EMBED_BACKEND", "azure")
os.environ.setdefault("LACUNA_CORPUS", "0")
os.environ.setdefault("LACUNA_ARXIV_CACHE_DIR", str(ROOT / "eval" / "cache"))
sys.path.insert(0, str(ROOT))

from lacuna import prior_work as pw  # noqa: E402
from lacuna import arxiv_client, stages  # noqa: E402
from lacuna.arxiv_client import ArxivFetcher  # noqa: E402
from lacuna.llm import LLMClient  # noqa: E402

DATA = ROOT / "eval" / "data"
ARXIV_CONDS = {"arxiv_naive", "deployed", "v2_arxiv", "v2_full"}
ALL_CONDS = ["llm_only", "arxiv_naive", "openalex_naive", "deployed", "v2_arxiv", "v2_openalex", "v2_full"]
K = 8

_lock = threading.Lock()
_tokens = {"in": 0, "out": 0}


def _usage(tin, tout):
    with _lock:
        _tokens["in"] += tin
        _tokens["out"] += tout


# Plans and OpenAlex results are cached per idea / per query, so conditions run on
# different days (e.g. after an arXiv block lifts) share one query plan and one
# OpenAlex pool, and a rerun reproduces the same inputs.
_CACHE = ROOT / "eval" / "cache"


def _ckey(*parts):
    import hashlib
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:20]


def cached_plan(client, idea):
    # Keyed by the planner's prompt version, so a prompt change never reuses old plans.
    version = getattr(pw, "PLAN_VERSION", "1")
    key = _ckey("plan", idea) if version == "1" else _ckey("plan", version, idea)
    f = _CACHE / "plans" / (key + ".json")
    if f.exists():
        return json.loads(f.read_text())
    before = dict(getattr(client, "_used", {"in": 0, "out": 0}))
    plan = pw.english_queries(client, idea)
    used = getattr(client, "_used", None)
    if used is not None:  # the plan's own token cost, kept with the cached plan
        plan["usage"] = {"in": used["in"] - before["in"], "out": used["out"] - before["out"]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan, ensure_ascii=False))
    return {**plan, "_made_here": True}


def openalex_answers(query):
    """True when OpenAlex answers this search with HTTP 200 (even with zero hits)."""
    import requests
    from lacuna.config import OPENALEX_API_KEY
    params = {"search": query[:400], "per-page": 1, "select": "id"}
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    try:
        return requests.get("https://api.openalex.org/works", params=params, timeout=15).status_code == 200
    except Exception:
        return False


def cached_openalex(query, limit=8):
    from lacuna.arxiv_client import Paper
    f = _CACHE / "openalex" / (_ckey("oa", query, str(limit)) + ".json")
    if f.exists():
        out = []
        for d in json.loads(f.read_text()):
            p = Paper(d["arxiv_id"], d["title"], d["abstract"], d["authors"], d["url"])
            p.source, p.venue, p.year, p.citations = d["source"], d["venue"], d["year"], d["citations"]
            out.append(p)
        return out
    papers = pw.search_openalex(query, limit)
    if papers:  # never cache a failed search
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([q.to_dict() for q in papers], ensure_ascii=False))
    return papers


def is_gold(p, gold):
    if not gold:
        return False
    if gold.get("arxiv_id") and p.arxiv_id.split("v")[0] == gold["arxiv_id"]:
        return True
    return pw.title_match(p.title, gold["title"])


def llm_only(client, idea):
    system = ("You are an expert on the research literature. The idea may be in any language. "
              "Respond as strict JSON.")
    user = (f"Research idea: \"{idea}\"\n\nHas a published paper or preprint already done this idea "
            "(same problem and same core approach)? If you know one, give its exact title. Do not "
            "guess a title you are unsure exists.\n\n"
            'Return JSON: {"overlap": "already_published" | "partial" | "none_found", '
            '"title": "exact title or null", "verdict": "one sentence"}')
    out = client.chat_json(system, user, temperature=0.3, required_keys=["overlap"])
    return out


def score_shown(shown, pool, verdict, gold):
    ranks = [i + 1 for i, p in enumerate(shown) if is_gold(p, gold)]
    idx = verdict["match_index"]
    match = shown[idx - 1] if idx else None
    return {
        "pool_size": len(pool),
        "in_pool": any(is_gold(p, gold) for p in pool),
        "gold_rank": ranks[0] if ranks else None,
        "overlap": verdict["overlap"],
        "match_index": idx,
        "match_is_gold": bool(match is not None and is_gold(match, gold)),
        "match_title": match.title if match is not None else None,
        "confidence": stages._clamp_confidence(verdict["raw"].get("confidence")),
        "verdict": str(verdict["raw"].get("verdict", ""))[:400],
        "shown": [{"id": p.arxiv_id, "title": p.title[:160], "src": getattr(p, "source", "arxiv")} for p in shown],
    }


def run_item(item, conds, done):
    used = {"in": 0, "out": 0}
    last = {"in": 0, "out": 0}

    def count(tin, tout):
        _usage(tin, tout)
        used["in"] += tin
        used["out"] += tout

    client = LLMClient(on_usage=count)
    client._used = used
    idea, gold = item["text"], item.get("gold")
    rows = []
    item_t0 = time.time()
    plan = None
    pools = {}

    def need(c):
        return c in conds and (item["key"], c) not in done

    def emit(cond, rec, t0):
        rec.update({"key": item["key"], "cond": cond, "lang": item["lang"], "seconds": round(time.time() - t0, 1)})
        # Model tokens spent since the previous row of this item (this condition's calls;
        # a v2 plan made here is also stored with the plan, as plan_usage, for cost per check).
        tin, tout = used["in"] - last["in"], used["out"] - last["out"]
        if cond.startswith("v2_") and plan is not None and plan.get("usage"):
            rec["plan_usage"] = plan["usage"]
            if plan.get("_made_here") and not plan.get("_counted"):
                # The plan was generated inside this item: keep it in plan_usage only.
                tin, tout = tin - plan["usage"]["in"], tout - plan["usage"]["out"]
                plan["_counted"] = True
        rec["tokens_in"], rec["tokens_out"] = tin, tout
        last.update(used)
        if cond in ARXIV_CONDS:
            # A 429 during this row (or a back-off still running) means the arXiv
            # half searched nothing; score.py drops these rows and --redo reruns them.
            rec["arxiv_blocked"] = arxiv_client._blocked_until() > item_t0
        rows.append(rec)

    if need("llm_only"):
        t0 = time.time()
        out = llm_only(client, idea)
        title = str(out.get("title") or "")
        hit = bool(gold) and title.lower() not in ("", "null", "none") and pw.title_match(title, gold["title"], 0.8)
        ov = str(out.get("overlap") or "none_found").strip().lower()
        emit("llm_only", {"overlap": ov if ov in pw.OVERLAP_LABELS else "none_found", "match_title": title or None,
                          "match_is_gold": hit, "in_pool": None, "gold_rank": None,
                          "verdict": str(out.get("verdict", ""))[:400]}, t0)

    if need("arxiv_naive"):
        t0 = time.time()
        try:
            shown = ArxivFetcher().search(idea, max_results=K)
        except Exception:
            shown = []
        emit("arxiv_naive", score_shown(shown, shown, pw.assess(client, idea, shown), gold), t0)

    if need("openalex_naive"):
        # An outside search engine with the idea as typed: one OpenAlex search, no planning.
        t0 = time.time()
        shown = cached_openalex(idea, K)
        rec = score_shown(shown, shown, pw.assess(client, idea, shown), gold)
        # OpenAlex requires every word of a search to match, so a pasted sentence often
        # returns nothing at all. Only a failed request counts as blocked; a 200 with zero
        # hits is a real miss.
        rec["openalex_blocked"] = not shown and not openalex_answers(idea)
        emit("openalex_naive", rec, t0)

    if need("deployed"):
        t0 = time.time()
        queries = stages.suggest_search_queries(client, idea)
        pool = stages.search_arxiv_many(queries)
        shown = stages._closest_works(idea, pool, k=K)
        rec = score_shown(shown, pool, pw.assess(client, idea, shown), gold)
        rec["queries"] = queries
        emit("deployed", rec, t0)

    if any(need(c) for c in ("v2_arxiv", "v2_openalex", "v2_full")):
        t0 = time.time()
        plan = cached_plan(client, idea)
        need_ax = need("v2_arxiv") or need("v2_full")
        pools["arxiv"] = pw.merge(pw.search_arxiv(plan["queries"])) if need_ax else []
        t_ax = time.time() - t0
        t1 = time.time()
        pools["openalex"] = pw.merge([p for q in pw.openalex_queries(plan) for p in cached_openalex(q, 8)])
        t_oa = time.time() - t1
        for cond, pool, secs in (("v2_arxiv", pools["arxiv"], t_ax), ("v2_openalex", pools["openalex"], t_oa),
                                 ("v2_full", pw.merge(pools["arxiv"] + pools["openalex"]), max(t_ax, t_oa))):
            if not need(cond):
                continue
            t2 = time.time()
            shown = pw.rank(plan["idea_en"], pool, k=K)
            rec = score_shown(shown, pool, pw.assess(client, idea, shown), gold)
            rec.update({"queries": plan["queries"], "idea_en": plan["idea_en"]})
            if cond in ("v2_openalex", "v2_full"):
                # No hit from any OpenAlex search: blocked only if OpenAlex did not answer.
                rec["openalex_blocked"] = not pools["openalex"] and not openalex_answers(pw.openalex_queries(plan)[0])
            emit(cond, rec, t2 - secs)
    return rows


def load_items(args):
    items = []
    if args.set == "ideas":
        papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").open()}
        variants = {}
        if args.lang in ("short", "nearmiss"):
            variants = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "variants.jsonl").open()}
        for line in (DATA / "ideas.jsonl").open():
            r = json.loads(line)
            p = papers[r["arxiv_id"]]
            if args.split != "all" and p["split"] != args.split:
                continue
            gold = {"arxiv_id": p["arxiv_id"], "title": p["title"]}
            if args.lang == "en":
                items.append({"key": r["arxiv_id"], "text": r["idea_en"], "lang": "en", "gold": gold,
                              "category": p["category"]})
            elif args.lang == "xx" and r.get("idea_xx"):
                items.append({"key": r["arxiv_id"], "text": r["idea_xx"], "lang": r["lang"], "gold": gold,
                              "category": p["category"]})
            elif args.lang in ("short", "nearmiss"):
                v = variants[r["arxiv_id"]]
                items.append({"key": r["arxiv_id"], "text": v["idea_" + args.lang], "lang": args.lang,
                              "gold": gold, "category": p["category"]})
    elif args.set == "venue":
        # Journal and conference papers with no arXiv version (build_venue_set.py).
        papers = {json.loads(l)["openalex_id"]: json.loads(l) for l in (DATA / "venue_papers.jsonl").open()}
        for line in (DATA / "venue_ideas.jsonl").open():
            r = json.loads(line)
            p = papers[r["openalex_id"]]
            if args.split != "all" and p["split"] != args.split:
                continue
            gold = {"arxiv_id": None, "title": p["title"]}
            items.append({"key": r["openalex_id"], "text": r["idea_en"], "lang": "en", "gold": gold,
                          "category": p["field"]})
    else:
        for line in (DATA / "controls.jsonl").open():
            r = json.loads(line)
            items.append({"key": r["control_id"], "text": r["idea_en"], "lang": "en", "gold": None})
    return items[: args.limit] if args.limit else items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["ideas", "venue", "controls"], default="ideas")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--lang", choices=["en", "xx", "short", "nearmiss"], default="en",
                    help="en: idea_en; xx: translation; short: one-sentence version; "
                         "nearmiss: same problem, different core approach (variants.jsonl)")
    ap.add_argument("--conds", default=",".join(ALL_CONDS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo-blocked", action="store_true", help="rerun rows marked arxiv_blocked")
    args = ap.parse_args()
    conds = args.conds.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        kept = [json.loads(line) for line in out.open()]
        if args.redo_blocked:
            bad = lambda r: r.get("arxiv_blocked") or r.get("openalex_blocked")
            dropped = sum(1 for r in kept if bad(r))
            kept = [r for r in kept if not bad(r)]
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
            print(f"--redo-blocked: dropped {dropped} rows that ran while arXiv or OpenAlex refused us", flush=True)
        done = {(r["key"], r["cond"]) for r in kept}
    items = load_items(args)
    print(f"{len(items)} items, conds={conds}, {len(done)} rows already done", flush=True)
    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, out.open("a") as fh:
        futs = [pool.submit(run_item, it, conds, done) for it in items]
        for f in futs:
            try:
                rows = f.result()
            except Exception as exc:  # one bad item must not stop the run
                print("ITEM FAILED:", repr(exc)[:300], flush=True)
                continue
            with _lock:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            n += 1
            cost = _tokens["in"] / 1e6 * 0.20 + _tokens["out"] / 1e6 * 0.50
            print(f"{n}/{len(items)} items  {time.time() - t0:.0f}s  tokens in={_tokens['in']} out={_tokens['out']}  ~${cost:.3f}", flush=True)


if __name__ == "__main__":
    main()
