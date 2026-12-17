"""Facet labeler, offline: rebuild the v2_full shown lists from the caches and relabel them.

assess() gives one holistic label; on cross-field controls it says `partial` for 32 of 36,
so the label carries little information. prior_work.assess_facets() instead asks, for each
shown work, "same problem?" and "same core approach?" (each yes backed by text from the
abstract) and derives the label by rule. This script measures it on the cached pools only:

* the plan comes from eval/cache/plans (planner calls are disabled),
* arXiv results come from eval/cache through prior_work.search_arxiv (a stale entry is
  served, a live search raises),
* OpenAlex results come from eval/cache/openalex through run_prior_work.cached_openalex
  (an uncached query, i.e. one that returned nothing when the benchmark ran, is served as
  empty instead of searched),
* every HTTP request other than a POST to the Azure model endpoint (labels, embeddings)
  raises, and the count of refused requests is printed and stored per row.

The rebuilt shown list is compared with the one recorded in the v2_full row. The pool
reproduces, but the rerank can reorder it (cached arXiv abstracts are capped at 900
characters; Azure embeddings are not bit-stable), so when every recorded work is in the
rebuilt pool the recorded list is labeled in its recorded order (`shown_order_source`);
otherwise the rebuilt list is used and the row says so (`shown_same: false`).

Usage:
  .venv/bin/python eval/facets.py run --set ideas --split dev --out eval/results/dev_en.facets.jsonl
  .venv/bin/python eval/facets.py run --set controls --limit 6 --out eval/results/controls_dev.facets.jsonl
  .venv/bin/python eval/facets.py run --set ideas --split test --out eval/results/test_en.facets.jsonl
  .venv/bin/python eval/facets.py run --set controls --out eval/results/controls.facets.jsonl
  .venv/bin/python eval/facets.py run --set ideas --split test --lang nearmiss --out eval/results/test_nearmiss.facets.jsonl
  .venv/bin/python eval/facets.py score eval/results/test_en.facets.jsonl
`--holistic` also reruns assess() on the same rebuilt list (same-input comparison).
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import run_prior_work as rpw  # noqa: E402  (sets the benchmark's env defaults before lacuna loads)

import requests  # noqa: E402

from lacuna import arxiv_client  # noqa: E402
from lacuna import prior_work as pw  # noqa: E402
from lacuna import stages  # noqa: E402
from lacuna.config import AZURE_ENDPOINT  # noqa: E402
from lacuna.llm import LLMClient  # noqa: E402

RESULTS = ROOT / "eval" / "results"
DATA = ROOT / "eval" / "data"
K = 8
_lock = threading.Lock()
NET = Counter()


class NoNetwork(RuntimeError):
    pass


def offline_guard():
    """Refuse every outside request except model and embedding POSTs to the Azure endpoint."""
    allowed_host = urlparse(AZURE_ENDPOINT).netloc
    real_request = requests.Session.request

    def guarded(self, method, url, *a, **k):
        if method.upper() == "POST" and urlparse(str(url)).netloc == allowed_host:
            return real_request(self, method, url, *a, **k)
        with _lock:
            NET["refused_http"] += 1
        raise NoNetwork(f"offline run: refused {method} {urlparse(str(url)).netloc}")

    requests.Session.request = guarded

    def no_live(self, query, max_results):
        with _lock:
            NET["arxiv_live_attempt"] += 1
        raise NoNetwork("offline run: arXiv live search")

    arxiv_client.ArxivFetcher._search_live = no_live

    def no_openalex(*a, **k):
        # cached_openalex never caches an empty answer, so an uncached query is one that
        # returned zero hits (or failed) when the benchmark ran: serve it as empty, offline.
        with _lock:
            NET["openalex_uncached_served_empty"] += 1
        return []

    pw.search_openalex = no_openalex

    def no_plan(*a, **k):
        with _lock:
            NET["plan_attempt"] += 1
        raise NoNetwork("offline run: no cached plan")

    pw.english_queries = no_plan


def arxiv_cache_state(queries):
    """fresh / stale / missing for each arXiv query as search_arxiv will key it."""
    out = Counter()
    for q in queries:
        key = f"q|{pw.arxiv_query(q).strip().lower()}|{K}"
        c = arxiv_client._cache_read(key)
        out["missing" if c is None else ("fresh" if c[1] else "stale")] += 1
    return dict(out)


def rebuild(client, idea):
    """The v2_full shown list exactly as run_prior_work.run_item builds it."""
    plan = rpw.cached_plan(client, idea)
    state = arxiv_cache_state(plan["queries"])
    pool_ax = pw.merge(pw.search_arxiv(plan["queries"]))
    pool_oa = pw.merge([p for q in pw.openalex_queries(plan) for p in rpw.cached_openalex(q, K)])
    pool = pw.merge(pool_ax + pool_oa)
    shown = pw.rank(plan["idea_en"], pool, k=K)
    return plan, pool, shown, state


def recorded_rows(name):
    """Last non-blocked v2_full row per key from eval/results/<name>.oa.jsonl."""
    f = RESULTS / f"{name}.oa.jsonl"
    rows = {}
    if not f.exists():
        return rows
    for line in f.open():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("cond") != "v2_full" or r.get("arxiv_blocked") or r.get("openalex_blocked"):
            continue
        rows[r["key"]] = r
    return rows


def parents():
    papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").open()}
    out = {}
    for line in (DATA / "controls.jsonl").open():
        r = json.loads(line)
        out[r["control_id"]] = {
            role: {"arxiv_id": r[role + "_from"], "title": papers[r[role + "_from"]]["title"]}
            for role in ("method", "problem")
        }
    return out


def run_item(item, rec, par, holistic, usage):
    def count(tin, tout):
        with _lock:
            usage["in"] += tin
            usage["out"] += tout

    client = LLMClient(on_usage=count)
    idea, gold = item["text"], item.get("gold")
    t0 = time.time()
    plan, pool, shown, state = rebuild(client, idea)
    rec_ids = [s["id"] for s in rec.get("shown", [])] if rec else None
    ids = [p.arxiv_id for p in shown]
    # The rerank embeds abstracts as cached now (arXiv abstracts are capped at 900 characters
    # in the cache) and Azure embeddings are not bit-stable, so the rebuilt order can differ
    # from the recorded one. When every recorded work is in the rebuilt pool, show exactly
    # the recorded list in the recorded order, so both labelers see what assess() saw.
    by_id = {p.arxiv_id: p for p in pool}
    order_source = "rebuilt"
    if rec_ids is not None and rec_ids != ids and all(i in by_id for i in rec_ids):
        shown, order_source = [by_id[i] for i in rec_ids], "recorded"
    rebuilt_ids, ids = ids, [p.arxiv_id for p in shown]
    fac = pw.assess_facets(client, idea, shown)
    idx = fac["match_index"]
    match = shown[idx - 1] if idx else None
    row = {
        "key": item["key"], "lang": item["lang"], "cond": "v2_full_facets",
        "facets_version": pw.FACETS_VERSION,
        "overlap": fac["overlap"], "match_index": idx, "shared": fac["shared"],
        "match_id": match.arxiv_id if match is not None else None,
        "match_title": match.title if match is not None else None,
        "match_is_gold": bool(match is not None and rpw.is_gold(match, gold)),
        "in_pool": any(rpw.is_gold(p, gold) for p in pool) if gold else False,
        "gold_rank": next((i + 1 for i, p in enumerate(shown) if rpw.is_gold(p, gold)), None),
        "idea_problem": fac["raw"].get("idea_problem"), "idea_approach": fac["raw"].get("idea_approach"),
        "facets": fac["facets"],
        "shown": [{"id": p.arxiv_id, "title": p.title[:160], "src": getattr(p, "source", "arxiv")} for p in shown],
        "shown_same": rec_ids == ids if rec_ids is not None else None,
        "shown_order_source": order_source,
        "rebuilt_rank_same": rec_ids == rebuilt_ids if rec_ids is not None else None,
        "rebuilt_overlap_with_recorded": len(set(rec_ids or []) & set(rebuilt_ids)),
        "arxiv_cache": state,
        "recorded": ({"overlap": rec["overlap"], "match_is_gold": rec["match_is_gold"],
                      "match_title": rec.get("match_title"), "confidence": rec.get("confidence"),
                      "gold_rank": rec.get("gold_rank")} if rec else None),
    }
    if par:
        named = lambda p: {role: bool(p is not None and rpw.is_gold(p, ref)) for role, ref in par.items()}
        nm = named(match)
        row["parent_named"] = next((r for r, v in nm.items() if v), None)
        row["parents_shown"] = [role for role, ref in par.items() if any(rpw.is_gold(p, ref) for p in shown)]
        row["parent_facets"] = {
            role: [{"problem": f["problem"], "approach": f["approach"]}
                   for f, p in zip(fac["facets"], shown) if rpw.is_gold(p, ref)]
            for role, ref in par.items()
        }
    if holistic:
        h = pw.assess(client, idea, shown)
        hm = shown[h["match_index"] - 1] if h["match_index"] else None
        row["holistic_rerun"] = {
            "overlap": h["overlap"], "match_index": h["match_index"],
            "match_is_gold": bool(hm is not None and rpw.is_gold(hm, gold)),
            "confidence": stages._clamp_confidence(h["raw"].get("confidence")),
        }
        if par:
            row["holistic_rerun"]["parent_named"] = next(
                (r for r, ref in par.items() if hm is not None and rpw.is_gold(hm, ref)), None)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def cmd_run(args):
    offline_guard()
    ns = SimpleNamespace(set=args.set, split=args.split, lang=args.lang, limit=args.limit)
    items = rpw.load_items(ns)
    if args.keys:
        keep = set(args.keys.split(","))
        items = [it for it in items if it["key"] in keep]
    name = rpw.results_name(SimpleNamespace(set=args.set, split=args.split, lang=args.lang))
    recs = recorded_rows(name)
    if args.require_recorded:
        items = [it for it in items if it["key"] in recs]
    par = parents() if args.set == "controls" else {}
    print(f"{len(items)} items from {name}; recorded v2_full rows: {len(recs)}; "
          f"facets v{pw.FACETS_VERSION}", flush=True)
    usage = {"in": 0, "out": 0}
    out = Path(args.out)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_item, it, recs.get(it["key"]), par.get(it["key"]), args.holistic, usage)
                for it in items]
        for it, f in zip(items, futs):
            try:
                rows.append(f.result())
            except Exception as exc:
                print("ITEM FAILED", it["key"], repr(exc)[:300], flush=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    cost = usage["in"] / 1e6 * 0.20 + usage["out"] / 1e6 * 0.50
    print(f"wrote {len(rows)} rows to {out}; tokens in={usage['in']} out={usage['out']} ~${cost:.3f}")
    print(f"network guard: {dict(NET) or 'no outside request attempted'}")
    print(f"rebuilt rank identical to recorded: {sum(1 for r in rows if r['rebuilt_rank_same'])}/"
          f"{sum(1 for r in rows if r['rebuilt_rank_same'] is not None)}; shown list labeled = recorded "
          f"list: {sum(1 for r in rows if r['shown_same'])}/{len(rows)}")
    score_rows(rows, out.name)


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def score_rows(rows, label):
    n = len(rows)
    is_ctrl = any("parent_named" in r for r in rows)
    print(f"\n== {label}  n={n}")
    par = parents() if is_ctrl else {}

    def rec_parent(r):  # recorded rows keep only the named title: match it to the parents
        t = r["recorded"].get("match_title") or ""
        return next((role for role, ref in par.get(r["key"], {}).items()
                     if t and pw.title_match(t, ref["title"])), None)

    systems = [("facets", lambda r: (r["overlap"], r["match_is_gold"], r.get("parent_named"))),
               ("holistic (recorded)", lambda r: (r["recorded"]["overlap"], r["recorded"]["match_is_gold"],
                                                  rec_parent(r) if is_ctrl else None)
                if r.get("recorded") else None)]
    if any("holistic_rerun" in r for r in rows):
        systems.append(("holistic (rerun)", lambda r: (r["holistic_rerun"]["overlap"],
                        r["holistic_rerun"]["match_is_gold"], r["holistic_rerun"].get("parent_named"))
                        if r.get("holistic_rerun") else None))
    for name, get in systems:
        vals = [(r, get(r)) for r in rows]
        vals = [(r, v) for r, v in vals if v is not None]
        m = len(vals)
        if not m:
            continue
        dist = Counter(v[0] for _, v in vals)
        d = "  ".join(f"{lab}={dist.get(lab, 0)}" for lab in pw.OVERLAP_LABELS)
        if is_ctrl:
            part = [(r, v) for r, v in vals if v[0] == "partial"]
            pn = sum(1 for _, v in part if v[2])
            apn = sum(1 for _, v in vals if v[0] == "already_published")
            print(f"{name:<20} n={m}  {d}  any_ap={pct(apn, m)}  partial naming a parent={pct(pn, len(part))}")
        else:
            shown = [(r, v) for r, v in vals if r["gold_rank"] is not None]
            fl = sum(1 for _, v in vals if v[0] == "already_published" and v[1])
            fl_s = sum(1 for _, v in shown if v[0] == "already_published" and v[1])
            no = sum(1 for _, v in vals if v[0] in ("already_published", "partial") and v[1])
            print(f"{name:<20} n={m}  flagged={pct(fl, m)}  flagged|shown={pct(fl_s, len(shown))}  "
                  f"noticed={pct(no, m)}  {d}")
    sh = Counter(r["shared"] for r in rows if r["overlap"] == "partial")
    print(f"facets: shared facet on partial rows: {dict(sh)}")
    if is_ctrl:
        part = [r for r in rows if r["overlap"] == "partial"]
        print("facets: partial rows by shared facet and parent named: "
              + str(dict(Counter((r["shared"], r["parent_named"]) for r in part))))
        print(f"parents shown: method {sum('method' in r['parents_shown'] for r in rows)}/{n}, "
              f"problem {sum('problem' in r['parents_shown'] for r in rows)}/{n}, "
              f"either {sum(bool(r['parents_shown']) for r in rows)}/{n}")
        pf = Counter()
        for r in rows:
            for role, fs in r["parent_facets"].items():
                for f in fs:
                    pf[(role, "P" if f["problem"] else "-", "A" if f["approach"] else "-")] += 1
        print(f"facets on shown parents (role, problem, approach): {dict(pf)}")
    print(f"shown list identical to recorded: {sum(1 for r in rows if r['shown_same'])}/{n}")


def cmd_score(args):
    for f in args.files:
        rows = [json.loads(l) for l in Path(f).open()]
        if args.exclude_keys:
            drop = set(args.exclude_keys.split(","))
            rows = [r for r in rows if r["key"] not in drop]
        score_rows(rows, Path(f).name + (" (excluding dev controls)" if args.exclude_keys else ""))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=["ideas", "controls"], default="ideas")
    r.add_argument("--split", default="dev")
    r.add_argument("--lang", choices=["en", "nearmiss"], default="en")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--keys", default=None, help="comma-separated item keys")
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--holistic", action="store_true", help="also rerun assess() on the rebuilt list")
    r.add_argument("--require-recorded", action="store_true",
                   help="only items with a recorded non-blocked v2_full row")
    r.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--exclude-keys", default=None)
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_score(args)


if __name__ == "__main__":
    main()
