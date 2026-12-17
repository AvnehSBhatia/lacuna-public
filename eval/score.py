"""Score prior-work detection results.

Per condition:
  found     the source paper is in the retrieved pool
  shown     the source paper is among the 8 works shown to the user
  flagged   verdict says already_published AND its match is the source paper
  noticed   verdict says already_published or partial AND its match is the source paper
  any_ap    verdict says already_published (for controls: the false-alarm rate, an upper bound)
Paired exact McNemar tests compare v2_full with every other condition on the same items.

Usage: .venv/bin/python eval/score.py eval/results/test_en.jsonl [--by lang|category] [--json out.json]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ORDER = ["llm_only", "arxiv_naive", "openalex_naive", "deployed", "deployed_oa", "v2_arxiv", "v2_openalex", "v2_full"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on discordant pairs b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def metrics(r):
    m = {
        "found": bool(r.get("in_pool")),
        "shown": r.get("gold_rank") is not None,
        "flagged": r["overlap"] == "already_published" and bool(r.get("match_is_gold")),
        "noticed": r["overlap"] in ("already_published", "partial") and bool(r.get("match_is_gold")),
        "any_ap": r["overlap"] == "already_published",
    }
    return m


def table(rows, label=""):
    by = defaultdict(dict)
    for r in rows:
        by[r["cond"]][r["key"]] = r
    conds = [c for c in ORDER if c in by] + [c for c in by if c not in ORDER]
    out = {}
    print(f"\n{label}")
    print(f"{'condition':<12} {'n':>3}  {'found':>6} {'shown':>6} {'flagged':>8} {'noticed':>8} {'any_ap':>7}  p(flagged vs v2_full)  mean s")
    ref = by.get("v2_full", {})
    for c in conds:
        items = by[c]
        n = len(items)
        ms = {k: metrics(r) for k, r in items.items()}
        res = {"n": n}
        for key in ("found", "shown", "flagged", "noticed", "any_ap"):
            k = sum(m[key] for m in ms.values())
            res[key] = k
            res[key + "_ci"] = wilson(k, n)
        p = None
        if ref and c != "v2_full":
            common = set(items) & set(ref)
            b = sum(1 for key in common if metrics(ref[key])["flagged"] and not metrics(items[key])["flagged"])
            cc = sum(1 for key in common if metrics(items[key])["flagged"] and not metrics(ref[key])["flagged"])
            p = mcnemar_exact(b, cc)
            res["vs_v2_full"] = {"n_common": len(common), "v2_only": b, "other_only": cc, "p": p}
        secs = [r.get("seconds", 0) for r in items.values()]
        res["mean_seconds"] = sum(secs) / max(1, len(secs))
        out[c] = res
        pct = lambda k: f"{100 * res[k] / n:5.1f}" if n else "  nan"
        found = pct("found") if c != "llm_only" else "    -"
        shown = pct("shown") if c != "llm_only" else "    -"
        ptxt = f"{p:.4f} ({res['vs_v2_full']['v2_only']}/{res['vs_v2_full']['other_only']})" if p is not None else "-"
        print(f"{c:<12} {n:>3}  {found:>6} {shown:>6} {pct('flagged'):>8} {pct('noticed'):>8} {pct('any_ap'):>7}  {ptxt:<21}  {res['mean_seconds']:.1f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--by", choices=["lang", "category"], default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = [json.loads(l) for f in args.files for l in Path(f).open()]
    bad = lambda r: r.get("arxiv_blocked") or r.get("openalex_blocked")
    blocked = sum(1 for r in rows if bad(r))
    if blocked:
        # Rows that ran while a source answered 429 measure the block, not the method.
        print(f"dropping {blocked} rows run while arXiv or OpenAlex refused us (rerun with --redo-blocked)")
        rows = [r for r in rows if not bad(r)]
    result = {"all": table(rows, "all items")}
    if args.by:
        cats = {}
        if args.by == "category":
            root = Path(__file__).parent / "data" / "papers.jsonl"
            cats = {json.loads(l)["arxiv_id"]: json.loads(l)["category"] for l in root.open()}
        groups = defaultdict(list)
        for r in rows:
            groups[r["lang"] if args.by == "lang" else cats.get(r["key"], "?")].append(r)
        for g in sorted(groups):
            result[g] = table(groups[g], f"{args.by} = {g}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
