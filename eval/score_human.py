"""Score the human check: join eval/results/human_judgments*.jsonl with eval/data/judge_items.jsonl.

Reports, per judge:
  - answers per stratum (the system's label and whether the named work was the source)
  - precision of already_published labels: share judged "yes" (strict) or "yes"/"partly"
    (lenient), on the judged sample and weighted to the v2_full population (the flagged
    stratum is a sample, so each stratum counts by its size in the results)
  - non-source named works: how often a work that is not the source paper is genuine prior
    work by the judge's answer
  - controls: false alarms as judged (an already_published label on a control the judge does
    not call "yes"), next to the benchmark's count, which treats every such label as wrong
And, when two or more judges exist, agreement and Cohen's kappa on items both answered.
Skips are left out of every denominator and counted separately.

  .venv/bin/python eval/score_human.py
  .venv/bin/python eval/score_human.py --json
"""

import argparse
import glob
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL))
import build_judge_items as bji  # noqa: E402

ITEMS = EVAL / "data" / "judge_items.jsonl"
RESULTS = EVAL / "results"
CATS = ["yes", "partly", "no"]
AP_STRATA = ["flagged", "nonsource_ap", "control_ap", "nearmiss_ap"]


def wilson(k, n, z=1.96):
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n if n else None), "ci95": [lo, hi] if n else None}


def fmt(r):
    if not r["n"]:
        return "n/a (0 judged)"
    return f"{r['k']}/{r['n']} = {100 * r['rate']:.0f}% [{100 * r['ci95'][0]:.0f}-{100 * r['ci95'][1]:.0f}]"


def load_judges(paths=None):
    """{judge: {item_id: record}}; the latest line per item wins."""
    out = {}
    for f in sorted(paths or glob.glob(str(RESULTS / "human_judgments*.jsonl"))):
        m = re.match(r"human_judgments(?:\.(.+))?\.jsonl$", Path(f).name)
        if not m:
            continue
        name = m.group(1) or "author"
        recs = {}
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                recs[r["item_id"]] = r
            except (ValueError, KeyError):
                continue
        if recs:
            out[name] = recs
    return out


def kappa(a, b, cats):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score_judge(items, recs, pop, n_controls):
    by_st = defaultdict(Counter)
    for it in items.values():
        r = recs.get(it["id"])
        if r:
            by_st[it["stratum"]][r["answer"]] += 1
    rep = {"answered": len(recs), "strata": {st: dict(by_st[st]) for st in bji.STRATA_ORDER if by_st[st]}}

    def pooled(strata, ok):
        k = sum(by_st[s][a] for s in strata for a in ok)
        n = sum(by_st[s][a] for s in strata for a in CATS)
        return rate(k, n)

    def weighted(strata, ok):
        # Each stratum's judged rate, weighted by its size among the v2_full rows.
        num = den = 0.0
        used = []
        for s in strata:
            n = sum(by_st[s][a] for a in CATS)
            if n and pop.get(s):
                num += pop[s] * sum(by_st[s][a] for a in ok) / n
                den += pop[s]
                used.append(s)
        return {"rate": num / den if den else None, "strata": used, "rows": int(den)}

    rep["ap_precision"] = {
        "strict_sample": pooled(AP_STRATA, ["yes"]),
        "lenient_sample": pooled(AP_STRATA, ["yes", "partly"]),
        "strict_weighted": weighted(AP_STRATA, ["yes"]),
        "lenient_weighted": weighted(AP_STRATA, ["yes", "partly"]),
        "flagged_anchor_strict": pooled(["flagged"], ["yes"]),
        "nonsource_ap_strict": pooled(["nonsource_ap"], ["yes"]),
    }
    rep["nonsource_named"] = {
        "genuine_strict": pooled(["nonsource_ap", "nonsource_par"], ["yes"]),
        "genuine_lenient": pooled(["nonsource_ap", "nonsource_par"], ["yes", "partly"]),
        "labeled_partial_supported": pooled(["nonsource_par"], ["yes", "partly"]),
    }
    ap_judged = sum(by_st["control_ap"][a] for a in CATS)
    ap_not_yes = sum(by_st["control_ap"][a] for a in ("partly", "no"))
    # Extrapolate the judged share of real false alarms to every control labeled already_published.
    est = pop.get("control_ap", 0) * ap_not_yes / ap_judged if ap_judged else None
    rep["controls"] = {
        "n_controls": n_controls,
        "benchmark_false_alarm": rate(pop.get("control_ap", 0), n_controls),
        "ap_judged": ap_judged,
        "ap_judged_not_yes": ap_not_yes,
        "judged_false_alarm_rate": (est / n_controls if est is not None and n_controls else None),
        "partial_supported": pooled(["control_par"], ["yes", "partly"]),
        "partial_actually_done": pooled(["control_par", "control_ap"], ["yes"]),
    }
    secs = [r.get("seconds") for r in recs.values() if r.get("seconds")]
    rep["seconds_per_item_median"] = statistics.median(secs) if secs else None
    rep["skips"] = sum(1 for r in recs.values() if r["answer"] == "skip")
    nearmiss = pooled(["nearmiss_ap"], ["yes"])
    if nearmiss["n"]:
        rep["nearmiss_ap_correct"] = nearmiss
    return rep


def agreement(judges, items):
    out = []
    names = sorted(judges)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = [iid for iid in items if iid in judges[a] and iid in judges[b]
                      and judges[a][iid]["answer"] in CATS and judges[b][iid]["answer"] in CATS]
            xa = [judges[a][i]["answer"] for i in common]
            xb = [judges[b][i]["answer"] for i in common]
            ya = ["yes" if x == "yes" else "not" for x in xa]
            yb = ["yes" if x == "yes" else "not" for x in xb]
            out.append({"judges": [a, b], "n": len(common),
                        "agreement": (sum(x == y for x, y in zip(xa, xb)) / len(common)) if common else None,
                        "kappa_3way": kappa(xa, xb, CATS), "kappa_yes_vs_not": kappa(ya, yb, ["yes", "not"])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--judgments", nargs="*", help="judgment files (default: eval/results/human_judgments*.jsonl)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    items = {}
    for line in Path(args.items).read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            items[it["id"]] = it
    judges = load_judges(args.judgments)
    rows = bji.load_rows()
    pop = bji.strata_population(rows)
    n_controls = len(rows.get("controls", []))
    orphans = {j: sum(1 for i in r if i not in items) for j, r in judges.items()}
    judges = {j: {i: r for i, r in recs.items() if i in items} for j, recs in judges.items()}

    report = {"items": len(items), "population": dict(pop), "orphans": orphans,
              "judges": {j: score_judge(items, recs, pop, n_controls) for j, recs in judges.items()},
              "agreement": agreement(judges, items)}
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"{len(items)} items; v2_full rows per stratum: {dict(pop)}")
    if not judges:
        print("no judgments yet (run eval/judge.py)")
    for j, rep in report["judges"].items():
        print(f"\n== judge: {j}  ({rep['answered']} answered, {rep['skips']} skipped"
              + (f", orphaned {orphans[j]}" if orphans.get(j) else "")
              + (f", median {rep['seconds_per_item_median']:.0f} s/item)" if rep["seconds_per_item_median"] else ")"))
        for st, c in rep["strata"].items():
            print(f"  {st:14s} " + "  ".join(f"{a}={c.get(a, 0)}" for a in CATS + ["skip"]))
        p = rep["ap_precision"]
        print("  already_published precision")
        print(f"    strict (yes), judged sample      {fmt(p['strict_sample'])}")
        print(f"    lenient (yes/partly), sample     {fmt(p['lenient_sample'])}")
        for name in ("strict_weighted", "lenient_weighted"):
            w = p[name]
            if w["rate"] is not None:
                print(f"    {name.replace('_', ', '):32s} {100 * w['rate']:.0f}% over {w['rows']} rows ({', '.join(w['strata'])})")
        print(f"    named work is the source (anchor) {fmt(p['flagged_anchor_strict'])}")
        print(f"    named work is not the source      {fmt(p['nonsource_ap_strict'])}")
        n = rep["nonsource_named"]
        print("  named work that is not the source paper (source sets)")
        print(f"    genuine prior work (yes)          {fmt(n['genuine_strict'])}")
        print(f"    yes or partly                     {fmt(n['genuine_lenient'])}")
        print(f"    'partial' label supported         {fmt(n['labeled_partial_supported'])}")
        c = rep["controls"]
        print("  controls (no source exists by construction)")
        print(f"    benchmark false alarms (any AP)   {fmt(c['benchmark_false_alarm'])}")
        if c["judged_false_alarm_rate"] is not None:
            print(f"    false alarms as judged            {100 * c['judged_false_alarm_rate']:.0f}% "
                  f"({c['ap_judged_not_yes']} of {c['ap_judged']} judged AP labels not 'yes')")
        else:
            print("    false alarms as judged            n/a (no control labeled already_published was judged)")
        print(f"    'partial' label supported         {fmt(c['partial_supported'])}")
        print(f"    control idea already done (yes)   {fmt(c['partial_actually_done'])}")
        if rep.get("nearmiss_ap_correct"):
            print(f"  near misses labeled AP, judged yes  {fmt(rep['nearmiss_ap_correct'])}")
    for a in report["agreement"]:
        if a["n"]:
            print(f"\n== agreement {a['judges'][0]} vs {a['judges'][1]}: n={a['n']}, "
                  f"raw {100 * a['agreement']:.0f}%, kappa 3-way {a['kappa_3way']:.2f}, "
                  f"kappa yes-vs-not {a['kappa_yes_vs_not']:.2f}")
        else:
            print(f"\n== agreement {a['judges'][0]} vs {a['judges'][1]}: no items in common yet")


if __name__ == "__main__":
    main()
