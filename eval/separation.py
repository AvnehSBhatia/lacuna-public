"""Does the check's output separate ideas that were done from ideas that were not?

The label is read as a score: already_published > partial > none_found, ties within a
label broken by the row's novelty confidence (Low > Medium > Medium-High > High, since a
low novelty confidence means "probably done"; a missing confidence sits between Medium and
Medium-High). Positives are the English test ideas (a source exists). Negatives are the
cross-field controls, and separately the near-miss and same-field controls when their
result files exist.

Reports per condition: AUROC (label+confidence, and label only) with a stratified bootstrap
95% CI; precision / recall of "already_published" as the decision rule (any AP, and the
strict version that must name the source); the false-alarm rate on negatives; and recall
split into P(shown) x P(flagged | shown).

    .venv/bin/python eval/separation.py   # writes eval/results/separation.json
"""

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
LABEL = {"already_published": 2, "partial": 1, "none_found": 0}
CONF = {"Low": 3, "Medium": 2, "Medium-High": 1, "High": 0}


def load(stem):
    """Rows of <stem>.jsonl and <stem>.oa.jsonl, blocked rows dropped, last row per key/cond."""
    rows = {}
    for f in (RESULTS / f"{stem}.jsonl", RESULTS / f"{stem}.oa.jsonl"):
        if not f.exists():
            continue
        for line in f.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("arxiv_blocked") or r.get("openalex_blocked"):
                continue
            rows[(r["key"], r["cond"])] = r
    by = {}
    for (k, c), r in rows.items():
        by.setdefault(c, {})[k] = r
    return by


def score(r, use_conf=True):
    s = LABEL.get(r.get("overlap"), 0) * 10
    if use_conf:
        s += CONF.get(r.get("confidence"), 1.5)
    return s


def auroc(pos, neg):
    if not pos or not neg:
        return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))


def boot_ci(pos, neg, n_boot, rng):
    vals = []
    for _ in range(n_boot):
        bp = [pos[rng.randrange(len(pos))] for _ in pos]
        bn = [neg[rng.randrange(len(neg))] for _ in neg]
        vals.append(auroc(bp, bn))
    vals.sort()
    return [round(vals[int(0.025 * n_boot)], 3), round(vals[int(0.975 * n_boot) - 1], 3)]


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def r3(x):
    return None if x is None else round(x, 3)


def main(n_boot=2000, seed=2027):
    pos_all = load("test_en")
    neg_sets = {"controls": load("controls")}
    for stem in ("test_nearmiss", "controls_same"):
        if (RESULTS / f"{stem}.jsonl").exists() or (RESULTS / f"{stem}.oa.jsonl").exists():
            neg_sets[stem] = load(stem)
    out = {"negative_sets": {k: sorted(v) for k, v in neg_sets.items()},
           "missing_negative_sets": [s for s in ("test_nearmiss", "controls_same") if s not in neg_sets],
           "conditions": {}}
    conds = ["v2_full", "deployed", "v2_arxiv", "v2_openalex", "arxiv_naive", "openalex_naive", "llm_only"]
    for cond in conds:
        P = list(pos_all.get(cond, {}).values())
        if not P:
            continue
        n = len(P)
        ap = sum(r["overlap"] == "already_published" for r in P)
        flagged = sum(r["overlap"] == "already_published" and r.get("match_is_gold") for r in P)
        shown = [r for r in P if r.get("gold_rank") is not None]
        c = {"positives": n,
             "label_counts_pos": {l: sum(r["overlap"] == l for r in P) for l in LABEL},
             "recall_any_ap": {"k": ap, "rate": r3(ap / n), "wilson95": wilson(ap, n)},
             "recall_flagged": {"k": flagged, "rate": r3(flagged / n), "wilson95": wilson(flagged, n)}}
        if cond != "llm_only":
            fs = sum(r["overlap"] == "already_published" and r.get("match_is_gold") for r in shown)
            aps = sum(r["overlap"] == "already_published" for r in shown)
            c["recall_split"] = {
                "P_shown": r3(len(shown) / n), "shown": len(shown),
                "P_flagged_given_shown": r3(fs / len(shown)) if shown else None,
                "P_any_ap_given_shown": r3(aps / len(shown)) if shown else None,
                "P_any_ap_given_not_shown": r3((ap - aps) / (n - len(shown))) if n > len(shown) else None,
                "check": f"{len(shown)}/{n} x {fs}/{len(shown)} = {fs}/{n}",
            }
        for name, neg_by in neg_sets.items():
            N = list(neg_by.get(cond, {}).values())
            if not N:
                continue
            rng = random.Random(seed)
            sp, sn = [score(r) for r in P], [score(r) for r in N]
            lp, ln = [score(r, False) for r in P], [score(r, False) for r in N]
            fa = sum(r["overlap"] == "already_published" for r in N)
            tpr, fpr = ap / n, fa / len(N)
            ftpr = flagged / n
            c[name] = {
                "negatives": len(N),
                "label_counts_neg": {l: sum(r["overlap"] == l for r in N) for l in LABEL},
                "auroc": r3(auroc(sp, sn)), "auroc_ci95": boot_ci(sp, sn, n_boot, rng),
                "auroc_label_only": r3(auroc(lp, ln)), "auroc_label_only_ci95": boot_ci(lp, ln, n_boot, rng),
                "false_alarm_any_ap": {"k": fa, "rate": r3(fpr), "wilson95": wilson(fa, len(N))},
                # precision at the benchmark's own mix (n positives vs len(N) negatives) and at 50/50
                "precision_any_ap_at_mix": r3(ap / (ap + fa)) if ap + fa else None,
                "precision_any_ap_at_50pct": r3(tpr / (tpr + fpr)) if tpr + fpr else None,
                "precision_flagged_at_mix": r3(flagged / (flagged + fa)) if flagged + fa else None,
                "precision_flagged_at_50pct": r3(ftpr / (ftpr + fpr)) if ftpr + fpr else None,
            }
        out["conditions"][cond] = c
    (RESULTS / "separation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
