"""How stable is the overlap label? Rerun only the labeling call for test_en v2_full.

Rerun (--rerun rep2): for each English test idea, rebuild the v2_full pool from the caches
(leakage.offline_pool, every search path blocked), take the 8 works the stored row showed,
in the stored order, and call the same labeling prompt (prior_work.assess) again. Nothing is
searched and nothing is re-embedded, so the only thing that differs from the original row is
the label call. Rows have the run_prior_work.py schema and go to
eval/results/test_en.<rep>.oa.jsonl (resumable: keys already there are skipped).

Why not run_prior_work.py itself: 4 of the 192 OpenAlex searches of test_en v2_full returned
zero hits in the original run and were never cached (cached_openalex caches only non-empty
results), so rerunning it would send those 4 searches again, plus openalex_answers checks.

Report (default): label agreement across the original rows and the reruns: Fleiss kappa over
the three labels, share of items with identical labels, and per-run rates.

    .venv/bin/python eval/stability.py --rerun rep2
    .venv/bin/python eval/stability.py --rerun rep3
    .venv/bin/python eval/stability.py          # writes eval/results/stability.json
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakage as L  # noqa: E402  (sets env, imports run_prior_work as R)

R, pw = L.R, L.pw
RESULTS = L.RESULTS
LABELS = list(pw.OVERLAP_LABELS)


def rerun(rep, workers):
    from lacuna.llm import LLMClient
    L.block_network()
    out = RESULTS / f"test_en.{rep}.oa.jsonl"
    stored = L.stored_rows(RESULTS / "test_en.oa.jsonl", "v2_full")
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.open() if l.strip()}
    items = [it for it in L.test_items() if it["key"] not in done]
    lock = threading.Lock()
    tot = Counter()
    print(f"{rep}: {len(items)} items to label, {len(done)} already done", flush=True)

    def one(it):
        row = stored[it["key"]]
        plan, pool = L.offline_pool(it)
        by_id = {p.arxiv_id: p for p in pool}
        missing = [s["id"] for s in row["shown"] if s["id"] not in by_id]
        if missing:
            raise RuntimeError(f"{it['key']}: shown ids not in rebuilt pool: {missing}")
        shown = [by_id[s["id"]] for s in row["shown"]]
        used = Counter()
        client = LLMClient(on_usage=lambda i, o: used.update({"in": i, "out": o}))
        t0 = time.time()
        rec = R.score_shown(shown, pool, pw.assess(client, it["text"], shown), it["gold"])
        rec.update({"queries": plan["queries"], "idea_en": plan["idea_en"], "openalex_blocked": False,
                    "arxiv_blocked": False, "key": it["key"], "cond": "v2_full", "lang": "en",
                    "seconds": round(time.time() - t0, 1), "tokens_in": used["in"], "tokens_out": used["out"],
                    "rerun_of": "test_en.oa.jsonl", "rerun_note": "label call only; stored shown list reused"})
        return rec

    with ThreadPoolExecutor(max_workers=workers) as ex, out.open("a") as fh:
        for n, rec in enumerate(ex.map(one, items), 1):
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                tot.update({"in": rec["tokens_in"], "out": rec["tokens_out"]})
            if n % 10 == 0 or n == len(items):
                print(f"{n}/{len(items)} tokens in={tot['in']} out={tot['out']}", flush=True)
    print("network attempts:", dict(L.NET), flush=True)


def fleiss_kappa(table):
    """table: items x categories counts, same number of raters per item."""
    n_items = len(table)
    m = sum(table[0])
    p_j = [sum(r[j] for r in table) / (n_items * m) for j in range(len(table[0]))]
    P_i = [(sum(c * c for c in r) - m) / (m * (m - 1)) for r in table]
    P_bar = sum(P_i) / n_items
    P_e = sum(p * p for p in p_j)
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0


def report(reps, n_boot, seed):
    import random
    runs = {"orig": L.stored_rows(RESULTS / "test_en.oa.jsonl", "v2_full")}
    for rep in reps:
        f = RESULTS / f"test_en.{rep}.oa.jsonl"
        if f.exists():
            runs[rep] = L.stored_rows(f, "v2_full")
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    names = list(runs)
    lab = {k: [runs[n][k]["overlap"] for n in names] for k in keys}
    flag = {k: [runs[n][k]["overlap"] == "already_published" and runs[n][k]["match_is_gold"] for n in names]
            for k in keys}
    table = [[lab[k].count(c) for c in LABELS] for k in keys]
    kappa = fleiss_kappa(table)
    # Binary: already_published vs not.
    table_ap = [[lab[k].count("already_published"), len(names) - lab[k].count("already_published")] for k in keys]
    kappa_ap = fleiss_kappa(table_ap)
    rng = random.Random(seed)
    boots, boots_ap = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(len(keys)) for _ in keys]
        boots.append(fleiss_kappa([table[i] for i in idx]))
        boots_ap.append(fleiss_kappa([table_ap[i] for i in idx]))
    ci = lambda xs: [round(sorted(xs)[int(0.025 * len(xs))], 3), round(sorted(xs)[int(0.975 * len(xs)) - 1], 3)]
    per_run = {}
    for j, n in enumerate(names):
        c = Counter(lab[k][j] for k in keys)
        per_run[n] = {"flagged": sum(flag[k][j] for k in keys), "already_published": c["already_published"],
                      "partial": c["partial"], "none_found": c["none_found"],
                      "ap_with_high_novelty_confidence": sum(
                          runs[n][k]["overlap"] == "already_published" and runs[n][k].get("confidence") == "High"
                          for k in keys)}
    fr = [per_run[n]["flagged"] / len(keys) for n in names]
    ap = [per_run[n]["already_published"] / len(keys) for n in names]
    pairs = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pairs[f"{names[a]}~{names[b]}"] = sum(lab[k][a] == lab[k][b] for k in keys)
    trans = Counter(f"{lab[k][0]}->{x}" for k in keys for x in lab[k][1:] if x != lab[k][0])
    summ = {
        "runs": names, "items": len(keys),
        "fleiss_kappa_3label": round(kappa, 3), "fleiss_kappa_3label_ci95": ci(boots),
        "fleiss_kappa_ap_vs_not": round(kappa_ap, 3), "fleiss_kappa_ap_vs_not_ci95": ci(boots_ap),
        "identical_labels": sum(len(set(lab[k])) == 1 for k in keys),
        "identical_flagged": sum(len(set(flag[k])) == 1 for k in keys),
        "pairwise_label_agreement": pairs,
        "identical_confidence": sum(len({runs[n][k].get("confidence") for n in names}) == 1 for k in keys),
        "identical_verdict_text": sum(len({runs[n][k].get("verdict") for n in names}) == 1 for k in keys),
        "label_changes_from_orig": dict(trans),
        "per_run": per_run,
        "flagged_rate": {"mean": round(sum(fr) / len(fr), 3), "min": round(min(fr), 3), "max": round(max(fr), 3)},
        "already_published_rate": {"mean": round(sum(ap) / len(ap), 3), "min": round(min(ap), 3),
                                   "max": round(max(ap), 3)},
        "flagged_in_all_runs": sum(all(flag[k]) for k in keys),
        "flagged_in_any_run": sum(any(flag[k]) for k in keys),
        "majority_flagged": sum(sum(flag[k]) * 2 > len(names) for k in keys),
    }
    (RESULTS / "stability.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", default=None, help="rep name, e.g. rep2 -> test_en.rep2.oa.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reps", default="rep2,rep3")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    if args.rerun:
        rerun(args.rerun, args.workers)
    else:
        report(args.reps.split(","), args.boot, 2027)


if __name__ == "__main__":
    main()
