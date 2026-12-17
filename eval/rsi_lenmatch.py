"""Length-matched rerun of the RSI v2 round-one comparison (no rules vs round-one rules).

Why: in eval/rsi2.py, drafts written with learned rules were longer (610 -> 816 words
on held-out ideas), and the cross-family judge (eval/rsi_xjudge.py) found rules drafts
longer in 53 of 54 pairs. A reviewer may reward length. This script holds length fixed
and asks again.

Protocol (fixed before running):
  arms: "none" (no learned rules) and "r0" (the 16 rules accepted in rsi2 round one,
        read from eval/results/rsi2.json). Both arms get the SAME length instruction,
        appended to the system prompt of every drafting call (the draft and the
        self-audit rewrite), never to any reviewer or judge call:
            LENGTH_NOTE (below), limit WORD_LIMIT words for the whole proposal.
        Everything else is rsi.py's drafting call (LACUNA_MAIN_MODEL, self-audit on,
        stored inputs, no search, isolated storage).
  ideas: the 9 held-out ideas of rsi.py, SAMPLES samples per arm.
  measures:
    1. Grok main reviewer (rsi.review, six criteria): per-idea means, exact Wilcoxon
       signed-rank test over ideas (r0 vs none).
    2. Cross-family blind pairwise judge (rsi_xjudge.judge_one, DeepSeek, both orders;
       a pair counts only when both orders pick the same draft), sign test over pairs.
    3. Words per draft in each arm (does the limit actually match lengths?).
  Nothing here writes production storage or the rsi2/xjudge result files.

Usage:
  .venv/bin/python eval/rsi_lenmatch.py --pilot    # one draft per arm, prints words and cost
  .venv/bin/python eval/rsi_lenmatch.py            # full run (resumable by key)
  .venv/bin/python eval/rsi_lenmatch.py --report   # statistics only
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi  # noqa: E402  (LACUNA_STORAGE=local, temp guardrails, non-model network blocked)
import rsi_xjudge as xj  # noqa: E402

from lacuna import stages, storage  # noqa: E402
from lacuna.llm import LLMClient, LLMError  # noqa: E402

assert not storage.REMOTE, "storage.REMOTE must be False"

RESULTS = rsi.RESULTS
OUT_JSONL = RESULTS / "rsi_lenmatch.jsonl"
OUT_JSON = RESULTS / "rsi_lenmatch.json"
RSI2_JSON = RESULTS / "rsi2.json"

WORD_LIMIT = 600
SAMPLES = 3
BUDGET = 6.0  # $ for drafting+review (Grok list price) plus judge (assumed upper-bound price)
LENGTH_NOTE = (
    "\n\nLENGTH LIMIT (hard): the whole proposal, all sections together, must be at most "
    f"{WORD_LIMIT} words. When the limit binds, cut wording before content, and keep every "
    "section."
)

# ---- the length instruction, applied only inside drafting calls --------------------
_flag = threading.local()
_orig_chat = LLMClient.chat


def _chat_with_limit(self, system, user, *a, **kw):
    if getattr(_flag, "drafting", False):
        system = system + LENGTH_NOTE
    return _orig_chat(self, system, user, *a, **kw)


LLMClient.chat = _chat_with_limit


def draft_limited(idea: dict, rules: list[str]) -> dict:
    _flag.drafting = True
    try:
        return rsi.draft(idea, rules)
    finally:
        _flag.drafting = False


def round_one_rules() -> list[str]:
    st = json.loads(RSI2_JSON.read_text())["_state"]["rounds"]["0"]
    rules = [r["rule"] for r in st["accepted_rules"]]
    assert len(rules) == 16, len(rules)
    return rules


# ---- drafting + Grok review ----------------------------------------------------------
_out_lock = threading.Lock()


def append(rec: dict) -> None:
    with _out_lock:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_done() -> tuple[dict, dict]:
    drafts, judged = {}, {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "error" in rec:
                continue
            (judged if rec.get("kind") == "judgment" else drafts)[rec["key"]] = rec
    return drafts, judged


def cost() -> float:
    return rsi.cost() + xj.cost() + _before


_before = 0.0


def run_one(idea: dict, rules: list[str], cond: str, sample: int) -> dict:
    key = f"len{WORD_LIMIT}|{cond}|{idea['id']}|{sample}"
    t0 = time.time()
    for attempt in range(2):
        try:
            p = draft_limited(idea, rules)
            r = rsi.review(idea, p)
            break
        except LLMError as exc:
            if attempt:
                return {"key": key, "error": str(exc)[:300]}
    text = rsi.proposal_text(p)
    audit = (p.get("meta") or {}).get("audit")
    return {
        "kind": "draft", "key": key, "phase": "heldout", "cond": cond, "idea": idea["id"],
        "field": idea["field"], "sample": sample, "n_rules": len(rules), "word_limit": WORD_LIMIT,
        "score": r["score"], "scores": r["scores"], "review": r["review"],
        "audit_total": audit.get("total") if audit else None,
        "words": len(text.split()), "chars": len(text),
        "proposal": {k: p.get(k, "") for k in stages.PROPOSAL_SECTIONS},
        "seconds": round(time.time() - t0, 1),
    }


def run_drafts(held: list[dict], rules: list[str], drafts: dict) -> None:
    jobs = [(i, rr, c, s) for c, rr in (("none", []), ("r0", rules)) for i in held for s in range(SAMPLES)]
    todo = [j for j in jobs if f"len{WORD_LIMIT}|{j[2]}|{j[0]['id']}|{j[3]}" not in drafts]
    print(f"{len(todo)} drafts to run ({len(drafts)} done)", flush=True)

    def go(j):
        if cost() > BUDGET:
            return None
        rec = run_one(*j)
        append(rec)
        if "error" not in rec:
            drafts[rec["key"]] = rec
        print(f"  {rec['key'][:60]:60s} score={rec.get('score', 'ERR')} words={rec.get('words')} "
              f"${cost():.2f}", flush=True)
        return rec

    with ThreadPoolExecutor(rsi.WORKERS) as ex:
        list(ex.map(go, todo))


# ---- cross-family judge ----------------------------------------------------------------
def run_judge(drafts: dict, levels: dict, judged: dict) -> None:
    by = {(r["cond"], r["idea"], r["sample"]): r for r in drafts.values()}
    pairs = []
    for (c, idea, s), a in sorted(by.items()):
        if c != "none" or ("r0", idea, s) not in by:
            continue
        pairs.append({"cmp": f"len{WORD_LIMIT}:none_vs_r0", "source": f"len{WORD_LIMIT}", "control": "none",
                      "treatment": "r0", "idea": idea, "field": a["field"], "sample": s,
                      "ctl_rec": a, "trt_rec": by[("r0", idea, s)]})
    jobs = [(p, o) for p in pairs for o in ("CT", "TC")
            if f"{p['cmp']}|{p['idea']}|{p['sample']}|{o}" not in judged]
    print(f"{len(jobs)} judgments to run ({len(judged)} done)", flush=True)

    def go(job):
        p, o = job
        if cost() > BUDGET:
            return None
        rec = xj.judge_one(p, o, levels[p["idea"]])
        append(rec)
        if "error" not in rec:
            judged[rec["key"]] = rec
        print(f"  {rec['key'][:60]:60s} {rec.get('winner_side', 'ERR'):9s} ${cost():.2f}", flush=True)

    with ThreadPoolExecutor(xj.WORKERS) as ex:
        list(ex.map(go, jobs))


# ---- statistics ------------------------------------------------------------------------
def report(held: list[dict], drafts: dict, judged: dict) -> dict:
    ids = [i["id"] for i in held]
    per = defaultdict(lambda: defaultdict(list))
    words = defaultdict(list)
    crit = defaultdict(lambda: defaultdict(list))
    for r in drafts.values():
        per[r["cond"]][r["idea"]].append(r["score"])
        words[r["cond"]].append(r["words"])
        for k, v in r["scores"].items():
            crit[r["cond"]][k].append(v)
    common = [i for i in ids if per["none"][i] and per["r0"][i]]
    m_none = [sum(per["none"][i]) / len(per["none"][i]) for i in common]
    m_r0 = [sum(per["r0"][i]) / len(per["r0"][i]) for i in common]
    wil = rsi.wilcoxon_exact(m_r0, m_none)
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731

    by_pair = defaultdict(dict)
    for r in judged.values():
        by_pair[(r["idea"], r["sample"])][r["order"]] = r
    w = l = t = 0  # noqa: E741
    longer_trt = 0
    gaps = []
    for (_, _), v in by_pair.items():
        if len(v) != 2:
            continue
        a, b = v["CT"]["winner_side"], v["TC"]["winner_side"]
        res = a if (a == b and a != "tie") else "tie"
        w += res == "treatment"
        l += res == "control"
        t += res == "tie"
        wt, wc = v["CT"]["words_treatment"], v["CT"]["words_control"]
        longer_trt += wt > wc
        gaps.append(abs(wt - wc) / max(wt, wc))
    n_pairs = w + l + t
    res = {
        "question": "With both arms drafted under the same word limit, do round-one rules still raise the "
                    "Grok reviewer's score, and does a cross-family judge prefer the rules drafts?",
        "word_limit": WORD_LIMIT, "samples_per_idea": SAMPLES, "length_note": LENGTH_NOTE.strip(),
        "n_rules_r0": 16, "ideas": len(common),
        "grok": {
            "mean_none": mean([x for i in common for x in per["none"][i]]),
            "mean_r0": mean([x for i in common for x in per["r0"][i]]),
            "gain": round(sum(m_r0) / len(m_r0) - sum(m_none) / len(m_none), 3) if common else None,
            "ideas_up": sum(a > b for a, b in zip(m_r0, m_none)),
            "wilcoxon": wil,
            "per_criterion_gain": {k: round(mean(crit["r0"][k]) - mean(crit["none"][k]), 3)
                                   for k in rsi.CRITERIA if crit["r0"][k] and crit["none"][k]},
        },
        "words": {"mean_none": mean(words["none"]), "mean_r0": mean(words["r0"]),
                  "max_none": max(words["none"], default=None), "max_r0": max(words["r0"], default=None)},
        "judge": {
            "model": xj.JUDGE_MODEL, "pairs": n_pairs, "r0_wins": w, "none_wins": l, "ties": t,
            "sign_test_p": xj.sign_test(w, l), "wilson95_r0_win_rate": xj.wilson(w, w + l),
            "r0_draft_longer_in_pairs": longer_trt,
            "mean_relative_length_gap": round(sum(gaps) / len(gaps), 3) if gaps else None,
        },
        "cost_usd_estimate": round(cost(), 4),
        "_state": {"cost_before": round(cost(), 6)},
    }
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("grok", "words", "judge", "cost_usd_estimate")}, indent=1))
    return res


def main() -> None:
    global _before
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if OUT_JSON.exists():
        _before = json.loads(OUT_JSON.read_text()).get("_state", {}).get("cost_before", 0.0)
    held = [rsi.load_idea(r, p, f, "heldout") for r, p, f in rsi.HELDOUT]
    levels = {i["id"]: i["level"] for i in held}
    rules = round_one_rules()
    drafts, judged = load_done()
    if args.report:
        report(held, drafts, judged)
        return
    rsi.ensure_gates(held)
    assert all(i["gates"] for i in held)
    if args.pilot:
        for cond, rr in (("none", []), ("r0", rules)):
            rec = run_one(held[0], rr, cond, 99)
            print(cond, {k: rec.get(k) for k in ("score", "words", "audit_total", "seconds", "error")})
        print(f"pilot cost ~${cost():.4f}")
        return
    run_drafts(held, rules, drafts)
    run_judge(drafts, levels, judged)
    report(held, drafts, judged)


if __name__ == "__main__":
    main()
