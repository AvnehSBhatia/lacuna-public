"""RSI3: a pre-registered, powered test of whether review-loop rules make proposals better
for judges from model families other than the drafter's. Plan: eval/RSI3_PREREG.md.

Design (fixed in the pre-registration):
  rules:   the 16 rules accepted in rsi2 round 0 (eval/results/rsi2.json), learned without
           any idea used here.
  ideas:   every idea in eval/data/{ideas,controls,controls_same,venue_ideas}.jsonl that passes
           the fixed field filters (no physics.flu-dyn, no cs.RO, no RL/fluid keywords): N = 184.
  context: idea text, level "undergraduate", gates computed once per idea (stages.run_gates,
           with recheck) and shared by both arms. No novelty findings, source paper or dataset
           excerpts in either arm.
  arms:    "none" (no learned rules) and "rules" (the 16 rules). Both drafted by rsi.draft
           (LACUNA_MAIN_MODEL, self-audit on) under the same 600-word limit
           (rsi_lenmatch.draft_limited / LENGTH_NOTE). One draft per arm per idea.
  judges:  DeepSeek-V4.1-Flash (Lacuna endpoint) and Claude Opus 5.5, prompts
           rsi_xjudge.JUDGE_SYSTEM / JUDGE_USER, each pair in both orders.
  primary: per judge, +1/-1 only if both orders pick the same draft, else 0; pair score =
           sum over the two judges; exact two-sided binomial test on decided pairs (score != 0),
           Wilson 95% interval. Confirmed iff p < 0.05 and share favouring rules > 0.5.
  secondary (exploratory): each judge alone, Grok in-family reviewer scores, length analyses,
           by source, position bias, judge agreement.

Isolation: importing rsi sets LACUNA_STORAGE=local, a temp guardrail path, and blocks every
non-model `requests` call. The Anthropic key is read from a local .env file (as rsi_cjudge.py)
and never printed or stored.

Usage:
  .venv/bin/python eval/rsi3.py --list      # print the idea set (no model calls)
  .venv/bin/python eval/rsi3.py --pilot     # 2 excluded ideas end to end; prints cost per idea
  .venv/bin/python eval/rsi3.py             # full run (resumable by record key)
  .venv/bin/python eval/rsi3.py --report    # recompute eval/results/rsi3.json from the jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi  # noqa: E402  (LACUNA_STORAGE=local, temp guardrails, non-model network blocked)
import rsi_lenmatch as lm  # noqa: E402  (the shared length limit, applied only inside drafting calls)
import rsi_xjudge as xj  # noqa: E402  (judge prompts and the DeepSeek client)

from lacuna import config, stages, storage  # noqa: E402
from lacuna.llm import LLMError  # noqa: E402

assert not storage.REMOTE, "storage.REMOTE must be False"

ROOT = rsi.ROOT
DATA = ROOT / "eval" / "data"
RESULTS = rsi.RESULTS
OUT_JSONL = RESULTS / "rsi3.jsonl"
OUT_JSON = RESULTS / "rsi3.json"
RSI2_JSON = RESULTS / "rsi2.json"
KEY_FILE = Path.home() / "Code" / "safe-aaai" / "robust" / ".env"

# ---- fixed settings (pre-registered) ---------------------------------------------------
SEED = 2027
LEVEL = "undergraduate"
WORD_LIMIT = lm.WORD_LIMIT  # 600
BUDGET = 60.0
EXCLUDED_CATS = {"physics.flu-dyn", "cs.RO"}
EXCLUDE_RE = re.compile(r"reinforcement|\bRL\b|reward|polic(y|ies)|airfoil|aerodynam|hypersonic|fluid|turbulen|\bCFD\b|navier",
                        re.I)
DS_MODEL, DS_EFFORT = xj.JUDGE_MODEL, xj.REASONING_EFFORT  # DeepSeek-V4.1-Flash, high, temperature 0
CL_MODEL, CL_EFFORT = "claude-opus-5-5", "high"
PRICE = {  # $ per million tokens (in, out)
    "grok": (rsi.PRICE_IN, rsi.PRICE_OUT),  # list price, as rsi.py
    "deepseek": (xj.PRICE_IN, xj.PRICE_OUT),  # assumed upper bound, as rsi_xjudge.py
    "claude": (4.0, 20.0),  # Claude Opus 5.5 list price
}
JUDGES = ("deepseek", "claude")
ORDERS = ("NR", "RN")  # NR: A = none, B = rules
DRAFT_WORKERS, JUDGE_WORKERS = 24, 16
SCHEMA = {
    "type": "object",
    "properties": {"winner": {"type": "string", "enum": ["A", "B", "tie"]},
                   "decisive_flaw": {"type": "string"}},
    "required": ["winner", "decisive_flaw"],
    "additionalProperties": False,
}


# ---- ideas -------------------------------------------------------------------------------
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def all_ideas() -> tuple[list[dict], list[dict]]:
    """(study ideas in processing order, pilot ideas). Deterministic."""
    papers = {p["arxiv_id"]: p for p in _jsonl(DATA / "papers.jsonl")}
    venue_papers = {p["openalex_id"]: p for p in _jsonl(DATA / "venue_papers.jsonl")}
    ideas, pilot = [], []
    for r in _jsonl(DATA / "ideas.jsonl"):
        p = papers[r["arxiv_id"]]
        item = {"id": f"bench:{r['arxiv_id']}", "source": "benchmark", "field": p["category"],
                "split_in_benchmark": p.get("split"), "idea_text": r["idea_en"]}
        if p["category"] in EXCLUDED_CATS or EXCLUDE_RE.search(r["idea_en"]):
            if p["category"] == "physics.flu-dyn" and p.get("split") == "dev":
                pilot.append(item)
            continue
        ideas.append(item)
    for fname, src, prefix in (("controls.jsonl", "control_cross", "ctrl"), ("controls_same.jsonl", "control_same", "same")):
        for r in _jsonl(DATA / fname):
            cats = [papers.get(r["method_from"], {}).get("category"), papers.get(r["problem_from"], {}).get("category")]
            if None in cats or set(cats) & EXCLUDED_CATS or EXCLUDE_RE.search(r["idea_en"]):
                continue
            ideas.append({"id": f"{prefix}:{r['control_id']}", "source": src, "field": cats[1],
                          "method_field": cats[0], "idea_text": r["idea_en"]})
    for r in _jsonl(DATA / "venue_ideas.jsonl"):
        if EXCLUDE_RE.search(r["idea_en"]):
            continue
        ideas.append({"id": f"venue:{r['openalex_id']}", "source": "venue",
                      "field": venue_papers[r["openalex_id"]]["field"], "idea_text": r["idea_en"]})
    ideas.sort(key=lambda i: i["id"])
    random.Random(SEED).shuffle(ideas)
    pilot.sort(key=lambda i: i["id"])
    return ideas, pilot[:2]


def fixed_rules() -> list[str]:
    st = json.loads(RSI2_JSON.read_text())["_state"]["rounds"]["0"]
    rules = [r["rule"] for r in st["accepted_rules"]]
    assert len(rules) == 16, len(rules)
    return rules


# ---- token accounting (per thread, so each record carries its own tokens) -----------------
_tl = threading.local()
_orig_on_usage = rsi._on_usage


def _on_usage(tin: int, tout: int) -> None:
    _orig_on_usage(tin, tout)
    _tl.tin = getattr(_tl, "tin", 0) + tin
    _tl.tout = getattr(_tl, "tout", 0) + tout


rsi._on_usage = _on_usage  # rsi's clients are created lazily per thread and look this name up then


def _tl_tokens() -> tuple[int, int]:
    return getattr(_tl, "tin", 0), getattr(_tl, "tout", 0)


def price(model: str, tin: int, tout: int) -> float:
    a, b = PRICE[model]
    return (tin * a + tout * b) / 1e6


# ---- persistence ----------------------------------------------------------------------------
_lock = threading.Lock()
_spent = {"usd": 0.0}


def load_records() -> dict[str, dict]:
    done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done[r["key"]] = r
    return done


def all_cost() -> float:
    total = 0.0
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                total += json.loads(line).get("cost_usd", 0.0)  # failed calls cost money too
    return total


def append(rec: dict) -> None:
    with _lock:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        _spent["usd"] += rec.get("cost_usd", 0.0)


# ---- operations -------------------------------------------------------------------------------
def gates_job(idea: dict, tag: str) -> dict:
    key = f"{tag}gates|{idea['id']}"
    t0, (a0, b0) = time.time(), _tl_tokens()
    g = stages.run_gates(rsi.main_client(), idea["idea_text"], LEVEL, None)
    a1, b1 = _tl_tokens()
    rec = {"kind": "gates", "key": key, "idea": idea["id"], "tokens_in": a1 - a0, "tokens_out": b1 - b0,
           "cost_usd": price("grok", a1 - a0, b1 - b0), "seconds": round(time.time() - t0, 1)}
    if g is None:
        rec["error"] = "run_gates returned None"
    else:
        rec["gates"] = g
    return rec


def draft_job(idea: dict, gates: dict, arm: str, rules: list[str], tag: str) -> dict:
    key = f"{tag}draft|{arm}|{idea['id']}"
    ctx = {"idea_text": idea["idea_text"], "novelty": None, "level": LEVEL, "source_paper": None,
           "dataset_research": "", "gates": gates}
    t0, (a0, b0) = time.time(), _tl_tokens()
    p = r = None
    err = None
    for attempt in range(2):
        try:
            p = lm.draft_limited(ctx, rules if arm == "rules" else [])
            r = rsi.review(ctx, p)
            err = None
            break
        except LLMError as exc:
            err = str(exc)[:300]
    a1, b1 = _tl_tokens()
    rec = {"kind": "draft", "key": key, "idea": idea["id"], "arm": arm, "source": idea["source"],
           "field": idea["field"], "n_rules": len(rules) if arm == "rules" else 0, "word_limit": WORD_LIMIT,
           "tokens_in": a1 - a0, "tokens_out": b1 - b0, "cost_usd": price("grok", a1 - a0, b1 - b0),
           "seconds": round(time.time() - t0, 1)}
    if err:
        rec["error"] = err
        return rec
    text = rsi.proposal_text(p)
    audit = (p.get("meta") or {}).get("audit")
    rec.update({"words": len(text.split()), "chars": len(text),
                "grok_score": r["score"], "grok_scores": r["scores"], "grok_review": r["review"],
                "audit_total": audit.get("total") if audit else None,
                "working_idea": (p.get("meta") or {}).get("working_idea"),
                "proposal": {k: p.get(k, "") for k in stages.PROPOSAL_SECTIONS}})
    return rec


# ---- judges -------------------------------------------------------------------------------------
_anthropic = None


def _claude():
    global _anthropic
    if _anthropic is None:
        import anthropic
        key = None
        for line in KEY_FILE.read_text().splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
        if not key:
            raise SystemExit("ANTHROPIC_API_KEY not found in the key file")
        _anthropic = anthropic.Anthropic(api_key=key, max_retries=4, timeout=600)
    return _anthropic


def claude_json(system: str, user: str) -> tuple[dict, int, int]:
    """Same call as rsi_cjudge.claude_json (no refusal fallback: it would swap the judge)."""
    r = _claude().messages.create(
        model=CL_MODEL, max_tokens=16000, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": CL_EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    tin, tout = r.usage.input_tokens, r.usage.output_tokens
    if r.stop_reason == "refusal":
        raise RuntimeError(f"refusal: {getattr(r.stop_details, 'category', None)}|{tin}|{tout}")
    if r.stop_reason == "max_tokens":
        raise RuntimeError(f"max_tokens|{tin}|{tout}")
    text = next(b.text for b in r.content if b.type == "text")
    return json.loads(text), tin, tout


def judge_job(judge: str, idea: dict, order: str, none_rec: dict, rules_rec: dict, tag: str) -> dict:
    key = f"{tag}judge|{judge}|{idea['id']}|{order}"
    a_arm, b_arm = ("none", "rules") if order == "NR" else ("rules", "none")
    text = {"none": rsi.proposal_text(none_rec["proposal"]), "rules": rsi.proposal_text(rules_rec["proposal"])}
    profile = stages.LEVEL_PROFILES.get(LEVEL)
    user = xj.JUDGE_USER.format(profile=profile, a=text[a_arm], b=text[b_arm])
    t0 = time.time()
    out, tin, tout, err = None, 0, 0, None
    for attempt in range(2):
        try:
            if judge == "deepseek":
                out, tin, tout = xj.chat_json(xj.JUDGE_SYSTEM, user, ["winner", "decisive_flaw"])
            else:
                out, tin, tout = claude_json(xj.JUDGE_SYSTEM, user)
            err = None
            break
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:240]}"
            time.sleep(5)
    rec = {"kind": "judgment", "key": key, "judge": judge, "idea": idea["id"], "order": order,
           "A": a_arm, "B": b_arm, "model": DS_MODEL if judge == "deepseek" else CL_MODEL,
           "effort": DS_EFFORT if judge == "deepseek" else CL_EFFORT,
           "tokens_in": tin, "tokens_out": tout, "cost_usd": price(judge, tin, tout),
           "seconds": round(time.time() - t0, 1)}
    if err:
        rec["error"] = err
        return rec
    w = str(out.get("winner", "")).strip().strip('"').upper()
    w = w if w in ("A", "B") else "tie"
    rec.update({"winner_raw": w, "winner_arm": {"A": a_arm, "B": b_arm}.get(w, "tie"),
                "decisive_flaw": str(out.get("decisive_flaw", "")).strip()})
    return rec


# ---- runner -------------------------------------------------------------------------------------
def run_jobs(jobs: list[tuple], done: dict, workers: int, label: str) -> None:
    """jobs: (key, fn, args). Skips done keys; stops starting new jobs past the budget."""
    todo = [j for j in jobs if j[0] not in done]
    print(f"{label}: {len(todo)} to run ({len(jobs) - len(todo)} done)  ${_spent['usd']:.2f}", flush=True)
    n_ok = n_err = 0

    def go(job):
        nonlocal n_ok, n_err
        if _spent["usd"] > BUDGET:
            return
        rec = job[1](*job[2])
        append(rec)
        with _lock:
            if "error" in rec:
                n_err += 1
                print(f"  ERROR {rec['key'][:70]} {rec['error'][:120]}", flush=True)
            else:
                done[rec["key"]] = rec
                n_ok += 1
            if (n_ok + n_err) % 20 == 0:  # progress only; no outcomes are printed
                print(f"  {label}: {n_ok} ok, {n_err} errors  ${_spent['usd']:.2f}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, todo))
    print(f"{label}: finished, {n_ok} ok, {n_err} errors  ${_spent['usd']:.2f}", flush=True)
    if _spent["usd"] > BUDGET:
        raise SystemExit(f"budget ${BUDGET} reached; stopping (log a deviation)")


def run_all(ideas: list[dict], rules: list[str], tag: str) -> dict:
    done = load_records()
    run_jobs([(f"{tag}gates|{i['id']}", gates_job, (i, tag)) for i in ideas], done, DRAFT_WORKERS, f"{tag}gates")
    ready = [i for i in ideas if f"{tag}gates|{i['id']}" in done]
    jobs = []
    for i in ready:
        g = done[f"{tag}gates|{i['id']}"]["gates"]
        for arm in ("none", "rules"):
            jobs.append((f"{tag}draft|{arm}|{i['id']}", draft_job, (i, g, arm, rules, tag)))
    run_jobs(jobs, done, DRAFT_WORKERS, f"{tag}drafts")
    jobs = []
    for i in ideas:
        n, r = done.get(f"{tag}draft|none|{i['id']}"), done.get(f"{tag}draft|rules|{i['id']}")
        if not (n and r):
            continue
        for o in ORDERS:
            for j in JUDGES:
                jobs.append((f"{tag}judge|{j}|{i['id']}|{o}", judge_job, (j, i, o, n, r, tag)))
    run_jobs(jobs, done, JUDGE_WORKERS, f"{tag}judgments")
    return done


# ---- statistics ---------------------------------------------------------------------------------
def binom_two_sided(k: int, n: int) -> float | None:
    """Exact two-sided binomial test against p = 0.5 (sum of outcomes no more likely than k)."""
    if n == 0:
        return None
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(x for x in pmf if x <= pmf[k] * (1 + 1e-9)))


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def wilcoxon_normal(diffs: list[float]) -> dict:
    """Two-sided Wilcoxon signed-rank, normal approximation with tie correction (zeros dropped)."""
    d = [round(x, 9) for x in diffs if round(x, 9) != 0.0]
    n = len(d)
    if n == 0:
        return {"n": 0, "p": 1.0}
    mags = sorted(abs(x) for x in d)
    rank_of, i, ties = {}, 0, []
    while i < n:
        j = i
        while j + 1 < n and mags[j + 1] == mags[i]:
            j += 1
        rank_of[mags[i]] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    w_plus = sum(rank_of[abs(x)] for x in d if x > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties) / 48
    z = (w_plus - mu) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"n": n, "W_plus": w_plus, "z": round(z, 3), "p": p}


def logistic(xs: list[float], ys: list[int]) -> dict | None:
    """y ~ b0 + b1 * x by Newton-Raphson; Wald standard errors."""
    n = len(xs)
    if n < 5 or len(set(ys)) < 2:
        return None
    b0 = b1 = 0.0
    for _ in range(50):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(b0 + b1 * x)))
            g0 += y - p
            g1 += (y - p) * x
            w = p * (1 - p)
            h00 += w
            h01 += w * x
            h11 += w * x * x
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return None
        s0 = (h11 * g0 - h01 * g1) / det
        s1 = (-h01 * g0 + h00 * g1) / det
        b0, b1 = b0 + s0, b1 + s1
        if abs(s0) + abs(s1) < 1e-10:
            break
    se0, se1 = math.sqrt(h11 / det), math.sqrt(h00 / det)
    p0 = math.erfc(abs(b0 / se0) / math.sqrt(2))
    return {"n": n, "intercept": round(b0, 4), "intercept_se": round(se0, 4), "intercept_p": round(p0, 4),
            "p_rules_at_equal_length": round(1 / (1 + math.exp(-b0)), 4),
            "slope_log_length_ratio": round(b1, 4), "slope_se": round(se1, 4),
            "slope_p": round(math.erfc(abs(b1 / se1) / math.sqrt(2)), 4)}


def pair_results(recs: dict, ideas: list[dict], tag: str = "") -> list[dict]:
    rows = []
    for i in ideas:
        n, r = recs.get(f"{tag}draft|none|{i['id']}"), recs.get(f"{tag}draft|rules|{i['id']}")
        if not (n and r):
            continue
        row = {"idea": i["id"], "source": i["source"], "field": i["field"],
               "words_none": n["words"], "words_rules": r["words"],
               "grok_none": n["grok_score"], "grok_rules": r["grok_score"], "judges": {}, "missing": []}
        for j in JUDGES:
            js = {o: recs.get(f"{tag}judge|{j}|{i['id']}|{o}") for o in ORDERS}
            if any(v is None for v in js.values()):
                row["missing"].append(j)
                res = 0
                sides = {o: (v["winner_arm"] if v else None) for o, v in js.items()}
            else:
                sides = {o: v["winner_arm"] for o, v in js.items()}
                a, b = sides["NR"], sides["RN"]
                res = (1 if a == "rules" else -1) if (a == b and a != "tie") else 0
            row["judges"][j] = {"result": res, "NR": sides["NR"], "RN": sides["RN"],
                                "picked_A": [js[o]["winner_raw"] == "A" for o in ORDERS if js[o]],
                                "picked_B": [js[o]["winner_raw"] == "B" for o in ORDERS if js[o]]}
        row["score"] = sum(row["judges"][j]["result"] for j in JUDGES)
        rows.append(row)
    return rows


def sign_summary(results: list[int]) -> dict:
    w, l = sum(x > 0 for x in results), sum(x < 0 for x in results)  # noqa: E741
    t = len(results) - w - l
    return {"pairs": len(results), "favour_rules": w, "favour_none": l, "ties": t,
            "share_rules_of_decided": round(w / (w + l), 4) if w + l else None,
            "wilson95": wilson(w, w + l), "p_exact_two_sided": binom_two_sided(w, w + l)}


def report(ideas: list[dict], rules: list[str]) -> dict:
    recs = load_records()
    rows = pair_results(recs, ideas)
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    median = lambda xs: sorted(xs)[len(xs) // 2] if xs else None  # noqa: E731

    prim = sign_summary([r["score"] for r in rows])
    p = prim["p_exact_two_sided"]
    share = prim["share_rules_of_decided"]
    if p is not None and p < 0.05 and share > 0.5:
        verdict = "confirmed"
    elif p is not None and p < 0.05 and share < 0.5:
        verdict = "reversed (judges prefer drafts without rules)"
    else:
        verdict = "null (no detectable difference)"
    prim.update({"statistic": "k = decided pairs with pair score > 0; exact two-sided binomial vs 0.5",
                 "score_distribution": dict(sorted(Counter(r["score"] for r in rows).items())),
                 "pairs_with_a_missing_judge": sum(bool(r["missing"]) for r in rows),
                 "missing_judge_rule": "a judge whose judgment failed after retries (all were Claude refusals) "
                                       "counts as a tie for that pair (pre-registered)",
                 "sensitivity_excluding_pairs_with_a_missing_judge": sign_summary(
                     [r["score"] for r in rows if not r["missing"]]),
                 "verdict": verdict, "confirms_gain": verdict == "confirmed"})

    per_judge = {j: sign_summary([r["judges"][j]["result"] for r in rows]) for j in JUDGES}
    for j in JUDGES:
        js = [v for v in recs.values() if v.get("kind") == "judgment" and v["judge"] == j and not v["key"].startswith("pilot")]
        per_judge[j]["single_judgments"] = len(js)
        per_judge[j]["single_picked_A"] = sum(v["winner_raw"] == "A" for v in js)
        per_judge[j]["single_picked_B"] = sum(v["winner_raw"] == "B" for v in js)
        per_judge[j]["single_tie"] = sum(v["winner_raw"] == "tie" for v in js)
        per_judge[j]["single_picked_rules"] = sum(v["winner_arm"] == "rules" for v in js)
        per_judge[j]["single_picked_none"] = sum(v["winner_arm"] == "none" for v in js)
        per_judge[j]["order_disagreement_rate"] = round(
            sum(r["judges"][j]["NR"] != r["judges"][j]["RN"] for r in rows) / len(rows), 4) if rows else None
    both = [(r["judges"]["deepseek"]["result"], r["judges"]["claude"]["result"]) for r in rows]
    agree = {"same_pair_result": sum(a == b for a, b in both), "pairs": len(both),
             "rate": round(sum(a == b for a, b in both) / len(both), 4) if both else None,
             "both_decided_and_opposite": sum(a * b < 0 for a, b in both)}

    # in-family reviewer (Grok)
    gd = [r["grok_rules"] - r["grok_none"] for r in rows]
    drafts = [v for v in recs.values() if v.get("kind") == "draft" and not v["key"].startswith("pilot")]
    crit = {c: round(mean([d["grok_scores"][c] for d in drafts if d["arm"] == "rules"])
                     - mean([d["grok_scores"][c] for d in drafts if d["arm"] == "none"]), 3)
            for c in rsi.CRITERIA} if drafts else {}
    grok = {"mean_none": mean([r["grok_none"] for r in rows]), "mean_rules": mean([r["grok_rules"] for r in rows]),
            "mean_diff": mean(gd), "ideas_up": sum(x > 1e-9 for x in gd), "ideas_down": sum(x < -1e-9 for x in gd),
            "ideas_same": sum(abs(x) <= 1e-9 for x in gd), "wilcoxon": wilcoxon_normal(gd),
            "per_criterion_change": crit,
            "self_audit_mean_none": mean([d["audit_total"] for d in drafts if d["arm"] == "none" and d["audit_total"] is not None]),
            "self_audit_mean_rules": mean([d["audit_total"] for d in drafts if d["arm"] == "rules" and d["audit_total"] is not None])}

    # length
    wn, wr = [r["words_none"] for r in rows], [r["words_rules"] for r in rows]
    longer = [r for r in rows if r["words_rules"] > r["words_none"]]
    shorter = [r for r in rows if r["words_rules"] <= r["words_none"]]
    matched = [r for r in rows if abs(r["words_rules"] - r["words_none"]) <= 0.10 * max(r["words_rules"], r["words_none"])]
    lr = {}
    for j in JUDGES:
        dec = [r for r in rows if r["judges"][j]["result"] != 0]
        lr[j] = logistic([math.log(r["words_rules"] / r["words_none"]) for r in dec],
                         [int(r["judges"][j]["result"] > 0) for r in dec])
    dec = [r for r in rows if r["score"] != 0]
    lr["pair_score"] = logistic([math.log(r["words_rules"] / r["words_none"]) for r in dec],
                                [int(r["score"] > 0) for r in dec])
    length = {"words_mean_none": mean(wn), "words_mean_rules": mean(wr),
              "words_median_none": median(wn), "words_median_rules": median(wr),
              "words_max_none": max(wn, default=None), "words_max_rules": max(wr, default=None),
              "over_limit_none": sum(x > WORD_LIMIT for x in wn), "over_limit_rules": sum(x > WORD_LIMIT for x in wr),
              "pairs_rules_longer": len(longer), "pairs": len(rows),
              "mean_relative_gap": mean([abs(a - b) / max(a, b) for a, b in zip(wr, wn)]),
              "primary_when_rules_longer": sign_summary([r["score"] for r in longer]),
              "primary_when_rules_not_longer": sign_summary([r["score"] for r in shorter]),
              "primary_matched_within_10pct": sign_summary([r["score"] for r in matched]),
              "logistic_on_log_length_ratio": lr}

    by_source = {s: sign_summary([r["score"] for r in rows if r["source"] == s])
                 for s in sorted({r["source"] for r in rows})}
    for s in by_source:
        g = [r["grok_rules"] - r["grok_none"] for r in rows if r["source"] == s]
        by_source[s]["grok_mean_diff"] = mean(g)

    # cost. Refused Claude calls were logged with zero tokens; their token counts are in the
    # error text ("refusal: <category>|<in>|<out>"), so they are added here.
    refusal_cost = 0.0
    refusals = Counter()
    for line in OUT_JSONL.read_text().splitlines():
        v = json.loads(line) if line.strip() else {}
        m = re.match(r"RuntimeError: refusal: (\w+)\|(\d+)\|(\d+)", v.get("error", ""))
        if m and v.get("judge") == "claude":
            refusal_cost += price("claude", int(m.group(2)), int(m.group(3)))
            refusals[m.group(1)] += 1

    def cost_of(pred):
        vals = [json.loads(line) for line in OUT_JSONL.read_text().splitlines() if line.strip()] if OUT_JSONL.exists() else []
        return round(sum(v.get("cost_usd", 0.0) for v in vals if pred(v)), 4)
    cost = {"total_usd": round(cost_of(lambda v: True) + refusal_cost, 4),
            "claude_refusal_calls_by_category": dict(refusals),
            "pilot_usd": cost_of(lambda v: v["key"].startswith("pilot")),
            "grok_drafting_reviewing_gates_usd": cost_of(lambda v: v.get("kind") in ("gates", "draft")),
            "deepseek_usd": cost_of(lambda v: v.get("judge") == "deepseek"),
            "claude_usd": cost_of(lambda v: v.get("judge") == "claude"),
            "failed_call_records": sum(1 for line in OUT_JSONL.read_text().splitlines()
                                       if line.strip() and "error" in json.loads(line)),
            "claude_refusals_unrecorded_usd": round(refusal_cost, 4),
            "pricing_per_million": PRICE,
            "note": "Grok at list price; DeepSeek at an assumed upper-bound price; Claude Opus 5.5 at list price"}

    if verdict.startswith("null"):
        lo, hi = prim["wilson95"] or [None, None]
        conclusion = (f"Not confirmed. Across {prim['pairs']} held-out ideas, the two outside judges together favoured "
                      f"the rules draft in {prim['favour_rules']} of {prim['favour_rules'] + prim['favour_none']} "
                      f"decided pairs ({share:.0%}, 95% CI {lo:.0%} to {hi:.0%}, exact p = {p:.2f}). "
                      f"The in-family Grok reviewer's change was {grok['mean_diff']:+.2f} "
                      f"(Wilcoxon p = {grok['wilcoxon']['p']:.3g}).")
    elif verdict == "confirmed":
        conclusion = (f"Confirmed. Across {prim['pairs']} held-out ideas, the two outside judges together favoured the "
                      f"rules draft in {prim['favour_rules']} of {prim['favour_rules'] + prim['favour_none']} decided "
                      f"pairs ({share:.0%}, 95% CI {prim['wilson95'][0]:.0%} to {prim['wilson95'][1]:.0%}, "
                      f"exact p = {p:.3g}).")
    else:
        conclusion = (f"Reversed. The outside judges favoured drafts without rules: rules won {prim['favour_rules']} of "
                      f"{prim['favour_rules'] + prim['favour_none']} decided pairs ({share:.0%}, exact p = {p:.3g}).")

    out = {
        "question": "Under the same word limit, do the fixed review-loop rules make held-out proposals better for "
                    "blind judges from model families other than the drafter's?",
        "preregistration": "eval/RSI3_PREREG.md",
        "conclusion": conclusion,
        "primary": prim,
        "settings": {
            "drafting_model": config.MAIN_MODEL, "review_model_for_gates_audit_and_grok_review": config.REVIEW_MODEL,
            "rules": "rsi2 round 0 accepted set (16 rules), eval/results/rsi2.json", "n_rules": len(rules),
            "rules_text": rules, "level": LEVEL, "word_limit": WORD_LIMIT, "length_note": lm.LENGTH_NOTE.strip(),
            "context": "idea text + level + gates (stages.run_gates with recheck, computed once per idea, shared by "
                       "both arms); no novelty findings, no source paper, no dataset excerpts",
            "self_audit": "on (with_audit=True); rules also passed to the audit in the rules arm",
            "drafts_per_arm_per_idea": 1, "seed": SEED,
            "excluded_categories": sorted(EXCLUDED_CATS), "exclude_regex": EXCLUDE_RE.pattern,
            "judges": {"deepseek": {"model": DS_MODEL, "reasoning_effort": DS_EFFORT, "temperature": xj.TEMPERATURE},
                       "claude": {"model": CL_MODEL, "effort": CL_EFFORT, "output": "json_schema",
                                  "temperature": "API default (not settable)", "refusal_fallback": "none"}},
            "judge_system_prompt": xj.JUDGE_SYSTEM, "judge_user_prompt": xj.JUDGE_USER,
            "grok_reviewer": "rsi.REVIEWER_SYSTEM / REVIEWER_USER, temperature 0.2",
            "budget_usd": BUDGET,
        },
        "ideas": {"n": len(ideas), "pairs_complete": len(rows),
                  "by_source": dict(Counter(i["source"] for i in ideas)),
                  "by_field": dict(Counter(i["field"] for i in ideas))},
        "secondary_exploratory": {
            "per_judge": per_judge, "judge_agreement": agree, "grok_in_family_reviewer": grok,
            "length": length, "by_source": by_source,
        },
        "cost": cost,
        "pairs_detail": [{k: v for k, v in r.items()} for r in rows],
    }
    OUT_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    ideas, pilot = all_ideas()
    rules = fixed_rules()
    if args.list:
        print(len(ideas), dict(Counter(i["source"] for i in ideas)))
        print("pilot:", [p["id"] for p in pilot])
        for i in ideas[:5]:
            print(i["id"], i["field"], i["idea_text"][:100])
        return
    if args.report:
        out = report(ideas, rules)
        show = {k: out[k] for k in ("conclusion", "primary")}
        show["per_judge"] = {j: {k: v for k, v in s.items() if not k.startswith("single")}
                             for j, s in out["secondary_exploratory"]["per_judge"].items()}
        show["grok"] = out["secondary_exploratory"]["grok_in_family_reviewer"]
        show["length"] = {k: v for k, v in out["secondary_exploratory"]["length"].items()}
        show["cost"] = out["cost"]
        print(json.dumps(show, indent=1))
        return
    _spent["usd"] = all_cost()
    if args.pilot:
        t0 = time.time()
        before = _spent["usd"]
        done = run_all(pilot, rules, "pilot")
        spent = _spent["usd"] - before
        recs = [v for k, v in done.items() if k.startswith("pilot")]
        by = defaultdict(float)
        for v in recs:
            by[v.get("judge") or v["kind"]] += v.get("cost_usd", 0.0)
        print(f"pilot: {len(pilot)} ideas, ${spent:.3f} this call, {time.time() - t0:.0f}s; by part "
              f"{ {k: round(x, 4) for k, x in by.items()} }")
        tot = sum(v.get("cost_usd", 0.0) for v in recs)
        print(f"per idea ${tot / max(1, len(pilot)):.3f}; projected for {len(ideas)} ideas "
              f"${tot / max(1, len(pilot)) * len(ideas):.2f}")
        print("words:", [(v["arm"], v["words"]) for v in recs if v["kind"] == "draft"])
        return
    run_all(ideas, rules, "")
    out = report(ideas, rules)
    print("done; pairs complete:", out["ideas"]["pairs_complete"], "cost", out["cost"]["total_usd"])


if __name__ == "__main__":
    main()
