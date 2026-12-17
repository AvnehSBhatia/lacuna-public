"""Does Lacuna's self-improvement loop work? A closed-loop, offline measurement.

The loop under test: an outside review of a drafted proposal is distilled
(stages.distill_guardrails) into domain-general rules (guardrails.py), and every
later proposal is drafted and self-audited with those rules. Here we close the
loop with a fixed, harsh LLM reviewer standing in for the outside reviewer:

  round k (0..3): draft TRAIN ideas with the rules learned so far -> review ->
                  distill new rules (real distiller, real dedupe/cap logic,
                  against a temporary GUARDRAILS_PATH).
  after round k:  draft HELD-OUT ideas (other fields) with those rules and have
                  the same reviewer score them blind (it never sees the rules,
                  the round, the gates or the self-audit).
  references:     held-out drafts with no learned rules, with the 22 seed rules,
                  and with the production learned list (if read beforehand into
                  eval/results/rsi_prod_rules.json).

Inputs are the team's saved runs (runs/*/state.json): the idea, its stored deep
dive and dataset research, its source paper and stored gates. Nothing is
searched: every non-model network call raises. Model calls only.

Usage:
  .venv/bin/python eval/rsi.py --pilot       # one held-out draft + review, prints tokens
  .venv/bin/python eval/rsi.py               # full run (resumable; skips finished records)
  .venv/bin/python eval/rsi.py --report      # recompute stats from eval/results/rsi.jsonl

Outputs: eval/results/rsi.jsonl (one line per draft+review), eval/results/rsi.json
(split, rules after each round, summary statistics), eval/results/rsi_gates.json
(gates computed once per idea that had none stored; reused by every condition).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
OUT_JSONL = RESULTS / "rsi.jsonl"
OUT_JSON = RESULTS / "rsi.json"
GATES_CACHE = RESULTS / "rsi_gates.json"
PROD_RULES = RESULTS / "rsi_prod_rules.json"

# ---- isolation: never touch production storage or the real rule store --------
_TMP = Path(tempfile.mkdtemp(prefix="lacuna-rsi-"))
os.environ["LACUNA_STORAGE"] = "local"
os.environ["LACUNA_GUARDRAILS_PATH"] = str(_TMP / "guardrails.json")
os.environ["LACUNA_TELEMETRY"] = "0"
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from lacuna import config, guardrails, prior_work, stages, storage  # noqa: E402
from lacuna.arxiv_client import ArxivFetcher, Paper  # noqa: E402
from lacuna.llm import LLMClient, LLMError  # noqa: E402

assert not storage.REMOTE, "storage.REMOTE must be False"
assert guardrails.GUARDRAILS_PATH == _TMP / "guardrails.json", "guardrails must point at a temp file"

# ---- no search: only the model endpoint may be reached ----------------------
_ALLOWED_HOST = urlparse(config.AZURE_ENDPOINT).hostname
_orig_request = requests.sessions.Session.request


def _guarded_request(self, method, url, *a, **kw):
    if urlparse(url).hostname != _ALLOWED_HOST:
        raise RuntimeError(f"rsi.py: blocked non-model network call to {urlparse(url).hostname}")
    return _orig_request(self, method, url, *a, **kw)


requests.sessions.Session.request = _guarded_request


def _no_search(*a, **kw):
    raise RuntimeError("rsi.py: search is disabled; use stored inputs only")


stages.search_arxiv_many = _no_search
stages.research_datasets = _no_search
stages.deep_dive = _no_search
prior_work.gather = _no_search
ArxivFetcher.search = _no_search

# ---- fixed settings (set before any run; not tuned on held-out results) ------
REVIEW_TEMPERATURE = 0.2
SAMPLES_HELDOUT = 2
ROUNDS = 4  # 0..3
PRICE_IN, PRICE_OUT = 0.20, 0.50  # $ per million tokens, Grok 4.1 Fast list price
BUDGET = 6.0
WORKERS = 8
CRITERIA = ["feasibility", "falsifiability", "baselines", "evaluation_validity", "data_honesty", "timeline"]

REVIEWER_SYSTEM = (
    "You are a demanding research mentor reviewing a student's research proposal before "
    "they are allowed to start. You have watched many student projects fail and you know "
    "why. Be harsh and specific. Scores are integers 1-10: 10 means an experienced "
    "principal investigator would approve it unchanged; 5 means serious but fixable flaws; "
    "1-2 means the criterion is essentially unmet. Most student proposals deserve 3-6. Do "
    "not reward length, confident tone or jargon; reward only substance a reader can check. "
    "Respond as strict JSON."
)
REVIEWER_USER = (
    "The student's stated resources: {profile}\n\n"
    "PROPOSAL:\n{text}\n\n"
    "Judge six criteria:\n"
    "- feasibility: can this student finish it with the stated budget, hardware, hours and "
    "skills? Is the compute and data arithmetic right?\n"
    "- falsifiability: is there one precise claim that could turn out false, with a "
    "threshold and a kill condition fixed in advance?\n"
    "- baselines: are the comparisons strong, simple and fair, the real competition a "
    "skeptic would demand?\n"
    "- evaluation_validity: does the metric measure the claim, independent of the training "
    "signal, with a proper held-out or generalization split and enough samples to tell a "
    "real effect from noise?\n"
    "- data_honesty: does the data exist and is it accessible today? Are its properties "
    "stated truthfully, with unknowns marked?\n"
    "- timeline: is the week-by-week plan realistic, with the riskiest step early and slack "
    "for failure?\n\n"
    "First write the review: 150-300 words, the most serious problems first, each concrete "
    "enough that the student knows what to fix. Then score.\n"
    'Return JSON: {{"review": "...", "scores": {{"feasibility": n, "falsifiability": n, '
    '"baselines": n, "evaluation_validity": n, "data_honesty": n, "timeline": n}}}}'
)

# ---- split by field: TRAIN = aerodynamics + RL; HELD-OUT = every other field ---
# (run id, unique prefix of the idea text, field)
TRAIN = [
    ("02210b43", "Address the dependence on a limited dataset", "aerodynamics"),
    ("6b7bfd7e", "Condition the airfoil diffusion model on both lift and drag", "aerodynamics"),
    ("8668c33c", "Replace the standard denoising diffusion model backbone with a flow-matching", "aerodynamics"),
    ("b03a42d4", "Address the limitation of relying on predefined design parameters", "aerodynamics"),
    ("0fa5dfab", "Extend the paper's CFD", "aerodynamics"),
    ("d03911db", "Combine PyramidTNT", "hypersonics / fluid surrogates"),
    ("53f168d7", "Address the limitation of handling only dynamics gap", "reinforcement learning"),
    ("53f168d7", "Implement the completion of the skill synthesis policy", "reinforcement learning"),
]
HELDOUT = [
    ("2144615e", "design via a dual quaternion", "medical devices"),
    ("45e6e05e", "Extend the paper's Scientific Machine Learning", "batteries"),
    ("en_bats", "Use the public bat flight", "animal behaviour"),
    ("en_slm", "Train a small language model", "language models"),
    ("hi_cough", "", "health audio (Hindi question)"),
    ("zh_demo1", "", "air pollution sensing (Chinese question)"),
    ("38580e90", "Implement and compare the combination of self-supervised", "object detection"),
    ("38580e90", "Address the high pretraining cost", "object detection"),
    ("fcb4e8ac", "Extend the survey by implementing a diffusion-based", "object detection"),
]


def _fix_mojibake(s: str) -> str:
    try:
        fixed = s.encode("latin-1").decode("utf-8")
        return fixed if fixed != s else s
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def load_idea(run: str, prefix: str, field: str, split: str) -> dict:
    state = json.loads((ROOT / "runs" / run / "state.json").read_text())
    art = state["artifacts"]
    keys = [k for k in art.get("deep_dives", {}) if k in art.get("dataset_research", {}) and k.startswith(prefix)]
    assert len(keys) == 1, (run, prefix, len(keys))
    key = keys[0]
    source = None
    for idea in art.get("ideas", []):
        if idea.get("summary") == key and idea.get("source_paper_id"):
            for p in art.get("papers", []):
                if p["arxiv_id"] == idea["source_paper_id"]:
                    source = p
            break
    return {
        "id": f"{run}:{key[:24]}",
        "run": run,
        "field": field,
        "split": split,
        "level": state.get("level") or "undergraduate",
        "idea_text": _fix_mojibake(key),
        "novelty": art["deep_dives"][key],
        "dataset_research": art["dataset_research"][key].get("excerpts") or "",
        "source_paper": source,
        "gates": art.get("gates", {}).get(key),
    }


def _paper(d: dict | None) -> Paper | None:
    if not d:
        return None
    p = Paper(d["arxiv_id"], d["title"], d["abstract"], d.get("authors", []), d.get("url", ""))
    p.source, p.venue = d.get("source", "arxiv"), d.get("venue", "arXiv")
    p.year, p.citations = d.get("year"), d.get("citations", 0)
    return p


# ---- token accounting ----------------------------------------------------------
_tok_lock = threading.Lock()
TOKENS = {"in": 0, "out": 0}


def _on_usage(tin: int, tout: int) -> None:
    with _tok_lock:
        TOKENS["in"] += tin
        TOKENS["out"] += tout


def cost() -> float:
    return (TOKENS["in"] * PRICE_IN + TOKENS["out"] * PRICE_OUT) / 1e6


_tls = threading.local()


def main_client() -> LLMClient:
    """Lacuna's default drafting client (LACUNA_MAIN_MODEL); its reviewer peer
    (LACUNA_REVIEW_MODEL) is made by stages._review_client exactly as in production."""
    if getattr(_tls, "main", None) is None:
        _tls.main = LLMClient(model=None, on_usage=_on_usage)
        _tls.main.output_language = None  # English drafts, so one reviewer reads all of them
    return _tls.main


def reviewer_client() -> LLMClient:
    if getattr(_tls, "rev", None) is None:
        _tls.rev = LLMClient(model=config.REVIEW_MODEL or "grok-4-1-fast-reasoning", on_usage=_on_usage)
        _tls.rev.output_language = None
    return _tls.rev


# ---- the three operations --------------------------------------------------------
def ensure_gates(ideas: list[dict]) -> None:
    cache = json.loads(GATES_CACHE.read_text()) if GATES_CACHE.exists() else {}
    todo = [i for i in ideas if not i["gates"] and i["id"] not in cache]

    def one(idea):
        return idea["id"], stages.run_gates(main_client(), idea["idea_text"], idea["level"], idea["novelty"])

    if todo:
        with ThreadPoolExecutor(WORKERS) as ex:
            for iid, g in ex.map(one, todo):
                cache[iid] = g
        GATES_CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    for i in ideas:
        if not i["gates"]:
            i["gates"] = cache.get(i["id"])
            i["gates_source"] = "computed once by rsi.py"
        else:
            i.setdefault("gates_source", "stored in run")


def draft(idea: dict, rules: list[str]) -> dict:
    return stages.draft_proposal(
        main_client(), idea["idea_text"], idea["novelty"], idea["level"],
        source_paper=_paper(idea["source_paper"]),
        dataset_research=idea["dataset_research"],
        learned_guardrails=rules or None,
        gates=idea["gates"],
        with_audit=True,
    )


def proposal_text(p: dict) -> str:
    return "\n\n".join(
        f"## {k.replace('_', ' ').title()}\n{str(p.get(k, '')).strip()}" for k in stages.PROPOSAL_SECTIONS
    )


def review(idea: dict, p: dict) -> dict:
    profile = stages.LEVEL_PROFILES.get(idea["level"], stages.LEVEL_PROFILES["undergraduate"])
    user = REVIEWER_USER.format(profile=profile, text=proposal_text(p))
    out = reviewer_client().chat_json(REVIEWER_SYSTEM, user, temperature=REVIEW_TEMPERATURE,
                                      required_keys=["review", "scores"])
    raw = out.get("scores") if isinstance(out.get("scores"), dict) else {}
    scores = {c: stages._clamp_int(raw.get(c), 1, 10) for c in CRITERIA}
    return {"review": str(out.get("review", "")).strip(), "scores": scores,
            "score": sum(scores.values()) / len(CRITERIA)}


def run_one(idea: dict, rules: list[str], phase: str, cond: str, sample: int) -> dict:
    t0 = time.time()
    for attempt in range(2):
        try:
            p = draft(idea, rules)
            r = review(idea, p)
            break
        except LLMError as exc:
            if attempt:
                return {"key": f"{phase}|{cond}|{idea['id']}|{sample}", "error": str(exc)[:300]}
    text = proposal_text(p)
    audit = (p.get("meta") or {}).get("audit")
    return {
        "key": f"{phase}|{cond}|{idea['id']}|{sample}",
        "phase": phase, "cond": cond, "idea": idea["id"], "field": idea["field"], "sample": sample,
        "n_rules": len(rules), "score": r["score"], "scores": r["scores"], "review": r["review"],
        "audit_total": audit.get("total") if audit else None,
        "words": len(text.split()), "chars": len(text),
        "proposal": {k: p.get(k, "") for k in stages.PROPOSAL_SECTIONS},
        "seconds": round(time.time() - t0, 1),
    }


# ---- persistence -------------------------------------------------------------------
_out_lock = threading.Lock()


def load_done() -> dict[str, dict]:
    done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if "error" not in rec:
                    done[rec["key"]] = rec
    return done


def append(rec: dict) -> None:
    with _out_lock:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_batch(jobs: list[tuple], done: dict) -> list[dict]:
    """jobs: (idea, rules, phase, cond, sample). Returns records in job order."""
    todo = [j for j in jobs if f"{j[2]}|{j[3]}|{j[0]['id']}|{j[4]}" not in done]
    if cost() > BUDGET:
        raise SystemExit(f"budget reached (${cost():.2f}); stopping before {len(todo)} jobs")

    def go(j):
        rec = run_one(*j)
        append(rec)
        if "error" not in rec:
            done[rec["key"]] = rec
        print(f"  {rec['key'][:70]:70s} score={rec.get('score', 'ERR')} "
              f"audit={rec.get('audit_total')} words={rec.get('words')} ${cost():.2f}", flush=True)
        return rec

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(go, todo))
    return [done.get(f"{j[2]}|{j[3]}|{j[0]['id']}|{j[4]}") for j in jobs]


# ---- statistics ------------------------------------------------------------------
def bootstrap_ci(values: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def wilcoxon_exact(x: list[float], y: list[float]) -> dict:
    """Two-sided exact Wilcoxon signed-rank test (zeros dropped, ties mid-ranked).

    Pass UNROUNDED per-idea means. Each score is a mean of integers, so true ties
    are exact; differences are compared after rounding to 9 decimals, which
    removes float noise (~1e-15) without merging distinct values (the smallest
    possible gap is 1/(6*samples)). The null distribution is enumerated over all
    2^n sign assignments of the mid-ranks, so it is exact under ties.
    """
    d = [round(a - b, 9) for a, b in zip(x, y)]
    d = [v for v in d if v != 0.0]
    n = len(d)
    if n == 0:
        return {"n": 0, "W_plus": 0.0, "p": 1.0}
    mags = sorted(abs(v) for v in d)
    rank_of = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and mags[j + 1] == mags[i]:
            j += 1
        rank_of[mags[i]] = (i + j) / 2 + 1
        i = j + 1
    ranks = [rank_of[abs(v)] for v in d]
    w_plus = sum(r for r, v in zip(ranks, d) if v > 0)
    expected = sum(ranks) / 2
    obs = abs(w_plus - expected)
    extreme = 0
    for mask in range(1 << n):
        w = sum(ranks[i] for i in range(n) if mask >> i & 1)
        if abs(w - expected) >= obs - 1e-9:
            extreme += 1
    return {"n": n, "W_plus": w_plus, "p": extreme / (1 << n), "n_tied_ranks": n - len(rank_of)}


def summarize(records: list[dict], ideas: list[dict], conds: list[str], phase: str) -> dict:
    ids = [i["id"] for i in ideas]
    out = {}
    for c in conds:
        recs = [r for r in records if r and r["phase"] == phase and r["cond"] == c]
        if not recs:
            continue
        per_idea = {}
        for iid in ids:
            rs = [r for r in recs if r["idea"] == iid]
            if rs:
                per_idea[iid] = {
                    "score": sum(r["score"] for r in rs) / len(rs),
                    "words": sum(r["words"] for r in rs) / len(rs),
                    "audit": (sum(r["audit_total"] for r in rs if r["audit_total"] is not None)
                              / max(1, sum(r["audit_total"] is not None for r in rs))),
                    "samples": [r["score"] for r in rs],
                }
        vals = [v["score"] for v in per_idea.values()]
        crit = {k: round(sum(r["scores"][k] for r in recs) / len(recs), 2) for k in CRITERIA}
        within = [abs(v["samples"][0] - v["samples"][1]) for v in per_idea.values() if len(v["samples"]) >= 2]
        lo, hi = bootstrap_ci(vals)
        out[c] = {
            "n_drafts": len(recs), "n_ideas": len(vals),
            "mean_score": round(sum(vals) / len(vals), 3), "ci95": [round(lo, 3), round(hi, 3)],
            "per_criterion": crit,
            "mean_words": round(sum(v["words"] for v in per_idea.values()) / len(per_idea), 1),
            "mean_self_audit_30": round(sum(v["audit"] for v in per_idea.values()) / len(per_idea), 2),
            "mean_abs_gap_between_2_samples": round(sum(within) / len(within), 3) if within else None,
            "n_rules": recs[0]["n_rules"],
            "per_idea": {k: round(v["score"], 3) for k, v in per_idea.items()},
            "_per_idea_raw": {k: v["score"] for k, v in per_idea.items()},  # for paired tests; not written
        }
    return out


def paired(summary: dict, a: str, b: str) -> dict | None:
    if a not in summary or b not in summary:
        return None
    key = "_per_idea_raw" if "_per_idea_raw" in summary[a] and "_per_idea_raw" in summary[b] else "per_idea"
    common = [k for k in summary[a][key] if k in summary[b][key]]
    x = [summary[a][key][k] for k in common]
    y = [summary[b][key][k] for k in common]
    diffs = [p - q for p, q in zip(x, y)]
    lo, hi = bootstrap_ci(diffs, seed=1)
    res = wilcoxon_exact(x, y)
    res.update({"mean_diff": round(sum(diffs) / len(diffs), 3), "diff_ci95": [round(lo, 3), round(hi, 3)],
                "ideas_up": sum(d > 0 for d in diffs), "ideas_down": sum(d < 0 for d in diffs)})
    return res


# ---- main ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    train = [load_idea(r, p, f, "train") for r, p, f in TRAIN]
    held = [load_idea(r, p, f, "heldout") for r, p, f in HELDOUT]
    seed_rules = [g["rule"] for g in json.loads(config.GUARDRAILS_SEED.read_text())]
    prod_rules = [g["rule"] for g in json.loads(PROD_RULES.read_text())] if PROD_RULES.exists() else None

    if args.pilot:
        ensure_gates(held[:1])
        rec = run_one(held[0], [], "pilot", "none", 0)
        print(json.dumps({k: rec.get(k) for k in ("score", "scores", "audit_total", "words", "seconds")}))
        print("review:", rec.get("review", "")[:1200])
        print(f"tokens in={TOKENS['in']} out={TOKENS['out']} cost=${cost():.4f}")
        return

    done = load_done()
    state = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    rounds_rules: dict[str, list[dict]] = state.get("rules_after_round", {})

    if not args.report:
        ensure_gates(train + held)
        # Start from NO learned rules (built-in prompt guardrails only).
        guardrails.GUARDRAILS_PATH.write_text("[]")
        if rounds_rules:
            last = max(rounds_rules, key=int)
            guardrails.GUARDRAILS_PATH.write_text(json.dumps(rounds_rules[last]))

        held_jobs = lambda rules, cond: [(i, rules, "heldout", cond, s) for i in held for s in range(SAMPLES_HELDOUT)]  # noqa: E731
        run_batch(held_jobs([], "none"), done)
        for k in range(ROUNDS):
            if str(k) in rounds_rules:
                continue
            rules = guardrails.rules()
            print(f"round {k}: drafting {len(train)} train ideas with {len(rules)} rules  ${cost():.2f}", flush=True)
            recs = run_batch([(i, rules, "train", f"r{k}", 0) for i in train], done)
            for rec in recs:  # distill sequentially, in a fixed order, as reviews would arrive
                if rec is None:
                    continue
                new = stages.distill_guardrails(main_client(), rec["review"], guardrails.rules())
                guardrails.add(new, learned_from=f"rsi r{k} {rec['idea']}")
            rounds_rules[str(k)] = guardrails.load()
            state["rules_after_round"] = rounds_rules
            OUT_JSON.write_text(json.dumps(state, indent=1, ensure_ascii=False))
            print(f"round {k}: {len(rounds_rules[str(k)])} rules after distilling", flush=True)
            run_batch(held_jobs([g["rule"] for g in rounds_rules[str(k)]], f"r{k}"), done)
        run_batch(held_jobs(seed_rules, "seed22"), done)
        if prod_rules:
            run_batch(held_jobs(prod_rules, "production"), done)

    records = list(load_done().values())
    conds = ["none", "r0", "r1", "r2", "r3", "seed22", "production"]
    held_sum = summarize(records, held, conds, "heldout")
    train_sum = summarize(records, train, ["r0", "r1", "r2", "r3"], "train")
    for s in train_sum.values():
        s.pop("ci95", None)
    report = {
        "settings": {
            "drafting_model_is_LACUNA_MAIN_MODEL": True,
            "drafting_model": "grok-4-1-fast-non-reasoning" if config.MAIN_MODEL == "grok-4-1-fast-non-reasoning"
            else "LACUNA_MAIN_MODEL",
            # config.is_reasoning_model() matches the substring "reasoning", so it returns True
            # for "grok-4-1-fast-non-reasoning" (a production bug, left as is). Its only effect
            # in llm.py: max_tokens is not sent on drafting calls. The model does not reason.
            "drafting_model_is_reasoning": "non-reasoning" not in (config.MAIN_MODEL or "")
            and config.is_reasoning_model(config.MAIN_MODEL),
            "config_is_reasoning_model_on_drafting_model": config.is_reasoning_model(config.MAIN_MODEL),
            "reviewer_and_distiller_model": "LACUNA_REVIEW_MODEL (grok-4-1-fast-reasoning)"
            if config.REVIEW_MODEL == "grok-4-1-fast-reasoning" else "LACUNA_REVIEW_MODEL",
            "review_temperature": REVIEW_TEMPERATURE, "draft_temperature": 0.4, "self_audit_temperature": 0.3,
            "samples_per_heldout_idea": SAMPLES_HELDOUT, "train_samples_per_round": 1,
            "guardrails_max": config.GUARDRAILS_MAX, "criteria": CRITERIA,
            "reviewer_system": REVIEWER_SYSTEM, "reviewer_user_template": REVIEWER_USER,
            "self_audit": "on (with_audit=True), uses the same learned rules as the draft",
            "output_language": "English for all drafts",
        },
        "split": {
            "train": [{k: i[k] for k in ("id", "field", "level", "gates_source") if k in i} for i in train],
            "heldout": [{k: i[k] for k in ("id", "field", "level", "gates_source") if k in i} for i in held],
        },
        "rules_after_round": rounds_rules,
        "rule_counts": {
            **{f"r{k}": len(v) for k, v in rounds_rules.items()},
            "seed22": len(seed_rules), "production": len(prod_rules) if prod_rules else None,
        },
        "heldout": held_sum,
        "train_in_sample": train_sum,
        "paired_tests": {
            "r3_vs_r0": paired(held_sum, "r3", "r0"),
            "r3_vs_none": paired(held_sum, "r3", "none"),
            "r0_vs_none": paired(held_sum, "r0", "none"),
            "seed22_vs_none": paired(held_sum, "seed22", "none"),
            "production_vs_none": paired(held_sum, "production", "none"),
        },
    }
    if not args.report:
        report["cost_this_invocation"] = {"tokens_in": TOKENS["in"], "tokens_out": TOKENS["out"],
                                          "usd": round(cost(), 3)}
    elif "cost_this_invocation" in state:
        report["cost_this_invocation"] = state["cost_this_invocation"]
    for summ in (held_sum, train_sum):
        for s_ in summ.values():
            s_.pop("_per_idea_raw", None)
    OUT_JSON.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({c: {k: v for k, v in s.items() if k != "per_idea"} for c, s in held_sum.items()}, indent=1))
    print(json.dumps(report["paired_tests"], indent=1))
    print(f"tokens in={TOKENS['in']} out={TOKENS['out']} cost=${cost():.2f}")


if __name__ == "__main__":
    main()
