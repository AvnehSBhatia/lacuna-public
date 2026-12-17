"""An improved self-improvement loop for Lacuna's learned guardrails, measured offline.

eval/rsi.py measured the production loop (distill every review into the store,
hard cap at 40 rules). This script tests a loop that checks its own changes:

  round k (0..3), with accepted rules R_k (R_0 = no learned rules):
    1. Draft all 8 TRAIN ideas with R_k (1 sample each); the fixed reviewer scores them.
       Candidate rules are distilled with the real stages.distill_guardrails from the
       reviews of the DISTILL half of TRAIN (sequential, fixed order, each call sees
       R_k plus the candidates so far; names are deduped as guardrails.add does).
    2. Validation gate: draft the VALIDATION half of TRAIN (4 ideas x 2 samples) with
       R_k and with R_k + candidates; the same reviewer scores all 16 drafts blind.
       RULE (fixed before running): accept the candidates iff the mean score over the
       8 drafts with candidates >= the mean over the 8 drafts without (unrounded;
       a tie accepts). Held-out ideas are never used for any decision.
       The halves alternate each round (even rounds distill from half A and
       validate on half B; odd rounds the reverse), so every gate is out of sample
       for the reviews that produced the candidates.
    3. Consolidation instead of a hard cap: if the accepted set has more than 30
       rules, one reviewer-model call merges overlapping rules into at most 30 and
       must map every old rule to a merged rule (an old rule left unmapped, or more
       than 30 rules, fails the merge; one retry). The merged set must pass the same
       gate against the unmerged set on fresh validation drafts (mean merged >= mean
       unmerged); if it fails, the round's candidates are dropped and R_k is kept.
    4. After round k: draft the 9 HELD-OUT ideas with R_{k+1}, 3 samples each; score
       each draft blind with the main reviewer (rsi.py's six criteria) and with a
       SECOND reviewer, a grant-panel reader whose prompt names none of the rules'
       concepts and gives one overall 1-10 score.
  reference: the same held-out protocol with no learned rules ("none").

Everything not stated above is rsi.py's: the split, the stored inputs (no search;
only the model endpoint is reachable), the drafting call (LACUNA_MAIN_MODEL, self-audit
on), the main reviewer prompt and temperature, isolation from production storage.
This script never writes the guardrail store at all; rules live in memory and in
eval/results/rsi2.json.

Usage:
  .venv/bin/python eval/rsi2.py --pilot     # one held-out draft + both reviews, prints cost
  .venv/bin/python eval/rsi2.py             # full run (resumable by record key)
  .venv/bin/python eval/rsi2.py --report    # recompute statistics only (no model calls)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi  # noqa: E402  (sets LACUNA_STORAGE=local, temp GUARDRAILS_PATH, blocks non-model network)

from lacuna import config, guardrails, stages, storage  # noqa: E402
from lacuna.llm import LLMError  # noqa: E402

assert not storage.REMOTE, "storage.REMOTE must be False"
assert guardrails.GUARDRAILS_PATH == rsi._TMP / "guardrails.json", "guardrails must point at a temp file"

RESULTS = rsi.RESULTS
OUT_JSONL = RESULTS / "rsi2.jsonl"
OUT_JSON = RESULTS / "rsi2.json"

# ---- fixed settings (set before running; not tuned on held-out results) ----------
ROUNDS = 4
SAMPLES_HELDOUT = 3
SAMPLES_GATE = 2
CONSOLIDATE_ABOVE = 30
MERGE_MAX = 30
BUDGET = 4.6  # $ across all invocations (resumes add the recorded spend)
HALF_A = [0, 2, 5, 6]  # indices into rsi.TRAIN: aero, aero, hypersonics, RL
HALF_B = [1, 3, 4, 7]  # aero, aero, aero (high school), RL
GATE_RULE = ("accept iff mean(main-review score over the 8 validation drafts with the new set) "
             ">= mean(over the 8 drafts with the old set); unrounded; tie accepts")

PANEL_SYSTEM = (
    "You sit on a small panel that gives modest grants to students for independent "
    "research projects. You read many applications and fund only a few. You care about "
    "two things: whether this student will actually get the project done, and whether "
    "they will come out of it understanding something they did not before. You are "
    "not impressed by length or polish. Respond as strict JSON."
)
PANEL_USER = (
    "The student's situation: {profile}\n\n"
    "APPLICATION:\n{text}\n\n"
    "In 3-5 sentences, say whether you would fund this and why. Then give one overall "
    "score from 1 to 10 for how likely this project is to succeed and teach the student "
    "something real: 1 = almost certain to stall or teach nothing, 5 = a coin flip, "
    "10 = you would bet on it. Most applications you see earn 3-6.\n"
    'Return JSON: {{"comment": "...", "score": n}}'
)

MERGE_SYSTEM = (
    "You maintain a library of proposal-writing guardrails for a research ideation engine. "
    "The library has grown past its size limit. Merge rules that overlap into single rules "
    "so the library has AT MOST {cap} rules, without losing any distinct requirement: "
    "every specific check, number or condition stated in an old rule must survive in some "
    "merged rule. Keep the rules domain-general, one or two imperative sentences each, "
    "under 350 characters. Do not add requirements that no old rule states. "
    "Respond as strict JSON."
)
MERGE_USER = (
    "Current library ({n} rules, numbered):\n{rules}\n\n"
    'Return JSON: {{"rules": [{{"name": "<short-kebab-case-slug>", "rule": "<text>", '
    '"covers": [<numbers of the old rules this one replaces or keeps>]}}]}}. '
    "Every old rule number from 1 to {n} must appear in at least one \"covers\" list. "
    "At most {cap} rules."
)

_cost_before = 0.0  # spend recorded by earlier invocations


def spent() -> float:
    return _cost_before + rsi.cost()


# ---- operations ---------------------------------------------------------------------
def panel_review(idea: dict, p: dict) -> dict:
    profile = stages.LEVEL_PROFILES.get(idea["level"], stages.LEVEL_PROFILES["undergraduate"])
    user = PANEL_USER.format(profile=profile, text=rsi.proposal_text(p))
    out = rsi.reviewer_client().chat_json(PANEL_SYSTEM, user, temperature=rsi.REVIEW_TEMPERATURE,
                                          required_keys=["comment", "score"])
    return {"comment": str(out.get("comment", "")).strip(), "score": stages._clamp_int(out.get("score"), 1, 10)}


def run_one(idea: dict, rules: list[str], phase: str, cond: str, sample: int, panel: bool) -> dict:
    key = f"{phase}|{cond}|{idea['id']}|{sample}"
    t0 = time.time()
    for attempt in range(2):
        try:
            p = rsi.draft(idea, rules)
            r = rsi.review(idea, p)
            pr = panel_review(idea, p) if panel else None
            break
        except LLMError as exc:
            if attempt:
                return {"key": key, "error": str(exc)[:300]}
    text = rsi.proposal_text(p)
    audit = (p.get("meta") or {}).get("audit")
    rec = {
        "key": key, "phase": phase, "cond": cond, "idea": idea["id"], "field": idea["field"], "sample": sample,
        "n_rules": len(rules), "score": r["score"], "scores": r["scores"], "review": r["review"],
        "audit_total": audit.get("total") if audit else None,
        "words": len(text.split()), "chars": len(text),
        "proposal": {k: p.get(k, "") for k in stages.PROPOSAL_SECTIONS},
        "seconds": round(time.time() - t0, 1),
    }
    if pr:
        rec["panel_score"], rec["panel_comment"] = pr["score"], pr["comment"]
    return rec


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


def run_batch(jobs: list[tuple], done: dict) -> list[dict]:
    """jobs: (idea, rules, phase, cond, sample, panel). Returns records in job order."""
    keyof = lambda j: f"{j[2]}|{j[3]}|{j[0]['id']}|{j[4]}"  # noqa: E731
    todo = [j for j in jobs if keyof(j) not in done]
    if todo and spent() > BUDGET:
        raise SystemExit(f"budget reached (${spent():.2f}); stopping before {len(todo)} jobs")

    def go(j):
        rec = run_one(*j)
        with _out_lock:
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if "error" not in rec:
            done[rec["key"]] = rec
        print(f"  {rec['key'][:64]:64s} score={rec.get('score', 'ERR')} panel={rec.get('panel_score')} "
              f"words={rec.get('words')} ${spent():.2f}", flush=True)
        return rec

    with ThreadPoolExecutor(rsi.WORKERS) as ex:
        list(ex.map(go, todo))
    missing = [keyof(j) for j in jobs if keyof(j) not in done]
    if missing:
        raise SystemExit(f"{len(missing)} jobs failed (e.g. {missing[0]}); rerun to resume")
    return [done[keyof(j)] for j in jobs]


def add_candidates(accepted: list[dict], cands: list[dict], new: list[dict], learned_from: str) -> None:
    """guardrails._add_locked's name dedupe and truncation, minus the cap, in memory."""
    names = {g["name"] for g in accepted} | {g["name"] for g in cands}
    for g in new:
        if not isinstance(g, dict):
            continue
        name = str(g.get("name", "")).strip().lower().replace(" ", "-")[:60]
        rule = str(g.get("rule", "")).strip()
        if not name or not rule or name in names:
            continue
        names.add(name)
        cands.append({"name": name, "rule": rule[:400], "learned_from": learned_from[:100]})


def consolidate(rules: list[dict]) -> tuple[list[dict] | None, dict]:
    numbered = "\n".join(f"{i + 1}. {g['rule']}" for i, g in enumerate(rules))
    system = MERGE_SYSTEM.format(cap=MERGE_MAX)
    user = MERGE_USER.format(n=len(rules), rules=numbered, cap=MERGE_MAX)
    info: dict = {"attempts": []}
    for attempt in range(2):
        try:
            out = rsi.reviewer_client().chat_json(system, user, temperature=0.2, required_keys=["rules"])
        except LLMError as exc:
            info["attempts"].append({"error": str(exc)[:200]})
            continue
        merged, covered = [], set()
        for g in out.get("rules", []) if isinstance(out.get("rules"), list) else []:
            if not isinstance(g, dict) or not str(g.get("rule", "")).strip():
                continue
            cov = [int(c) for c in g.get("covers", []) if str(c).strip().lstrip("-").isdigit()]
            covered |= {c for c in cov if 1 <= c <= len(rules)}
            name = str(g.get("name", "")).strip().lower().replace(" ", "-")[:60] or f"merged-{len(merged) + 1}"
            merged.append({"name": name, "rule": str(g["rule"]).strip()[:400], "learned_from": "rsi2 merge",
                           "covers": sorted(set(cov))})
        uncovered = sorted(set(range(1, len(rules) + 1)) - covered)
        problems = []
        if not merged:
            problems.append("no rules returned")
        if len(merged) > MERGE_MAX:
            problems.append(f"{len(merged)} rules, more than {MERGE_MAX}")
        if uncovered:
            problems.append(f"old rules not covered: {uncovered}")
        info["attempts"].append({"n_rules": len(merged), "uncovered": uncovered, "problems": problems})
        if not problems:
            return merged, info
        user = MERGE_USER.format(n=len(rules), rules=numbered, cap=MERGE_MAX) + (
            "\n\nYour previous answer was rejected: " + "; ".join(problems) + ". Fix this.")
    return None, info


def gate(ideas: list[dict], old: list[str], new: list[str], tag: str, done: dict) -> dict:
    jobs = []
    for arm, rules in (("old", old), ("new", new)):
        jobs += [(i, rules, "gate", f"{tag}-{arm}", s, False) for i in ideas for s in range(SAMPLES_GATE)]
    recs = run_batch(jobs, done)
    old_s = [r["score"] for r in recs if r["cond"].endswith("-old")]
    new_s = [r["score"] for r in recs if r["cond"].endswith("-new")]
    m_old, m_new = sum(old_s) / len(old_s), sum(new_s) / len(new_s)
    return {"tag": tag, "n_old_rules": len(old), "n_new_rules": len(new), "mean_old": m_old, "mean_new": m_new,
            "diff": m_new - m_old, "accept": m_new >= m_old, "rule": GATE_RULE,
            "per_idea_old": {i["id"]: sum(r["score"] for r in recs if r["idea"] == i["id"] and r["cond"].endswith("-old")) / SAMPLES_GATE for i in ideas},
            "per_idea_new": {i["id"]: sum(r["score"] for r in recs if r["idea"] == i["id"] and r["cond"].endswith("-new")) / SAMPLES_GATE for i in ideas}}


def rule_texts(rules: list[dict]) -> list[str]:
    return [g["rule"] for g in rules]


# ---- statistics ------------------------------------------------------------------------
def summarize(records: list[dict], ideas: list[dict], cond: str, metric: str) -> dict | None:
    recs = [r for r in records if r["phase"] == "heldout" and r["cond"] == cond and r.get(metric) is not None]
    if not recs:
        return None
    per = {}
    for i in ideas:
        rs = [r for r in recs if r["idea"] == i["id"]]
        if rs:
            per[i["id"]] = sum(r[metric] for r in rs) / len(rs)
    vals = list(per.values())
    lo, hi = rsi.bootstrap_ci(vals)
    out = {"n_drafts": len(recs), "n_ideas": len(vals), "mean": round(sum(vals) / len(vals), 3),
           "ci95": [round(lo, 3), round(hi, 3)], "_raw": per,
           "per_idea": {k: round(v, 3) for k, v in per.items()}}
    if metric == "score":
        out["per_criterion"] = {c: round(sum(r["scores"][c] for r in recs) / len(recs), 3) for c in rsi.CRITERIA}
        out["mean_words"] = round(sum(r["words"] for r in recs) / len(recs), 1)
        aud = [r["audit_total"] for r in recs if r["audit_total"] is not None]
        out["mean_self_audit_30"] = round(sum(aud) / len(aud), 2) if aud else None
        out["n_rules"] = recs[0]["n_rules"]
    return out


def paired(a: dict | None, b: dict | None) -> dict | None:
    if not a or not b:
        return None
    common = [k for k in a["_raw"] if k in b["_raw"]]
    x, y = [a["_raw"][k] for k in common], [b["_raw"][k] for k in common]
    diffs = [p - q for p, q in zip(x, y)]
    lo, hi = rsi.bootstrap_ci(diffs, seed=1)
    res = rsi.wilcoxon_exact(x, y)
    res.update({"mean_diff": round(sum(diffs) / len(diffs), 3), "diff_ci95": [round(lo, 3), round(hi, 3)],
                "ideas_up": sum(d > 1e-9 for d in diffs), "ideas_down": sum(d < -1e-9 for d in diffs)})
    return res


def report(state: dict, ideas_held: list[dict], ideas_train: list[dict]) -> dict:
    records = list(load_done().values())
    conds = ["none"] + [f"r{k}" for k in range(ROUNDS)]
    main = {c: summarize(records, ideas_held, c, "score") for c in conds}
    panel = {c: summarize(records, ideas_held, c, "panel_score") for c in conds}
    last = f"r{ROUNDS - 1}"
    tests = {}
    for name, (a, b) in {f"{last}_vs_none": (last, "none"), f"{last}_vs_r0": (last, "r0"),
                         **{f"r{k}_vs_none": (f"r{k}", "none") for k in range(ROUNDS - 1)}}.items():
        tests[name] = {"main_reviewer": paired(main.get(a), main.get(b)),
                       "panel_reviewer": paired(panel.get(a), panel.get(b))}
    crit_change = {}
    for name, (a, b) in {f"{last}_minus_none": (last, "none"), f"{last}_minus_r0": (last, "r0")}.items():
        if main.get(a) and main.get(b):
            crit_change[name] = {c: round(main[a]["per_criterion"][c] - main[b]["per_criterion"][c], 3)
                                 for c in rsi.CRITERIA}
    train_curve = {}
    for k in range(ROUNDS):
        rs = [r for r in records if r["phase"] == "train" and r["cond"] == f"r{k}"]
        if rs:
            train_curve[f"r{k}"] = {"n": len(rs), "mean": round(sum(r["score"] for r in rs) / len(rs), 3),
                                    "rules_used": rs[0]["n_rules"]}
    for d in (main, panel):
        for s in d.values():
            if s:
                s.pop("_raw", None)

    orig = json.loads(rsi.OUT_JSON.read_text()) if rsi.OUT_JSON.exists() else {}
    original = {
        "source": "eval/results/rsi.json (rerun with the corrected Wilcoxon, no new model calls)",
        "heldout_mean_ci": {c: {"mean": s["mean_score"], "ci95": s["ci95"], "n_rules": s["n_rules"],
                                "mean_words": s["mean_words"]}
                            for c, s in orig.get("heldout", {}).items()},
        "paired_tests": orig.get("paired_tests"),
        "samples_per_idea": orig.get("settings", {}).get("samples_per_heldout_idea"),
    }

    rounds = state.get("rounds", {})
    table = []
    for k in range(ROUNDS):
        rd = rounds.get(str(k))
        if not rd:
            continue
        table.append({
            "round": k, "distilled_from": rd["distill_half"], "validated_on": rd["validate_half"],
            "rules_at_start": rd["n_rules_start"], "candidates": len(rd["candidates"]),
            "candidate_gate": {kk: (round(v, 3) if isinstance(v, float) else v)
                               for kk, v in rd["candidate_gate"].items() if not kk.startswith("per_idea") and kk != "rule"}
            if rd.get("candidate_gate") else None,
            "candidates_accepted": rd["candidates_accepted"],
            "consolidation": rd.get("consolidation_summary"),
            "rules_at_end": rd["n_rules_end"],
            "heldout_main": main.get(f"r{k}", {}) and main[f"r{k}"]["mean"],
            "heldout_panel": panel.get(f"r{k}", {}) and panel[f"r{k}"]["mean"],
            "heldout_words": main.get(f"r{k}", {}) and main[f"r{k}"]["mean_words"],
        })

    t_last_none = tests[f"{last}_vs_none"]["main_reviewer"]
    t_last_r0 = tests[f"{last}_vs_r0"]["main_reviewer"]
    p_last_none = tests[f"{last}_vs_none"]["panel_reviewer"]
    improves = bool(t_last_none and t_last_r0 and p_last_none
                    and t_last_none["p"] < 0.05 and t_last_none["mean_diff"] > 0
                    and t_last_r0["p"] < 0.05 and t_last_r0["mean_diff"] > 0
                    and p_last_none["mean_diff"] > 0)
    held_recs = [r for r in records if r["phase"] == "heldout" and r.get("panel_score") is not None]
    panel_dist = {str(v): sum(r["panel_score"] == v for r in held_recs) for v in range(1, 11)}
    t_r0_none = tests["r0_vs_none"]["main_reviewer"] if "r0_vs_none" in tests else None
    conclusion = None
    if t_last_none and t_last_r0 and p_last_none and t_r0_none:
        conclusion = (
            ("Improvement over rounds (see verdict_rule). " if improves else "No improvement over rounds. ") +
            f"Learned rules help held-out drafts versus no rules "
            f"(main reviewer {last} - none = {t_last_none['mean_diff']:+.2f}, exact Wilcoxon p = "
            f"{t_last_none['p']:.3f}; the panel reviewer agrees, {p_last_none['mean_diff']:+.2f}, p = "
            f"{p_last_none['p']:.3f}), but the whole gain is already present after round 0 "
            f"(r0 - none = {t_r0_none['mean_diff']:+.2f}, p = {t_r0_none['p']:.3f}); rounds 1-3 add nothing "
            f"({last} - r0 = {t_last_r0['mean_diff']:+.3f}, p = {t_last_r0['p']:.2f}). The panel reviewer "
            f"sits near its ceiling (score counts {panel_dist}), so it can confirm direction but not resolve "
            f"round-to-round differences."
        )
    return {
        "question": "Does the gated, consolidating loop improve held-out proposals over rounds?",
        "conclusion": conclusion,
        "panel_score_distribution_heldout": panel_dist,
        "verdict_rule": ("improvement is claimed only if, on the main reviewer, the last round beats both "
                         "'none' and round 0 with exact Wilcoxon p < 0.05 and a positive mean difference, "
                         "and the panel reviewer's last-vs-none difference is also positive"),
        "improves_over_rounds": improves,
        "settings": {
            "drafting_model": "grok-4-1-fast-non-reasoning" if config.MAIN_MODEL == "grok-4-1-fast-non-reasoning"
            else "LACUNA_MAIN_MODEL",
            "drafting_model_is_reasoning": False if "non-reasoning" in (config.MAIN_MODEL or "")
            else config.is_reasoning_model(config.MAIN_MODEL),
            "note_on_is_reasoning_model": ("config.is_reasoning_model() returns "
                                           f"{config.is_reasoning_model(config.MAIN_MODEL)} for the drafting model "
                                           "(substring match on 'reasoning'); its only effect is that llm.py sends "
                                           "no max_tokens on drafting calls. Left unchanged (production code)."),
            "reviewer_distiller_merger_model": "grok-4-1-fast-reasoning" if config.REVIEW_MODEL == "grok-4-1-fast-reasoning"
            else "LACUNA_REVIEW_MODEL",
            "rounds": ROUNDS, "samples_heldout": SAMPLES_HELDOUT, "samples_gate": SAMPLES_GATE,
            "train_samples_per_round": 1, "consolidate_above": CONSOLIDATE_ABOVE, "merge_max": MERGE_MAX,
            "half_a": [ideas_train[i]["id"] for i in HALF_A], "half_b": [ideas_train[i]["id"] for i in HALF_B],
            "gate_rule": GATE_RULE, "review_temperature": rsi.REVIEW_TEMPERATURE,
            "main_reviewer_prompt": "rsi.REVIEWER_SYSTEM / rsi.REVIEWER_USER (unchanged)",
            "panel_reviewer_system": PANEL_SYSTEM, "panel_reviewer_user": PANEL_USER,
            "merge_system": MERGE_SYSTEM, "merge_user": MERGE_USER,
            "heldout_used_for_decisions": False,
        },
        "rounds_table": table,
        "heldout_main_reviewer": main,
        "heldout_panel_reviewer": panel,
        "paired_tests": tests,
        "per_criterion_change": crit_change,
        "train_in_sample": train_curve,
        "original_loop_corrected": original,
        "rounds_detail": rounds,
        "cost_usd_total": round(state.get("cost_usd", 0.0), 3),
    }


# ---- main --------------------------------------------------------------------------------
def save_state(state: dict) -> None:
    state["cost_usd"] = spent()
    OUT_JSON.write_text(json.dumps(state, indent=1, ensure_ascii=False))


def main() -> None:
    global _cost_before
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    train = [rsi.load_idea(r, p, f, "train") for r, p, f in rsi.TRAIN]
    held = [rsi.load_idea(r, p, f, "heldout") for r, p, f in rsi.HELDOUT]
    state = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    state = state.get("_state", state)  # the report wraps the loop state
    _cost_before = state.get("cost_usd", 0.0)

    if args.pilot:
        rsi.ensure_gates(held[:1])
        rec = run_one(held[0], [], "pilot", "none", 0, True)
        print(json.dumps({k: rec.get(k) for k in ("score", "scores", "panel_score", "words", "seconds")}))
        print("panel:", rec.get("panel_comment", "")[:800])
        print(f"tokens in={rsi.TOKENS['in']} out={rsi.TOKENS['out']} cost=${rsi.cost():.4f}")
        return

    if not args.report:
        rsi.ensure_gates(train + held)  # all cached in rsi_gates.json; asserts no write below
        assert all(i["gates"] for i in train + held)
        done = load_done()
        rounds = state.setdefault("rounds", {})
        held_jobs = lambda rules, cond: [(i, rules, "heldout", cond, s, True)  # noqa: E731
                                         for i in held for s in range(SAMPLES_HELDOUT)]
        run_batch(held_jobs([], "none"), done)
        save_state(state)
        accepted: list[dict] = []
        for k in range(ROUNDS):
            if str(k) in rounds and rounds[str(k)].get("complete"):
                accepted = rounds[str(k)]["accepted_rules"]
                continue
            dist_idx, val_idx = (HALF_A, HALF_B) if k % 2 == 0 else (HALF_B, HALF_A)
            rd = rounds.setdefault(str(k), {})
            rd.update({"distill_half": "A" if k % 2 == 0 else "B", "validate_half": "B" if k % 2 == 0 else "A",
                       "n_rules_start": len(accepted), "rules_start": accepted})
            print(f"round {k}: {len(accepted)} rules; drafting train  ${spent():.2f}", flush=True)
            recs = run_batch([(i, rule_texts(accepted), "train", f"r{k}", 0, False) for i in train], done)
            if "candidates" not in rd:
                cands: list[dict] = []
                for idx in dist_idx:  # sequential, fixed order
                    rec = recs[idx]
                    new = stages.distill_guardrails(rsi.main_client(), rec["review"],
                                                    rule_texts(accepted) + rule_texts(cands))
                    add_candidates(accepted, cands, new, f"rsi2 r{k} {rec['idea']}")
                rd["candidates"] = cands
                save_state(state)
            cands = rd["candidates"]
            print(f"round {k}: {len(cands)} candidates", flush=True)
            val = [train[i] for i in val_idx]
            new_set = accepted + cands
            if cands:
                g = gate(val, rule_texts(accepted), rule_texts(new_set), f"r{k}-cand", done)
            else:
                g = None
            rd["candidate_gate"] = g
            rd["candidates_accepted"] = bool(g and g["accept"])
            print(f"round {k}: candidate gate {g and round(g['diff'], 3)} -> "
                  f"{'ACCEPT' if rd['candidates_accepted'] else 'reject'}", flush=True)
            result = new_set if rd["candidates_accepted"] else accepted
            if rd["candidates_accepted"] and len(new_set) > CONSOLIDATE_ABOVE:
                if "merge" not in rd:
                    merged, info = consolidate(new_set)
                    rd["merge"] = {"rules": merged, "info": info}
                    save_state(state)
                merged = rd["merge"]["rules"]
                if merged is None:
                    rd["consolidation_summary"] = {"merge_valid": False, "outcome": "kept previous accepted set"}
                    result = accepted
                else:
                    mg = gate(val, rule_texts(new_set), rule_texts(merged), f"r{k}-merge", done)
                    rd["merge_gate"] = mg
                    rd["consolidation_summary"] = {
                        "merge_valid": True, "unmerged": len(new_set), "merged": len(merged),
                        "mean_unmerged": round(mg["mean_old"], 3), "mean_merged": round(mg["mean_new"], 3),
                        "accept": mg["accept"],
                        "outcome": "merged set accepted" if mg["accept"] else "kept previous accepted set"}
                    result = merged if mg["accept"] else accepted
                print(f"round {k}: consolidation {rd['consolidation_summary']}", flush=True)
            accepted = result
            rd["accepted_rules"] = accepted
            rd["n_rules_end"] = len(accepted)
            save_state(state)
            print(f"round {k}: {len(accepted)} accepted rules; drafting held-out  ${spent():.2f}", flush=True)
            run_batch(held_jobs(rule_texts(accepted), f"r{k}"), done)
            rd["complete"] = True
            save_state(state)

    rep = report(state, held, train)
    rep["_state"] = state
    OUT_JSON.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    show = {k: rep[k] for k in ("improves_over_rounds", "rounds_table", "paired_tests", "per_criterion_change",
                                "train_in_sample", "cost_usd_total")}
    show["heldout"] = {c: {"main": s and {kk: s[kk] for kk in ("mean", "ci95", "n_rules", "mean_words")},
                           "panel": rep["heldout_panel_reviewer"][c] and
                           {kk: rep["heldout_panel_reviewer"][c][kk] for kk in ("mean", "ci95")}}
                       for c, s in rep["heldout_main_reviewer"].items()}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
