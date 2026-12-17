"""Cross-family, blind, pairwise re-judging of the saved RSI held-out drafts.

Why: rsi.py / rsi2.py score held-out drafts with Grok 4.1 Fast using a six-criterion
mentor rubric, and the learned rules are distilled from reviews by that same model
with those same criteria. A gain could therefore mean "the loop learned what this
reviewer asks for". This script asks a model from a different family (DeepSeek, via
Lacuna's existing endpoint) a different question, pairwise and blind:
which of two plans is this student more likely to finish and learn from?

Nothing is regenerated: the judge reads the proposal texts stored in
eval/results/rsi2.jsonl and eval/results/rsi.jsonl (rendered exactly as the Grok
reviewer saw them, rsi.proposal_text).

Protocol (fixed before running):
  pairs: for each held-out idea and sample index k
    rsi2: (none_k vs r0_k), (none_k vs r3_k), (r0_k vs r3_k)
    rsi : (none_k vs production_k), (none_k vs r3_k)
  The second condition of each pair is the "treatment" (more learned rules).
  Each pair is judged in BOTH orders (A/B swapped). The judge sees only the
  student's level profile and the two plans as A and B: no rules, rounds or
  conditions. A pair is a treatment win / loss only if both orders pick the same
  draft; anything else (disagreement, either order says tie) is a tie.
  Verdict rule: "confirms" if the Wilson 95% lower bound of the treatment win rate
  (ties excluded) is > 0.5; "contradicts" if the upper bound is < 0.5; otherwise
  "inconclusive". The headline comparison is rsi2 none vs r3.
  Decisive flaws are tagged afterwards into a fixed taxonomy (FLAW_TAGS) by the
  same judge model, seeing only the flaw sentence.

Isolation: importing rsi sets LACUNA_STORAGE=local, a temp guardrail path, and
blocks every non-model network call. Keys are never printed.

Usage:
  .venv/bin/python eval/rsi_xjudge.py --pilot    # one pair, both orders; prints tokens
  .venv/bin/python eval/rsi_xjudge.py            # full run (resumable by key)
  .venv/bin/python eval/rsi_xjudge.py --report   # statistics only (no model calls)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi  # noqa: E402  (LACUNA_STORAGE=local, temp guardrails, non-model network blocked)

import requests  # noqa: E402

from lacuna import config, stages, storage  # noqa: E402

assert not storage.REMOTE, "storage.REMOTE must be False"

RESULTS = rsi.RESULTS
IN_RSI2 = RESULTS / "rsi2.jsonl"
IN_RSI = RESULTS / "rsi.jsonl"
OUT_JSONL = RESULTS / "rsi_xjudge.jsonl"
OUT_JSON = RESULTS / "rsi_xjudge.json"

# ---- fixed settings ----------------------------------------------------------------
JUDGE_MODEL = "DeepSeek-V4.1-Flash"  # deployed on Lacuna's endpoint; not xAI/Grok
REASONING_EFFORT = "high"
TEMPERATURE = 0.0
WORKERS = 8
# Price of DeepSeek-V4.1-Flash on this Azure resource is not published in the repo;
# these are deliberately conservative assumptions used only for the spend cap.
PRICE_IN, PRICE_OUT = 0.30, 1.20  # $ per million tokens (assumed upper bounds)
BUDGET = 4.0
COMPARISONS = [  # (source, control, treatment)
    ("rsi2", "none", "r0"),
    ("rsi2", "none", "r3"),
    ("rsi2", "r0", "r3"),
    ("rsi", "none", "production"),
    ("rsi", "none", "r3"),
]
HEADLINE = "rsi2:none_vs_r3"

JUDGE_SYSTEM = (
    "You are an experienced research mentor. You have supervised many students through "
    "independent research projects and you know which plans get finished and which stall. "
    "You will read two research plans written for the same student. Decide which plan this "
    "student is more likely to finish AND learn something real from. Judge substance only. "
    "Do not prefer a plan because it is longer, more detailed-looking, more confident or "
    "uses more technical vocabulary: a shorter plan that is realistic beats a longer one "
    "that is not, and extra procedure is a cost to the student, not a virtue. Say tie only "
    "if you genuinely cannot separate them. Respond as strict JSON."
)
JUDGE_USER = (
    "The student: {profile}\n\n"
    "=== PLAN A ===\n{a}\n\n"
    "=== PLAN B ===\n{b}\n\n"
    "Which plan is this student more likely to finish and learn from? Then name the single "
    "most decisive flaw of the plan that loses, in one concrete sentence (if tie, the most "
    "decisive flaw the two share).\n"
    'Return JSON: {{"winner": "A" | "B" | "tie", "decisive_flaw": "..."}}'
)

FLAW_TAGS = {
    "scope_too_big": "too ambitious for the student's time, skills or budget overall",
    "compute_cost": "compute, hardware, storage or money arithmetic wrong, missing or unaffordable",
    "data_risk": "data may not exist, be accessible, be as described, or is too small",
    "vague_method": "method underspecified; unclear what the student would actually do",
    "weak_claim": "claim untestable or vague; threshold or kill condition missing or arbitrary",
    "eval_flaw": "metric does not measure the claim, leakage, no proper split, too few samples",
    "baselines": "missing, weak or unfair comparisons",
    "timeline": "unrealistic schedule, risky step too late, no slack",
    "overcomplicated": "too many components, conditions or checks; procedure crowds out the research",
    "little_learning": "too trivial, narrow or predetermined to teach much",
    "skill_mismatch": "needs skills or background the student lacks",
    "other": "none of the above",
}
TAG_SYSTEM = (
    "You label short criticisms of student research plans with one category each. "
    "Respond as strict JSON."
)
TAG_USER = (
    "Categories:\n{cats}\n\nCriticisms (numbered):\n{items}\n\n"
    "Give the single best category for each criticism, in order.\n"
    'Return JSON: {{"labels": ["<category>", ...]}} with exactly {n} labels.'
)
TAG_BATCH = 20

# ---- client --------------------------------------------------------------------------
_tok_lock = threading.Lock()
TOKENS = {"in": 0, "out": 0}
_cost_before = 0.0


def cost() -> float:
    return _cost_before + (TOKENS["in"] * PRICE_IN + TOKENS["out"] * PRICE_OUT) / 1e6


_tls = threading.local()


def _session() -> requests.Session:
    if getattr(_tls, "s", None) is None:
        _tls.s = requests.Session()
    return _tls.s


def chat_json(system: str, user: str, required: list[str]) -> tuple[dict, int, int]:
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": TEMPERATURE,
        "reasoning_effort": REASONING_EFFORT,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {config.API_KEY}"}
    tin = tout = 0
    last = None
    for attempt in range(4):
        try:
            r = _session().post(config.AZURE_ENDPOINT, headers=headers, json=payload, timeout=300)
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}"
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code != 200:
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(3 * (attempt + 1))
            continue
        body = r.json()
        u = body.get("usage") or {}
        tin += int(u.get("prompt_tokens") or 0)
        tout += int(u.get("completion_tokens") or 0)
        with _tok_lock:
            TOKENS["in"] += int(u.get("prompt_tokens") or 0)
            TOKENS["out"] += int(u.get("completion_tokens") or 0)
        text = (body["choices"][0]["message"].get("content") or "").strip()
        text = stages_strip(text)
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            last = f"bad json: {text[:120]}"
            continue
        if all(k in out for k in required):
            return out, tin, tout
        last = f"missing keys: {list(out)}"
    raise RuntimeError(last or "judge call failed")


def stages_strip(text: str) -> str:
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    i, j = text.find("{"), text.rfind("}")
    return text[i:j + 1] if i >= 0 and j > i else text


# ---- data -----------------------------------------------------------------------------
def load_drafts() -> tuple[dict, dict]:
    """{(source, cond, idea, sample): record}, {idea_id: level}."""
    drafts = {}
    for source, path in (("rsi2", IN_RSI2), ("rsi", IN_RSI)):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("phase") != "heldout" or "error" in rec:
                continue
            if not isinstance(rec.get("proposal"), dict) or not any(rec["proposal"].values()):
                raise SystemExit(f"{source}: draft text not stored for {rec['key']}; not regenerating")
            drafts[(source, rec["cond"], rec["idea"], rec["sample"])] = rec
    levels = {}
    for run, prefix, field in rsi.HELDOUT:
        idea = rsi.load_idea(run, prefix, field, "heldout")
        levels[idea["id"]] = idea["level"]
    return drafts, levels


def build_pairs(drafts: dict) -> list[dict]:
    pairs = []
    for source, ctl, trt in COMPARISONS:
        keys = sorted({(i, s) for (src, c, i, s) in drafts if src == source and c == ctl})
        for idea, s in keys:
            a, b = drafts.get((source, ctl, idea, s)), drafts.get((source, trt, idea, s))
            if a is None or b is None:
                continue
            pairs.append({"cmp": f"{source}:{ctl}_vs_{trt}", "source": source, "control": ctl,
                          "treatment": trt, "idea": idea, "field": a["field"], "sample": s,
                          "ctl_rec": a, "trt_rec": b})
    return pairs


def load_done() -> tuple[dict, dict]:
    judged, tags = {}, {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "error" in rec:
                continue
            if rec.get("kind") == "judgment":
                judged[rec["key"]] = rec
            elif rec.get("kind") == "flaw_tag":
                tags[rec["key"]] = rec
    return judged, tags


_out_lock = threading.Lock()


def append(rec: dict) -> None:
    with _out_lock:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def judge_one(pair: dict, order: str, level: str) -> dict:
    key = f"{pair['cmp']}|{pair['idea']}|{pair['sample']}|{order}"
    profile = stages.LEVEL_PROFILES.get(level, stages.LEVEL_PROFILES["undergraduate"])
    ctl_text = rsi.proposal_text(pair["ctl_rec"]["proposal"])
    trt_text = rsi.proposal_text(pair["trt_rec"]["proposal"])
    a_cond, b_cond = (pair["control"], pair["treatment"]) if order == "CT" else (pair["treatment"], pair["control"])
    a, b = (ctl_text, trt_text) if order == "CT" else (trt_text, ctl_text)
    t0 = time.time()
    try:
        out, tin, tout = chat_json(JUDGE_SYSTEM, JUDGE_USER.format(profile=profile, a=a, b=b),
                                   ["winner", "decisive_flaw"])
    except Exception as exc:  # noqa: BLE001
        return {"kind": "judgment", "key": key, "error": str(exc)[:300]}
    w = str(out.get("winner", "")).strip().strip('"').upper()
    w = "tie" if w not in ("A", "B") else w
    win_cond = {"A": a_cond, "B": b_cond}.get(w, "tie")
    side = "tie" if win_cond == "tie" else ("treatment" if win_cond == pair["treatment"] else "control")
    return {
        "kind": "judgment", "key": key, "cmp": pair["cmp"], "source": pair["source"],
        "control": pair["control"], "treatment": pair["treatment"], "idea": pair["idea"],
        "field": pair["field"], "sample": pair["sample"], "level": level,
        "order": order, "A": a_cond, "B": b_cond, "winner_raw": w, "winner_cond": win_cond,
        "winner_side": side, "decisive_flaw": str(out.get("decisive_flaw", "")).strip(),
        "words_control": pair["ctl_rec"]["words"], "words_treatment": pair["trt_rec"]["words"],
        "grok_control": pair["ctl_rec"]["score"], "grok_treatment": pair["trt_rec"]["score"],
        "model": JUDGE_MODEL, "reasoning_effort": REASONING_EFFORT,
        "tokens_in": tin, "tokens_out": tout, "seconds": round(time.time() - t0, 1),
    }


def run_judgments(pairs: list[dict], levels: dict, judged: dict) -> None:
    jobs = [(p, o) for p in pairs for o in ("CT", "TC")
            if f"{p['cmp']}|{p['idea']}|{p['sample']}|{o}" not in judged]
    print(f"{len(jobs)} judgments to run ({len(judged)} already done)", flush=True)

    def go(job):
        p, o = job
        if cost() > BUDGET:
            return None
        rec = judge_one(p, o, levels[p["idea"]])
        append(rec)
        if "error" not in rec:
            judged[rec["key"]] = rec
        print(f"  {rec['key'][:70]:70s} {rec.get('winner_side', 'ERR'):9s} ${cost():.3f}", flush=True)
        return rec

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(go, jobs))


def run_tags(judged: dict, tags: dict) -> None:
    todo = [r for k, r in sorted(judged.items()) if k not in tags and r["decisive_flaw"]]
    cats = "\n".join(f"- {k}: {v}" for k, v in FLAW_TAGS.items())
    batches = [todo[i:i + TAG_BATCH] for i in range(0, len(todo), TAG_BATCH)]

    def go(batch):
        if cost() > BUDGET:
            return
        items = "\n".join(f"{i + 1}. {r['decisive_flaw']}" for i, r in enumerate(batch))
        try:
            out, _, _ = chat_json(TAG_SYSTEM, TAG_USER.format(cats=cats, items=items, n=len(batch)), ["labels"])
        except Exception as exc:  # noqa: BLE001
            print("  tag batch failed:", str(exc)[:120])
            return
        labels = out.get("labels") or []
        if len(labels) != len(batch):
            print(f"  tag batch returned {len(labels)} labels for {len(batch)}; skipping")
            return
        for r, lab in zip(batch, labels):
            lab = str(lab).strip()
            rec = {"kind": "flaw_tag", "key": r["key"], "tag": lab if lab in FLAW_TAGS else "other"}
            append(rec)
            tags[r["key"]] = rec

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(go, batches))
    print(f"tagged {len(tags)} flaws; ${cost():.3f}")


# ---- statistics -------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def sign_test(w: int, l: int) -> float | None:  # noqa: E741
    n = w + l
    if n == 0:
        return None
    k = min(w, l)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def summarize(judged: dict, tags: dict) -> dict:
    by_pair = defaultdict(dict)
    for r in judged.values():
        by_pair[(r["cmp"], r["idea"], r["sample"])][r["order"]] = r
    out = {}
    for source, ctl, trt in COMPARISONS:
        cmp = f"{source}:{ctl}_vs_{trt}"
        pairs = {k: v for k, v in by_pair.items() if k[0] == cmp and len(v) == 2}
        if not pairs:
            continue
        w = l = t = 0  # noqa: E741
        flips = strict_reversals = 0
        first_pos = Counter()
        per_idea = defaultdict(int)
        shorter = Counter()
        longer = Counter()
        longer_draft_won = decisive = 0
        grok_agree = grok_n = 0
        pair_rows = []
        for (_, idea, s), v in sorted(pairs.items()):
            a, b = v["CT"]["winner_side"], v["TC"]["winner_side"]
            for r in v.values():
                if r["winner_raw"] in ("A", "B"):
                    first_pos[r["winner_raw"]] += 1
            if a != b:
                flips += 1
                if {a, b} == {"treatment", "control"}:
                    strict_reversals += 1
            res = a if (a == b and a != "tie") else "tie"
            wt, wc = v["CT"]["words_treatment"], v["CT"]["words_control"]
            gt, gc = v["CT"]["grok_treatment"], v["CT"]["grok_control"]
            if res == "treatment":
                w += 1
                per_idea[idea] += 1
            elif res == "control":
                l += 1
                per_idea[idea] -= 1
            else:
                t += 1
                per_idea[idea] += 0
            if res != "tie":
                decisive += 1
                bucket = shorter if wt < wc else longer
                bucket[res] += 1
                longer_won = (res == "treatment") == (wt > wc)
                longer_draft_won += int(longer_won and wt != wc)
                if gt != gc:
                    grok_n += 1
                    grok_agree += int((res == "treatment") == (gt > gc))
            pair_rows.append({"idea": idea, "sample": s, "result": res, "order_CT": a, "order_TC": b,
                              "words_control": wc, "words_treatment": wt,
                              "grok_control": gc, "grok_treatment": gt})
        n_ideas_pos = sum(1 for x in per_idea.values() if x > 0)
        n_ideas_neg = sum(1 for x in per_idea.values() if x < 0)
        n_pairs = len(pairs)
        flaws = {"treatment_lost": Counter(), "control_lost": Counter()}
        examples = {"treatment_lost": [], "control_lost": []}
        for v in pairs.values():
            for r in v.values():
                if r["winner_side"] == "tie":
                    continue
                side = "treatment_lost" if r["winner_side"] == "control" else "control_lost"
                tag = tags.get(r["key"], {}).get("tag", "untagged")
                flaws[side][tag] += 1
                if len(examples[side]) < 4:
                    examples[side].append(r["decisive_flaw"][:300])
        mean_words_t = sum(v["CT"]["words_treatment"] for v in pairs.values()) / n_pairs
        mean_words_c = sum(v["CT"]["words_control"] for v in pairs.values()) / n_pairs
        ci = wilson(w, w + l)
        verdict = ("confirms" if ci and ci[0] > 0.5 else "contradicts" if ci and ci[1] < 0.5 else "inconclusive")
        out[cmp] = {
            "control": ctl, "treatment": trt, "pairs": n_pairs, "judgments": 2 * n_pairs,
            "treatment_wins": w, "treatment_losses": l, "ties": t,
            "treatment_win_rate_excl_ties": round(w / (w + l), 3) if w + l else None,
            "wilson95": ci,
            "sign_test_p_pairs": sign_test(w, l),
            "ideas": len(per_idea), "ideas_net_treatment": n_ideas_pos, "ideas_net_control": n_ideas_neg,
            "ideas_even": len(per_idea) - n_ideas_pos - n_ideas_neg,
            "sign_test_p_ideas": sign_test(n_ideas_pos, n_ideas_neg),
            "per_idea_net": dict(sorted(per_idea.items())),
            "position_bias": {
                "order_changed_verdict_rate": round(flips / n_pairs, 3),
                "strict_reversal_rate": round(strict_reversals / n_pairs, 3),
                "single_judgments_picking_A": first_pos["A"], "single_judgments_picking_B": first_pos["B"],
            },
            "length": {
                "mean_words_control": round(mean_words_c, 1), "mean_words_treatment": round(mean_words_t, 1),
                "treatment_shorter": {"wins": shorter["treatment"], "losses": shorter["control"],
                                      "win_rate": round(shorter["treatment"] / sum(shorter.values()), 3)
                                      if sum(shorter.values()) else None},
                "treatment_longer_or_equal": {"wins": longer["treatment"], "losses": longer["control"],
                                              "win_rate": round(longer["treatment"] / sum(longer.values()), 3)
                                              if sum(longer.values()) else None},
                "longer_draft_won_rate_of_decisive": round(longer_draft_won / decisive, 3) if decisive else None,
            },
            "agreement_with_grok_scores": {
                "decisive_pairs_with_grok_difference": grok_n,
                "same_direction_rate": round(grok_agree / grok_n, 3) if grok_n else None,
            },
            "top_decisive_flaws": {k: c.most_common(5) for k, c in flaws.items()},
            "flaw_examples": examples,
            "verdict": verdict,
            "pairs_detail": pair_rows,
        }
    return out


def report(judged: dict, tags: dict) -> dict:
    stats = summarize(judged, tags)
    head = stats.get(HEADLINE, {})
    hv = head.get("verdict", "not run")
    plain = {
        "confirms": "Yes: the different-family judge also prefers the r3-rules drafts over no-rules drafts.",
        "contradicts": "No: the different-family judge prefers the no-rules drafts over the r3-rules drafts.",
        "inconclusive": "No: the different-family judge does not confirm the gain; its preference between "
                        "no-rules and r3-rules drafts is not distinguishable from chance.",
    }.get(hv, "not run")
    res = {
        "question": "Do learned rules make held-out proposals better in a way a judge from a different model "
                    "family, asked a different question (finish-and-learn, pairwise, blind), also sees?",
        "headline_comparison": HEADLINE,
        "confirms_gain": hv == "confirms",
        "plain_answer": plain,
        "judge": {"model": JUDGE_MODEL, "family": "DeepSeek (not xAI/Grok)", "endpoint": "Lacuna's existing endpoint",
                  "reasoning_effort": REASONING_EFFORT, "temperature": TEMPERATURE,
                  "system_prompt": JUDGE_SYSTEM, "user_prompt": JUDGE_USER},
        "protocol": {
            "comparisons": [f"{s}:{c}_vs_{t}" for s, c, t in COMPARISONS],
            "treatment": "second condition of each pair (more learned rules)",
            "orders": "each pair judged twice, A/B swapped; a pair is a win/loss only if both orders pick the "
                      "same draft, otherwise tie",
            "verdict_rule": "confirms if Wilson95 lower bound of treatment win rate (ties excluded) > 0.5; "
                            "contradicts if upper bound < 0.5; else inconclusive",
            "per_idea_sign_test": "net = treatment wins - losses over the idea's samples; sign test over ideas "
                                  "with nonzero net",
            "position_bias": "order_changed_verdict_rate = fraction of pairs whose two orders gave different "
                             "verdicts (incl. tie vs win); strict_reversal_rate = one order picked each draft",
            "length_check": "win rate split by whether the treatment draft has fewer words than the control",
            "flaw_tags": FLAW_TAGS,
            "inputs": ["eval/results/rsi2.jsonl", "eval/results/rsi.jsonl"],
            "drafts_regenerated": False,
        },
        "comparisons": stats,
        "judgments": len(judged),
        "incomplete_pairs": sorted({k.rsplit("|", 1)[0] for k in judged} - {
            k.rsplit("|", 1)[0] for k in judged if k.rsplit("|", 1)[0] + "|CT" in judged
            and k.rsplit("|", 1)[0] + "|TC" in judged}),
        "incomplete_note": "pairs missing one order (the other order's call failed with ConnectionError on "
                           "3 attempts) are excluded from every statistic",
        "cost_usd_estimate": round(cost(), 4),
        "cost_note": f"tokens priced at assumed ${PRICE_IN}/M in, ${PRICE_OUT}/M out (upper-bound assumption)",
        "judge_tokens_all_runs": {"in": sum(r["tokens_in"] for r in judged.values()),
                                  "out": sum(r["tokens_out"] for r in judged.values())},
        "flaw_tags_done": len(tags),
        "_state": {"cost_before": round(cost(), 6)},
    }
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("\n=== cross-family pairwise judge:", JUDGE_MODEL, "===")
    for cmp, s in stats.items():
        pb, ln = s["position_bias"], s["length"]
        print(f"{cmp:28s} W/L/T {s['treatment_wins']:2d}/{s['treatment_losses']:2d}/{s['ties']:2d}  "
              f"win {s['treatment_win_rate_excl_ties']} CI {s['wilson95']}  p_pairs {s['sign_test_p_pairs']}  "
              f"ideas +{s['ideas_net_treatment']}/-{s['ideas_net_control']} p_ideas {s['sign_test_p_ideas']}  "
              f"order-flip {pb['order_changed_verdict_rate']}  "
              f"win|shorter {ln['treatment_shorter']['win_rate']}  -> {s['verdict']}")
    print("headline:", plain)
    print(f"cost ~${cost():.3f} (assumed prices)")
    return res


def main() -> None:
    global _cost_before
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if OUT_JSON.exists():
        _cost_before = json.loads(OUT_JSON.read_text()).get("_state", {}).get("cost_before", 0.0)
    drafts, levels = load_drafts()
    pairs = build_pairs(drafts)
    print(f"{len(pairs)} pairs from stored drafts; ideas {len(levels)}")
    judged, tags = load_done()
    if args.report:
        report(judged, tags)
        return
    if args.pilot:
        p = next(x for x in pairs if x["cmp"] == HEADLINE)
        for o in ("CT", "TC"):
            r = judge_one(p, o, levels[p["idea"]])
            print(json.dumps({k: r.get(k) for k in ("key", "A", "B", "winner_raw", "winner_side",
                                                    "decisive_flaw", "tokens_in", "tokens_out", "seconds",
                                                    "error")}, ensure_ascii=False))
        print(f"pilot cost ~${cost():.4f}; projected full ~${cost() / 2 * 2 * len(pairs):.2f}")
        return
    run_judgments(pairs, levels, judged)
    run_tags(judged, tags)
    report(judged, tags)


if __name__ == "__main__":
    main()
