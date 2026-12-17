"""A second cross-family blind pairwise judge: Claude Opus 5.5 (Anthropic), same protocol
as eval/rsi_xjudge.py (DeepSeek).

Why: the drafts are written and scored by Grok (xAI). rsi_xjudge.py asked a DeepSeek
judge, which did not confirm the round-one gain. A second judge from a third family
tells us whether that null is about DeepSeek or about the drafts.

Protocol (fixed before running, copied from rsi_xjudge.py unless stated):
  prompts: rsi_xjudge.JUDGE_SYSTEM / JUDGE_USER, unchanged (blind: student profile and
           two plans only; told not to prefer length).
  output:  structured JSON (output_config.format json_schema) instead of free JSON.
  model:   claude-opus-5-5, adaptive thinking, effort "high" (DeepSeek ran reasoning
           effort high). Opus 5.5 rejects temperature, so sampling is the API default;
           DeepSeek ran at temperature 0.
  no refusal fallback: a fallback would silently swap the judge model mid-study, so a
           refusal is recorded as an error and the pair is dropped.
  pairs:   rsi2 none_vs_r0, none_vs_r3, r0_vs_r3 (stored drafts) and len600 none_vs_r0
           (eval/results/rsi_lenmatch.jsonl, both arms under one word limit).
           Each pair in both orders; a pair is a win/loss only when both orders agree.
  stats:   rsi_xjudge.summarize (sign test over pairs, Wilson interval, length split).
The API key is read from a local .env file and never printed.

Usage:
  .venv/bin/python eval/rsi_cjudge.py --pilot
  .venv/bin/python eval/rsi_cjudge.py [--only rsi2|len600]
  .venv/bin/python eval/rsi_cjudge.py --report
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
import rsi_xjudge as xj  # noqa: E402  (imports rsi: local storage, non-model requests blocked)

import anthropic  # noqa: E402

RESULTS = xj.RESULTS
OUT_JSONL = RESULTS / "rsi_cjudge.jsonl"
OUT_JSON = RESULTS / "rsi_cjudge.json"
LEN_JSONL = RESULTS / "rsi_lenmatch.jsonl"
KEY_FILE = Path.home() / "Code" / "safe-aaai" / "robust" / ".env"

MODEL = "claude-opus-5-5"
EFFORT = "high"
PRICE_IN, PRICE_OUT = 4.0, 20.0  # $ per million tokens, Claude Opus 5.5 list price
BUDGET = 15.0
WORKERS = 6
COMPARISONS = [("rsi2", "none", "r0"), ("rsi2", "none", "r3"), ("rsi2", "r0", "r3"), ("len600", "none", "r0")]
SCHEMA = {
    "type": "object",
    "properties": {"winner": {"type": "string", "enum": ["A", "B", "tie"]},
                   "decisive_flaw": {"type": "string"}},
    "required": ["winner", "decisive_flaw"],
    "additionalProperties": False,
}


def _key() -> str:
    for line in KEY_FILE.read_text().splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ANTHROPIC_API_KEY not found in the key file")


_client = anthropic.Anthropic(api_key=_key(), max_retries=4, timeout=600)
_lock = threading.Lock()
_before = 0.0


def cost() -> float:
    return _before + (xj.TOKENS["in"] * PRICE_IN + xj.TOKENS["out"] * PRICE_OUT) / 1e6


def claude_json(system: str, user: str, required: list[str]) -> tuple[dict, int, int]:
    """Drop-in for rsi_xjudge.chat_json."""
    r = _client.messages.create(
        model=MODEL, max_tokens=16000, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    tin, tout = r.usage.input_tokens, r.usage.output_tokens
    with _lock:
        xj.TOKENS["in"] += tin
        xj.TOKENS["out"] += tout
    if r.stop_reason == "refusal":
        raise RuntimeError(f"refusal: {getattr(r.stop_details, 'category', None)}")
    if r.stop_reason == "max_tokens":
        raise RuntimeError("max_tokens")
    text = next(b.text for b in r.content if b.type == "text")
    out = json.loads(text)
    if not all(k in out for k in required):
        raise RuntimeError(f"missing keys: {list(out)}")
    return out, tin, tout


xj.chat_json = claude_json
xj.JUDGE_MODEL = MODEL
xj.REASONING_EFFORT = EFFORT
xj.COMPARISONS = COMPARISONS


def len_drafts() -> dict:
    drafts = {}
    if LEN_JSONL.exists():
        for line in LEN_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("kind") == "draft" and "error" not in r:
                    drafts[("len600", r["cond"], r["idea"], r["sample"])] = r
    return drafts


def load_done() -> dict:
    done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done[r["key"]] = r
    return done


def append(rec: dict) -> None:
    with _lock:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(pairs: list[dict], levels: dict, done: dict) -> None:
    jobs = [(p, o) for p in pairs for o in ("CT", "TC")
            if f"{p['cmp']}|{p['idea']}|{p['sample']}|{o}" not in done]
    print(f"{len(jobs)} judgments to run ({len(done)} done)", flush=True)

    def go(job):
        p, o = job
        if cost() > BUDGET:
            return
        rec = xj.judge_one(p, o, levels[p["idea"]])
        append(rec)
        if "error" not in rec:
            done[rec["key"]] = rec
        print(f"  {rec['key'][:66]:66s} {rec.get('winner_side', 'ERR ' + rec.get('error', '')[:40]):9s} "
              f"${cost():.2f}", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(go, jobs))


def agreement_with_deepseek(done: dict) -> dict:
    ds = {}
    if xj.OUT_JSONL.exists():
        for line in xj.OUT_JSONL.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("kind") == "judgment" and "error" not in r:
                ds[r["key"]] = r["winner_side"]
    lm = RESULTS / "rsi_lenmatch.jsonl"
    if lm.exists():
        for line in lm.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("kind") == "judgment" and "error" not in r:
                ds[r["key"]] = r["winner_side"]

    def pair_result(src: dict, base: str) -> str | None:
        a, b = src.get(base + "|CT"), src.get(base + "|TC")
        if a is None or b is None:
            return None
        return a if (a == b and a != "tie") else "tie"

    cl = {k: v["winner_side"] for k, v in done.items()}
    bases = {k.rsplit("|", 1)[0] for k in cl}
    same = both = 0
    for b in bases:
        x, y = pair_result(cl, b), pair_result(ds, b)
        if x is None or y is None:
            continue
        both += 1
        same += x == y
    return {"pairs_judged_by_both": both, "same_pair_result": same,
            "rate": round(same / both, 3) if both else None}


def report(done: dict) -> dict:
    stats = xj.summarize(done, {})
    for s in stats.values():
        s.pop("pairs_detail", None)
        s.pop("flaw_examples", None)
    res = {
        "judge": {"model": MODEL, "effort": EFFORT, "family": "Anthropic (not xAI, not DeepSeek)",
                  "system_prompt": xj.JUDGE_SYSTEM, "user_prompt": xj.JUDGE_USER,
                  "output": "json_schema structured output", "temperature": "API default (not settable)",
                  "refusal_fallback": "none (would swap the judge)"},
        "comparisons": stats,
        "agreement_with_deepseek": agreement_with_deepseek(done),
        "judgments": len(done),
        "cost_usd": round(cost(), 4),
        "_state": {"cost_before": round(cost(), 6)},
    }
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for cmp, s in stats.items():
        print(f"{cmp:24s} W/L/T {s['treatment_wins']}/{s['treatment_losses']}/{s['ties']}  "
              f"p={s['sign_test_p_pairs']}  ideas +{s['ideas_net_treatment']}/-{s['ideas_net_control']}  "
              f"order-flip {s['position_bias']['order_changed_verdict_rate']}  "
              f"win|longer {s['length']['treatment_longer_or_equal']['win_rate']} "
              f"win|shorter {s['length']['treatment_shorter']['win_rate']}  -> {s['verdict']}")
    print("agreement with DeepSeek:", res["agreement_with_deepseek"], f"cost ${cost():.2f}")
    return res


def main() -> None:
    global _before
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", choices=["rsi2", "len600"])
    args = ap.parse_args()
    if OUT_JSON.exists():
        _before = json.loads(OUT_JSON.read_text()).get("_state", {}).get("cost_before", 0.0)
    drafts, levels = xj.load_drafts()
    drafts = {k: v for k, v in drafts.items() if k[0] == "rsi2"}
    drafts.update(len_drafts())
    pairs = xj.build_pairs(drafts)
    if args.only:
        pairs = [p for p in pairs if p["source"] == args.only]
    done = load_done()
    print(f"{len(pairs)} pairs")
    if args.report:
        report(done)
        return
    if args.pilot:
        p = next(x for x in pairs if x["cmp"] == "rsi2:none_vs_r0")
        for o in ("CT", "TC"):
            r = xj.judge_one(p, o, levels[p["idea"]])
            print(json.dumps({k: r.get(k) for k in ("key", "winner_raw", "winner_side", "decisive_flaw",
                                                    "tokens_in", "tokens_out", "seconds", "error")},
                             ensure_ascii=False))
        print(f"pilot cost ${cost():.4f}; projected per 100 judgments ${cost() / 2 * 100:.2f}")
        return
    run(pairs, levels, done)
    report(done)


if __name__ == "__main__":
    main()
