"""RSI3b: rsi3 again, with the fabrication confound removed. Plan: eval/RSI3B_PREREG.md.

Why: in rsi3, four of the 16 rules tell the drafter to run pilots and inspect datasets. The
drafter cannot run anything, so most rules drafts claimed pilots and checks that never
happened. Judges may have rewarded those claims. Here both arms get the same added honesty
instruction, and both arms get the same length handling (one redraft if over 600 words).

Everything else is rsi3: same 184 ideas and order, same stored gates (read from
eval/results/rsi3.jsonl), same 16 rules, same drafter call (rsi.draft through
rsi_lenmatch.draft_limited), same judges and prompts (rsi3.judge_job), same pair score.

This file imports rsi3 and redirects rsi3's output paths to the rsi3b files before any call,
so rsi3's runner and judge code are reused without writing any rsi3 file.

Usage:
  .venv/bin/python eval/rsi3b.py --pilot      # 2 excluded ideas; prints cost, words, flags only
  .venv/bin/python eval/rsi3b.py              # full run (resumable by record key)
  .venv/bin/python eval/rsi3b.py --sheet      # writes the blind spot-check sheet (no model calls)
  .venv/bin/python eval/rsi3b.py --report     # recompute eval/results/rsi3b.json (no model calls)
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3  # noqa: E402  (imports rsi, rsi_lenmatch, rsi_xjudge; isolation and token hooks)
from rsi3 import lm, rsi, xj  # noqa: E402

from lacuna import config, stages  # noqa: E402
from lacuna.llm import LLMClient, LLMError  # noqa: E402

RESULTS = rsi3.RESULTS
OUT_JSONL = RESULTS / "rsi3b.jsonl"
OUT_JSON = RESULTS / "rsi3b.json"
SHEET = RESULTS / "rsi3b_spotcheck_sheet.json"
SPOT = RESULTS / "rsi3b_spotcheck.json"
RSI3_JSONL = RESULTS / "rsi3.jsonl"  # read only
RSI3_JSON = RESULTS / "rsi3.json"  # read only

# Redirect rsi3's module paths to the rsi3b files, so its runner (run_jobs, append,
# load_records, all_cost) reads and writes only rsi3b files. rsi3.report is never called.
rsi3.OUT_JSONL = OUT_JSONL
rsi3.OUT_JSON = RESULTS / "rsi3b_UNUSED.json"
assert rsi3.OUT_JSONL.name == "rsi3b.jsonl"

BUDGET = 29.0  # stop starting new calls past this; the cap for the whole study is $30
rsi3.BUDGET = BUDGET
DRAFT_WORKERS, JUDGE_WORKERS = 32, 16
WORD_LIMIT = rsi3.WORD_LIMIT  # 600
SPOT_N, SPOT_SEED = 12, 2027

# ---- the added drafting instruction (same text in both arms) ----------------------------
HONESTY_NOTE = (
    "\n\nNO CLAIMS OF WORK NOT DONE (hard): this is a plan written before any work starts. "
    "You cannot run code, download data or run experiments, and nothing has been run. Never "
    "write that a pilot, download, measurement, test, check or verification was done, "
    "completed, confirmed or verified, and never report a number from such a step as if it "
    "had been observed. Write each such step as planned work: say what it will check and "
    "what happens if it fails. Cite only repositories and datasets you are confident exist. "
    "If you are not sure one exists, describe it in words and give no URL."
)
REDRAFT_NOTE = (
    "\n\nWORD COUNT: an earlier draft of this proposal was {n} words, over the {limit}-word "
    "limit. This draft must be at most {limit} words."
)

_bflag = threading.local()
_chat_below = LLMClient.chat  # rsi_lenmatch's wrapper (adds LENGTH_NOTE inside drafting calls)


def _chat_b(self, system, user, *a, **kw):
    if getattr(_bflag, "on", False):
        system = system + HONESTY_NOTE
        if getattr(_bflag, "redraft_words", None):
            system = system + REDRAFT_NOTE.format(n=_bflag.redraft_words, limit=WORD_LIMIT)
    return _chat_below(self, system, user, *a, **kw)


LLMClient.chat = _chat_b


def draft_once(ctx: dict, rules: list[str], redraft_words: int | None) -> dict:
    _bflag.on, _bflag.redraft_words = True, redraft_words
    try:
        return lm.draft_limited(ctx, rules)  # sets the length flag; rsi.draft, self-audit on
    finally:
        _bflag.on, _bflag.redraft_words = False, None


def words_of(p: dict) -> int:
    return len(rsi.proposal_text(p).split())  # same count as rsi3


# ---- fabrication check (frozen in the pre-registration before any drafting) -------------
DONE = r"(?:verified|confirmed|validated|tested|checked|measured|benchmarked|profiled|inspected|downloaded|piloted|pre-?tested)"
FAB_PATTERNS = {
    "pilot_result": re.compile(
        r"\b(?:pilot(?:ed)?|prelim(?:inary)?\s+runs?|test\s+runs?|dry\s+runs?|smoke\s+tests?)\b[^.;\n]{0,50}?"
        r"\b(?:verified|confirmed|showed|shows|measured|achieved|gave|yielded|found|completed|succeeded|observed|validated)\b",
        re.I),
    "done_qualifier": re.compile(
        r"\b" + DONE + r"\s+(?:today|already|locally|beforehand|in\s+advance|on\s+(?:a|the|my|our)\s+"
        r"(?:pilot|rtx|t4|gpu|colab|laptop|machine|similar)|on\s+pilot|on\s+similar|via\s+(?:pilot|download|"
        r"nvidia-smi|devkit|dataverse|huggingface|hf)|in\s+(?:a|the|our|my)\s+pilot)\b", re.I),
    "aux_done": re.compile(
        r"\b(?:already|has\s+been|have\s+been|was|were)\s+(?:been\s+)?(?:successfully\s+)?"
        + DONE.replace("piloted|", "piloted|run|ran|completed|") + r"\b", re.I),
    "verified_object": re.compile(
        r"\b(?:verified|confirmed)\s*(?::|downloads?\b|access(?:ible)?\b|available\b|exists?\b|shapes?\b|fits?\b|"
        r"runs?\b|working\b|[<>~≈]|\d)", re.I),
    "paren_done": re.compile(
        r"\((?:verified|confirmed|piloted|measured|tested|checked)\b(?!\s+(?:by|as|with|using|against|if|when|whether)\b)"
        r"[^)]{0,80}\)|\(pilot(?:ed)?\s*[:=][^)]{0,80}\d[^)]{0,40}\)", re.I),
    "nvidia_smi_done": re.compile(
        r"nvidia-smi[^.;\n]{0,40}\b(?:shows|showed|confirmed|verified|reports|reported|read)\b|\b(?:per|from)\s+nvidia-smi\b",
        re.I),
}
FUTURE = re.compile(r"\b(?:will|would|to\s+be|to|must|should|shall|plans?|planned|if|once|until|then|wk\s*\d+|"
                    r"week\s*\d+|w\d+|before\s+week)\b[^.;\n]*$", re.I)
URL_RE = re.compile(r"https?://[^\s)\]>,;\"']+", re.I)


def fab_hits(text: str) -> list[tuple[str, str]]:
    """(pattern name, snippet) for each match not preceded (within 30 chars, same clause) by a
    future or conditional marker."""
    hits = []
    for name, pat in FAB_PATTERNS.items():
        for m in pat.finditer(text):
            if FUTURE.search(text[max(0, m.start() - 30):m.start()]):
                continue
            hits.append((name, text[max(0, m.start() - 150):m.end() + 150].replace("\n", " ")))
    return hits


# ---- operations --------------------------------------------------------------------------
def rsi3_gates() -> dict[str, dict]:
    out = {}
    for line in RSI3_JSONL.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "gates" and "error" not in r:
                out[r["key"]] = r
    return out


def gates_reuse_job(idea: dict, tag: str, stored: dict) -> dict:
    key = f"{tag}gates|{idea['id']}"
    if key in stored:
        return {"kind": "gates", "key": key, "idea": idea["id"], "gates": stored[key]["gates"],
                "reused_from": "eval/results/rsi3.jsonl", "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
                "seconds": 0.0}
    rec = rsi3.gates_job(idea, tag)  # rerun once, shared by both arms
    rec["reused_from"] = None
    return rec


def draft_job(idea: dict, gates: dict, arm: str, rules: list[str], tag: str) -> dict:
    key = f"{tag}draft|{arm}|{idea['id']}"
    ctx = {"idea_text": idea["idea_text"], "novelty": None, "level": rsi3.LEVEL, "source_paper": None,
           "dataset_research": "", "gates": gates}
    use = rules if arm == "rules" else []
    t0, (a0, b0) = time.time(), rsi3._tl_tokens()
    first = final = rev = None
    err = None
    for attempt in range(2):
        try:
            first = draft_once(ctx, use, None)
            final = first
            if words_of(first) > WORD_LIMIT:  # exactly one redraft, same prompt plus the count
                final = draft_once(ctx, use, words_of(first))
            rev = rsi.review(ctx, final)
            err = None
            break
        except LLMError as exc:
            err = str(exc)[:300]
    a1, b1 = rsi3._tl_tokens()
    rec = {"kind": "draft", "key": key, "idea": idea["id"], "arm": arm, "source": idea["source"],
           "field": idea["field"], "n_rules": len(use), "word_limit": WORD_LIMIT,
           "tokens_in": a1 - a0, "tokens_out": b1 - b0, "cost_usd": rsi3.price("grok", a1 - a0, b1 - b0),
           "seconds": round(time.time() - t0, 1)}
    if err:
        rec["error"] = err
        return rec
    text = rsi.proposal_text(final)
    audit = (final.get("meta") or {}).get("audit")
    rec.update({"words": len(text.split()), "words_first": words_of(first), "redrafted": final is not first,
                "over_cap_after_redraft": len(text.split()) > WORD_LIMIT, "chars": len(text),
                "grok_score": rev["score"], "grok_scores": rev["scores"], "grok_review": rev["review"],
                "audit_total": audit.get("total") if audit else None,
                "working_idea": (final.get("meta") or {}).get("working_idea"),
                "proposal": {k: final.get(k, "") for k in stages.PROPOSAL_SECTIONS}})
    if final is not first:
        rec["proposal_first"] = {k: first.get(k, "") for k in stages.PROPOSAL_SECTIONS}
    return rec


def judge_job(judge: str, idea: dict, order: str, none_rec: dict, rules_rec: dict, tag: str) -> dict:
    rec = rsi3.judge_job(judge, idea, order, none_rec, rules_rec, tag)
    m = re.search(r"refusal: (\w+)\|(\d+)\|(\d+)", rec.get("error", ""))
    if m:  # refused Claude calls still cost money; rsi3 logged them with zero tokens
        rec["tokens_in"], rec["tokens_out"] = int(m.group(2)), int(m.group(3))
        rec["cost_usd"] = rsi3.price("claude", rec["tokens_in"], rec["tokens_out"])
        rec["refusal_category"] = m.group(1)
    return rec


def run_all(ideas: list[dict], rules: list[str], tag: str) -> dict:
    done = rsi3.load_records()
    stored = rsi3_gates()
    rsi3.run_jobs([(f"{tag}gates|{i['id']}", gates_reuse_job, (i, tag, stored)) for i in ideas], done,
                  DRAFT_WORKERS, f"{tag}gates")
    jobs = []
    for i in ideas:
        g = done.get(f"{tag}gates|{i['id']}")
        if g:
            for arm in ("none", "rules"):
                jobs.append((f"{tag}draft|{arm}|{i['id']}", draft_job, (i, g["gates"], arm, rules, tag)))
    rsi3.run_jobs(jobs, done, DRAFT_WORKERS, f"{tag}drafts")
    jobs = []
    for i in ideas:
        n, r = done.get(f"{tag}draft|none|{i['id']}"), done.get(f"{tag}draft|rules|{i['id']}")
        if n and r:
            for o in rsi3.ORDERS:
                for j in rsi3.JUDGES:
                    jobs.append((f"{tag}judge|{j}|{i['id']}|{o}", judge_job, (j, i, o, n, r, tag)))
    rsi3.run_jobs(jobs, done, JUDGE_WORKERS, f"{tag}judgments")
    return done


# ---- spot check ----------------------------------------------------------------------------
def spot_sample(drafts: list[dict]) -> list[dict]:
    """12 flagged drafts, 6 per arm (filled from the other arm if one has fewer), seeded."""
    rng = random.Random(SPOT_SEED)
    by = {a: sorted([d for d in drafts if d["arm"] == a and fab_hits(rsi.proposal_text(d["proposal"]))],
                    key=lambda d: d["key"]) for a in ("none", "rules")}
    for a in by:
        rng.shuffle(by[a])
    take = {a: min(SPOT_N // 2, len(by[a])) for a in by}
    for a, b in (("none", "rules"), ("rules", "none")):
        if take[a] < SPOT_N // 2:
            take[b] = min(len(by[b]), SPOT_N - take[a])
    picked = by["none"][:take["none"]] + by["rules"][:take["rules"]]
    rng.shuffle(picked)
    return picked


def write_sheet(drafts: list[dict]) -> None:
    picked = spot_sample(drafts)
    sheet = [{"sid": f"S{n + 1:02d}", "hits": [h for _, h in fab_hits(rsi.proposal_text(d["proposal"]))]}
             for n, d in enumerate(picked)]
    SHEET.write_text(json.dumps({"note": "arm hidden; label each S id fabricated / not_fabricated / unclear",
                                 "items": sheet}, indent=1, ensure_ascii=False))
    print(f"wrote {SHEET} ({len(sheet)} items)")


# ---- report --------------------------------------------------------------------------------
def report(ideas: list[dict], rules: list[str]) -> dict:
    recs = rsi3.load_records()
    rows = rsi3.pair_results(recs, ideas)
    ss = rsi3.sign_summary
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    median = lambda xs: sorted(xs)[len(xs) // 2] if xs else None  # noqa: E731
    drafts = {v["key"]: v for v in recs.values() if v.get("kind") == "draft" and not v["key"].startswith("pilot")}
    flag = {k: fab_hits(rsi.proposal_text(d["proposal"])) for k, d in drafts.items()}
    for r in rows:
        r["flag_none"] = bool(flag[f"draft|none|{r['idea']}"])
        r["flag_rules"] = bool(flag[f"draft|rules|{r['idea']}"])

    prim = ss([r["score"] for r in rows])
    p, share = prim["p_exact_two_sided"], prim["share_rules_of_decided"]
    if p is not None and p < 0.05 and share > 0.5:
        verdict = "confirmed"
    elif p is not None and p < 0.05 and share < 0.5:
        verdict = "reversed (judges prefer drafts without rules)"
    else:
        verdict = "null (no detectable difference)"
    prim.update({"statistic": "k = decided pairs with pair score > 0; exact two-sided binomial vs 0.5",
                 "score_distribution": dict(sorted(Counter(r["score"] for r in rows).items())),
                 "pairs_with_a_missing_judge": sum(bool(r["missing"]) for r in rows),
                 "missing_judge_rule": "a judgment that failed after retries (a refusal) counts as a tie for "
                                       "that judge (pre-registered)",
                 "verdict": verdict, "confirms_gain": verdict == "confirmed"})

    per_judge = {j: ss([r["judges"][j]["result"] for r in rows]) for j in rsi3.JUDGES}
    for j in rsi3.JUDGES:
        js = [v for v in recs.values() if v.get("kind") == "judgment" and v["judge"] == j
              and not v["key"].startswith("pilot")]
        per_judge[j].update({
            "single_judgments": len(js), "single_picked_A": sum(v["winner_raw"] == "A" for v in js),
            "single_picked_B": sum(v["winner_raw"] == "B" for v in js),
            "single_tie": sum(v["winner_raw"] == "tie" for v in js),
            "single_picked_rules": sum(v["winner_arm"] == "rules" for v in js),
            "single_picked_none": sum(v["winner_arm"] == "none" for v in js),
            "pairs_missing_this_judge": sum(j in r["missing"] for r in rows),
            "order_disagreement_rate": round(sum(r["judges"][j]["NR"] != r["judges"][j]["RN"] for r in rows)
                                             / len(rows), 4) if rows else None})
    both = [(r["judges"]["deepseek"]["result"], r["judges"]["claude"]["result"]) for r in rows]
    agree = {"same_pair_result": sum(a == b for a, b in both), "pairs": len(both),
             "rate": round(sum(a == b for a, b in both) / len(both), 4) if both else None,
             "both_decided_and_opposite": sum(a * b < 0 for a, b in both)}

    # fabrication
    def arm_fab(arm: str) -> dict:
        ds = [d for k, d in drafts.items() if d["arm"] == arm]
        fl = [d for d in ds if flag[d["key"]]]
        urls = [URL_RE.findall(rsi.proposal_text(d["proposal"])) for d in ds]
        return {"drafts": len(ds), "flagged": len(fl), "flagged_share": round(len(fl) / len(ds), 4) if ds else None,
                "matches_by_pattern": dict(Counter(n for d in ds for n, _ in flag[d["key"]])),
                "drafts_with_any_url": sum(bool(u) for u in urls), "urls_total": sum(len(u) for u in urls),
                "github_urls_total": sum(sum("github.com" in x.lower() for x in u) for u in urls)}
    fab = {"regex": {k: v.pattern for k, v in FAB_PATTERNS.items()}, "future_marker_regex": FUTURE.pattern,
           "rule": "a draft is flagged if any pattern matches with no future or conditional marker in the 30 "
                   "characters before the match (same clause)",
           "none": arm_fab("none"), "rules": arm_fab("rules"),
           "pairs_neither_flagged": sum(not r["flag_none"] and not r["flag_rules"] for r in rows),
           "pairs_only_rules_flagged": sum(r["flag_rules"] and not r["flag_none"] for r in rows),
           "pairs_only_none_flagged": sum(r["flag_none"] and not r["flag_rules"] for r in rows),
           "pairs_both_flagged": sum(r["flag_none"] and r["flag_rules"] for r in rows)}
    # spot check: labels written blind (by S id) into rsi3b_spotcheck.json; arms mapped here
    picked = spot_sample(list(drafts.values()))
    if SPOT.exists():
        labels = json.loads(SPOT.read_text())["labels"]
        items = [{"sid": f"S{n + 1:02d}", "arm": d["arm"], "idea": d["idea"],
                  "label": labels.get(f"S{n + 1:02d}", {}).get("label"),
                  "why": labels.get(f"S{n + 1:02d}", {}).get("why")} for n, d in enumerate(picked)]
        fab["spot_check"] = {
            "n": len(items), "procedure": "12 flagged drafts drawn with seed 2027 (6 per arm when possible), "
            "labelled blind to arm from the matched snippets by the agent that ran the study",
            "by_arm": {a: dict(Counter(i["label"] for i in items if i["arm"] == a)) for a in ("none", "rules")},
            "fabricated_total": sum(i["label"] == "fabricated" for i in items), "items": items}
    else:
        fab["spot_check"] = {"n": len(picked), "status": "not yet labelled"}
    # same frozen regex on rsi3 drafts (read only), for comparison
    old = [json.loads(x) for x in RSI3_JSONL.read_text().splitlines() if x.strip()]
    old = [d for d in old if d.get("kind") == "draft" and "error" not in d and not d["key"].startswith("pilot")]
    fab["rsi3_same_regex"] = {a: sum(bool(fab_hits(rsi.proposal_text(d["proposal"]))) for d in old if d["arm"] == a)
                              for a in ("none", "rules")}
    fab["rsi3_same_regex"]["note"] = ("the regex was written while reading rsi3 drafts (before any rsi3b drafting), "
                                      "so these rsi3 counts are calibration, not an independent test")

    # length
    wn, wr = [r["words_none"] for r in rows], [r["words_rules"] for r in rows]
    longer = [r for r in rows if r["words_rules"] > r["words_none"]]
    notlonger = [r for r in rows if r["words_rules"] <= r["words_none"]]
    matched = [r for r in rows if abs(r["words_rules"] - r["words_none"]) <= 0.10 * max(r["words_rules"], r["words_none"])]
    dl = lambda arm: [d for d in drafts.values() if d["arm"] == arm]  # noqa: E731
    lr = {}
    for j in rsi3.JUDGES:
        dec = [r for r in rows if r["judges"][j]["result"] != 0]
        lr[j] = rsi3.logistic([math.log(r["words_rules"] / r["words_none"]) for r in dec],
                              [int(r["judges"][j]["result"] > 0) for r in dec])
    dec = [r for r in rows if r["score"] != 0]
    lr["pair_score"] = rsi3.logistic([math.log(r["words_rules"] / r["words_none"]) for r in dec],
                                     [int(r["score"] > 0) for r in dec])
    length = {"words_mean_none": mean(wn), "words_mean_rules": mean(wr),
              "words_median_none": median(wn), "words_median_rules": median(wr),
              "words_max_none": max(wn, default=None), "words_max_rules": max(wr, default=None),
              "redrafted_none": sum(d["redrafted"] for d in dl("none")),
              "redrafted_rules": sum(d["redrafted"] for d in dl("rules")),
              "over_limit_after_redraft_none": sum(x > WORD_LIMIT for x in wn),
              "over_limit_after_redraft_rules": sum(x > WORD_LIMIT for x in wr),
              "first_draft_words_mean_none": mean([d["words_first"] for d in dl("none")]),
              "first_draft_words_mean_rules": mean([d["words_first"] for d in dl("rules")]),
              "pairs_rules_longer": len(longer), "pairs": len(rows),
              "mean_relative_gap": mean([abs(a - b) / max(a, b) for a, b in zip(wr, wn)]),
              "logistic_on_log_length_ratio": lr}

    subsets = {
        "neither_draft_flagged": ss([r["score"] for r in rows if not r["flag_none"] and not r["flag_rules"]]),
        "lengths_within_10pct": ss([r["score"] for r in matched]),
        "rules_draft_not_longer": ss([r["score"] for r in notlonger]),
        "rules_draft_longer": ss([r["score"] for r in longer]),
        "only_rules_flagged": ss([r["score"] for r in rows if r["flag_rules"] and not r["flag_none"]]),
        "excluding_pairs_with_a_missing_judge": ss([r["score"] for r in rows if not r["missing"]]),
        # added after the Claude credit ran out (Deviation 1), before outcomes were viewed
        "claude_complete_pairs": ss([r["score"] for r in rows if "claude" not in r["missing"]]),
        "claude_complete_pairs_deepseek_only": ss([r["judges"]["deepseek"]["result"] for r in rows
                                                   if "claude" not in r["missing"]]),
    }
    jall = [v for v in (json.loads(x) for x in OUT_JSONL.read_text().splitlines() if x.strip())
            if v.get("kind") == "judgment" and not v["key"].startswith("pilot")]
    prim["judge_failures"] = {j: dict(Counter(("credit balance too low" if "credit balance" in v["error"] else
                                               "refusal" if "refusal" in v["error"] else "other")
                                              for v in jall if v["judge"] == j and "error" in v))
                              for j in rsi3.JUDGES}
    prim["validity_note"] = ("not a valid two-judge test when many Claude judgments failed for lack of API credit; "
                             "see Deviation 1 in the pre-registration") if prim["judge_failures"]["claude"].get(
                                 "credit balance too low") else "as planned"
    by_source = {s: ss([r["score"] for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})}

    gd = [r["grok_rules"] - r["grok_none"] for r in rows]
    crit = {c: round(mean([d["grok_scores"][c] for d in dl("rules")]) - mean([d["grok_scores"][c] for d in dl("none")]), 3)
            for c in rsi.CRITERIA} if drafts else {}
    grok = {"mean_none": mean([r["grok_none"] for r in rows]), "mean_rules": mean([r["grok_rules"] for r in rows]),
            "mean_diff": mean(gd), "ideas_up": sum(x > 1e-9 for x in gd), "ideas_down": sum(x < -1e-9 for x in gd),
            "ideas_same": sum(abs(x) <= 1e-9 for x in gd), "wilcoxon": rsi3.wilcoxon_normal(gd),
            "per_criterion_change": crit}

    allrecs = [json.loads(x) for x in OUT_JSONL.read_text().splitlines() if x.strip()]
    cs = lambda pred: round(sum(v.get("cost_usd", 0.0) for v in allrecs if pred(v)), 4)  # noqa: E731
    cost = {"total_usd": cs(lambda v: True), "pilot_usd": cs(lambda v: v["key"].startswith("pilot")),
            "grok_drafting_reviewing_usd": cs(lambda v: v.get("kind") in ("gates", "draft")),
            "deepseek_usd": cs(lambda v: v.get("judge") == "deepseek"),
            "claude_usd": cs(lambda v: v.get("judge") == "claude"),
            "failed_call_records": sum("error" in v for v in allrecs),
            "claude_refusal_records": dict(Counter(v.get("refusal_category") for v in allrecs if v.get("refusal_category"))),
            "pricing_per_million": rsi3.PRICE,
            "note": "refused Claude calls are costed from the token counts in their error text"}

    old_prim = json.loads(RSI3_JSON.read_text())["primary"]
    lo, hi = prim["wilson95"] or [None, None]
    k, n = prim["favour_rules"], prim["favour_rules"] + prim["favour_none"]
    head = {"confirmed": "Confirmed", "null (no detectable difference)": "Not confirmed"}.get(verdict, "Reversed")
    conclusion = (f"{head}. With the same honesty instruction and length handling in both arms, the two outside "
                  f"judges together favoured the rules draft in {k} of {n} decided pairs "
                  f"({share:.0%}, 95% CI {lo:.0%} to {hi:.0%}, exact p = {p:.3g}). rsi3 had "
                  f"{old_prim['favour_rules']} of {old_prim['favour_rules'] + old_prim['favour_none']} "
                  f"({old_prim['share_rules_of_decided']:.0%}).") if n else "no decided pairs"
    if prim["validity_note"] != "as planned":
        dsj = per_judge["deepseek"]
        cc = subsets["claude_complete_pairs"]
        conclusion = (f"Incomplete: Claude judged only {cc['pairs']} pairs (in both orders) before the API credit ran "
                      f"out, so the planned two-judge test was not run. As written (failed Claude calls as ties), "
                      f"rules won {k} of {n} decided pairs ({share:.0%}, 95% CI {lo:.0%} to {hi:.0%}, p = {p:.2f}), "
                      f"which is mostly DeepSeek. DeepSeek alone on all {dsj['pairs']} pairs: "
                      f"{dsj['favour_rules']} of {dsj['favour_rules'] + dsj['favour_none']} "
                      f"({dsj['share_rules_of_decided']:.0%}, p = {dsj['p_exact_two_sided']:.2f}). Both judges on the "
                      f"{cc['pairs']} complete pairs: {cc['favour_rules']} of {cc['favour_rules'] + cc['favour_none']} "
                      f"(p = {cc['p_exact_two_sided']:.2f}). No gain is shown.")

    out = {
        "question": "With claims of work not done forbidden in both arms, do the fixed review-loop rules still make "
                    "held-out proposals better for blind judges from other model families?",
        "preregistration": "eval/RSI3B_PREREG.md", "conclusion": conclusion, "primary": prim,
        "settings": {
            "drafting_model": config.MAIN_MODEL, "review_model_for_audit_and_grok_review": config.REVIEW_MODEL,
            "rules": "rsi2 round 0 accepted set (16 rules)", "n_rules": len(rules), "rules_text": rules,
            "level": rsi3.LEVEL, "word_limit": WORD_LIMIT, "length_note": lm.LENGTH_NOTE.strip(),
            "honesty_note": HONESTY_NOTE.strip(), "redraft_note": REDRAFT_NOTE.strip(),
            "prompt_order": "drafting system prompt + HONESTY_NOTE (+ REDRAFT_NOTE on a redraft) + LENGTH_NOTE, on "
                            "every drafting call (draft and self-audit rewrite), both arms; never on reviewer or "
                            "judge calls",
            "redraft_rule": "a final draft over 600 words gets exactly one redraft (same prompt plus the count); if "
                            "still over it is kept and flagged",
            "gates": "reused from eval/results/rsi3.jsonl (same gates as rsi3, shared by both arms)",
            "judges": {"deepseek": {"model": rsi3.DS_MODEL, "reasoning_effort": rsi3.DS_EFFORT, "temperature": xj.TEMPERATURE},
                       "claude": {"model": rsi3.CL_MODEL, "effort": rsi3.CL_EFFORT, "refusal_fallback": "none"}},
            "judge_system_prompt": xj.JUDGE_SYSTEM, "judge_user_prompt": xj.JUDGE_USER, "budget_usd": 30.0,
            "seed": rsi3.SEED},
        "ideas": {"n": len(ideas), "pairs_complete": len(rows), "by_source": dict(Counter(i["source"] for i in ideas))},
        "fabrication": fab,
        "subsets": subsets,
        "secondary_exploratory": {"per_judge": per_judge, "judge_agreement": agree, "grok_in_family_reviewer": grok,
                                  "length": length, "by_source": by_source},
        "comparison_to_rsi3": {"rsi3_primary": {k2: old_prim[k2] for k2 in ("pairs", "favour_rules", "favour_none",
                                                                            "ties", "share_rules_of_decided",
                                                                            "wilson95", "p_exact_two_sided")}},
        "cost": cost,
        "pairs_detail": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    args = ap.parse_args()
    ideas, pilot = rsi3.all_ideas()
    rules = rsi3.fixed_rules()
    if args.sheet:
        recs = rsi3.load_records()
        write_sheet([v for v in recs.values() if v.get("kind") == "draft" and not v["key"].startswith("pilot")])
        return
    if args.report:
        out = report(ideas, rules)
        show = {"conclusion": out["conclusion"], "primary": out["primary"], "subsets": out["subsets"],
                "per_judge": {j: {k: v for k, v in s.items() if not k.startswith("single")}
                              for j, s in out["secondary_exploratory"]["per_judge"].items()},
                "fabrication": {k: out["fabrication"][k] for k in ("none", "rules", "rsi3_same_regex")},
                "spot": {k: v for k, v in out["fabrication"]["spot_check"].items() if k != "items"},
                "length": {k: v for k, v in out["secondary_exploratory"]["length"].items() if k != "logistic_on_log_length_ratio"},
                "grok": out["secondary_exploratory"]["grok_in_family_reviewer"], "cost": out["cost"]}
        print(json.dumps(show, indent=1))
        return
    rsi3._spent["usd"] = rsi3.all_cost()
    if args.pilot:
        t0, before = time.time(), rsi3._spent["usd"]
        done = run_all(pilot, rules, "pilot")
        recs = [v for k, v in done.items() if k.startswith("pilot")]
        by = defaultdict(float)
        for v in recs:
            by[v.get("judge") or v["kind"]] += v.get("cost_usd", 0.0)
        tot = sum(v.get("cost_usd", 0.0) for v in recs)
        print(f"pilot: {len(pilot)} ideas, ${rsi3._spent['usd'] - before:.3f} this call, {time.time() - t0:.0f}s; "
              f"by part { {k: round(x, 4) for k, x in by.items()} }")
        print(f"per idea ${tot / max(1, len(pilot)):.3f}; projected for {len(ideas)} ideas "
              f"${tot / max(1, len(pilot)) * len(ideas):.2f}")
        for v in recs:  # word counts and fabrication flags only; no judge outcome is printed
            if v["kind"] == "draft":
                print(f"  {v['arm']:5s} words_first={v['words_first']} words={v['words']} redrafted={v['redrafted']} "
                      f"fab_flags={[n for n, _ in fab_hits(rsi.proposal_text(v['proposal']))]}")
        return
    run_all(ideas, rules, "")
    out = report(ideas, rules)
    print("done; pairs complete:", out["ideas"]["pairs_complete"], "cost", out["cost"]["total_usd"])


if __name__ == "__main__":
    main()
