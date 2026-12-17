"""Build every evaluation number and table in the paper from eval/results.

Usage: python3 tools/make_numbers.py        (from paper_coling/)
Writes numbers.tex (macros), tab_main.tex and tab_lang.tex. Missing results print as "--".
"""
import json
import re
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE.parent / "eval" / "results"
sys.path.insert(0, str(HERE.parent / "eval"))
from score import mcnemar_exact, metrics, wilson  # noqa: E402

NAMES = {
    "llm_only": "Model only, no search",
    "arxiv_naive": "arXiv, idea as the query",
    "openalex_naive": "OpenAlex, idea as the query",
    "ai_scientist": "AI Scientist check (OpenAlex)",
    "deployed": "Previous check (arXiv)",
    "deployed_oa": "Previous queries + OpenAlex",
    "v2_arxiv": "New check, arXiv only",
    "v2_openalex": "New check, OpenAlex only",
    "v2_full": "New check, both (Lacuna)",
}
ORDER = list(NAMES)


def load(name):
    rows = []
    for f in (RES / f"{name}.jsonl", RES / f"{name}.oa.jsonl"):
        if f.exists():
            rows += [json.loads(l) for l in f.open()]
    rows = [r for r in rows if not (r.get("arxiv_blocked") or r.get("openalex_blocked"))]
    by = defaultdict(dict)
    for r in rows:
        by[r["cond"]][r["key"]] = r
    return by


def rate(by, cond, key, keys=None):
    items = by.get(cond, {})
    if keys is not None:
        items = {k: v for k, v in items.items() if k in keys}
    n = len(items)
    k = sum(metrics(r)[key] for r in items.values())
    return k, n


def pct(k, n):
    return f"{100 * k / n:.0f}\\%" if n else "--"


def paired_p(by, a, b, key="flagged"):
    common = set(by.get(a, {})) & set(by.get(b, {}))
    x = sum(1 for c in common if metrics(by[a][c])[key] and not metrics(by[b][c])[key])
    y = sum(1 for c in common if metrics(by[b][c])[key] and not metrics(by[a][c])[key])
    return mcnemar_exact(x, y), x, y, len(common)


def fmt_p(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.01 else f"p={p:.2f}"


macros = {}


def mac(name, value):
    macros[name] = value


en = load("test_en")
# The ablation and the AI Scientist baseline run on the same 96 ideas, in their own files.
for _f in ("test_en.ablation.jsonl", "test_en.ais.jsonl"):
    if (RES / _f).exists():
        for _l in (RES / _f).open():
            _r = json.loads(_l)
            if not (_r.get("arxiv_blocked") or _r.get("openalex_blocked")):
                if _r["cond"] == "ai_scientist":
                    # Lacuna counts a flag only when the named work is the source; for the AI Scientist
                    # the comparable rule is that it cites the source. The looser rule (source among the
                    # last results it saw) is kept as LooseFlagged.
                    _r = {**_r, "match_loose": _r.get("match_is_gold"), "match_is_gold": _r.get("cited_is_gold")}
                en[_r["cond"]][_r["key"]] = _r
xx = load("test_xx")
ctl = load("controls")
near = load("test_nearmiss")
short = load("test_short")

# Headline: flagged on English test ideas, new check vs previous check.
for cond, tag in (("v2_full", "New"), ("deployed", "Old"), ("llm_only", "Llm"), ("arxiv_naive", "Naive"),
                  ("openalex_naive", "OaNaive"), ("v2_arxiv", "NewAx"), ("v2_openalex", "NewOa")):
    for key, kt in (("flagged", "Flagged"), ("found", "Found"), ("shown", "Shown"), ("noticed", "Noticed"),
                    ("any_ap", "AnyAp")):
        k, n = rate(en, cond, key)
        mac(f"{tag}{kt}", pct(k, n))
        mac(f"{tag}{kt}Count", f"{k} of {n}" if n else "--")
p, x, y, nc = paired_p(en, "v2_full", "deployed")
mac("NewVsOldP", fmt_p(p) if nc else "--")
mac("NewOnly", str(x)); mac("OldOnly", str(y))

# Flagged among items whose source was shown to the labeler: separates labeling from retrieval.
for cond, tag in (("v2_full", "New"), ("deployed", "Old")):
    shown_keys = {k for k, r in en.get(cond, {}).items() if metrics(r)["shown"]}
    k, n = rate(en, cond, "flagged", shown_keys)
    mac(f"{tag}FlagGivenShown", pct(k, n)); mac(f"{tag}FlagGivenShownCount", f"{k} of {n}" if n else "--")


def mean_of(by, cond, field):
    vals = [r.get(field) for r in by.get(cond, {}).values() if r.get(field) is not None]
    return sum(vals) / len(vals) if vals else None


# Main table.
lines = [r"\begin{tabular}{@{}lrccc@{}}", r"\toprule",
         r"Condition & Pool & Found & Flagged & Noticed \\", r"\midrule"]
for c in ORDER:
    if c not in en:
        continue
    n = len(en[c])
    pool = mean_of(en, c, "pool_size")
    secs = mean_of(en, c, "seconds")
    cells = ["--" if c == "llm_only" or pool is None else f"{pool:.0f}"]
    for key in ("found", "flagged", "noticed"):
        k, _ = rate(en, c, key)
        if c == "llm_only" and key in ("found", "shown"):
            cells.append("--")
            continue
        cell = pct(k, n)
        if key == "flagged":
            lo, hi = wilson(k, n)
            cell += f" {{\\footnotesize [{100 * lo:.0f}, {100 * hi:.0f}]}}"
        cells.append(cell)
    name = NAMES[c] if c != "v2_full" else r"\textbf{" + NAMES[c] + "}"
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tab_main.tex").write_text("\n".join(lines) + "\n")
mac("TestN", str(len(en.get("v2_full", en.get("deployed", {})))))

# Languages: the same ideas in English (test_en) and translated (test_xx), per language.
langs = [("zh", "Chinese"), ("es", "Spanish"), ("hi", "Hindi"), ("ar", "Arabic")]
lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Previous check} & \multicolumn{2}{c}{New check} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
         r"Language ($n$) & English & Translated & English & Translated \\", r"\midrule"]
tot = defaultdict(lambda: [0, 0])
for code, lname in langs:
    keys = {k for k, r in xx.get("v2_full", xx.get("deployed", {})).items() if r.get("lang") == code}
    cells = []
    for src, cond in ((en, "deployed"), (xx, "deployed"), (en, "v2_full"), (xx, "v2_full")):
        k, n = rate(src, cond, "flagged", keys)
        cells.append(pct(k, n))
        t = tot[(id(src), cond)]; t[0] += k; t[1] += n
    lines.append(f"{lname} ({len(keys)}) & " + " & ".join(cells) + r" \\")
    k, n = rate(xx, "v2_full", "flagged", keys)
    mac(f"Xx{code.capitalize()}New", pct(k, n))
lines.append(r"\midrule")
cells = [pct(*tot[(id(src), cond)]) for src, cond in ((en, "deployed"), (xx, "deployed"), (en, "v2_full"), (xx, "v2_full"))]
lines.append("All & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tab_lang.tex").write_text("\n".join(lines) + "\n")
for cond, tag in (("deployed", "Old"), ("v2_full", "New")):
    k, n = rate(xx, cond, "flagged"); mac(f"Xx{tag}Flagged", pct(k, n))
    k, n = rate(xx, cond, "found"); mac(f"Xx{tag}Found", pct(k, n))

# Paired counts: only items that both conditions completed (blocked searches are dropped per row).
def paired(by, a, b, key, tag):
    common = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    ka = sum(metrics(by[a][c])[key] for c in common); kb = sum(metrics(by[b][c])[key] for c in common)
    pv, x, y, n = paired_p(by, a, b, key)
    mac(f"{tag}PairN", str(len(common))); mac(f"{tag}PairNew", str(ka)); mac(f"{tag}PairOld", str(kb))
    mac(f"{tag}PairP", fmt_p(pv) if n else "--")
    mac(f"{tag}PairNewPct", pct(ka, len(common))); mac(f"{tag}PairOldPct", pct(kb, len(common)))


paired(xx, "v2_full", "deployed", "flagged", "Xx")
paired(xx, "v2_openalex", "deployed", "flagged", "XxOa")
k, n = rate(xx, "v2_openalex", "flagged"); mac("XxOaFlaggedCount", f"{k} of {n}" if n else "--")
paired(near, "v2_full", "deployed", "any_ap", "Near")
paired(short, "v2_full", "deployed", "flagged", "Short")

# Controls: already-published labels where no source exists (upper bound on false alarms).
for cond, tag in (("deployed", "Old"), ("v2_full", "New"), ("llm_only", "Llm"), ("v2_arxiv", "NewAx"),
                  ("v2_openalex", "NewOa")):
    k, n = rate(ctl, cond, "any_ap")
    mac(f"Ctl{tag}AnyAp", pct(k, n)); mac(f"Ctl{tag}AnyApCount", f"{k} of {n}" if n else "--")

# Near misses: already published is the wrong label; partial naming the source is right.
for cond, tag in (("deployed", "Old"), ("v2_full", "New")):
    k, n = rate(near, cond, "any_ap"); mac(f"Near{tag}AnyAp", pct(k, n))
    k, n = rate(near, cond, "flagged"); mac(f"Near{tag}Flagged", pct(k, n))
    k, n = rate(near, cond, "noticed"); mac(f"Near{tag}Noticed", pct(k, n))
    k, n = rate(short, cond, "flagged"); mac(f"Short{tag}Flagged", pct(k, n))
    k, n = rate(short, cond, "found"); mac(f"Short{tag}Found", pct(k, n))

# Venue set: journal and conference papers with no arXiv version.
venue = load("venue")
for cond, tag in (("deployed", "Old"), ("v2_full", "New"), ("v2_arxiv", "NewAx"), ("v2_openalex", "NewOa"),
                  ("openalex_naive", "OaNaive"), ("arxiv_naive", "Naive"), ("llm_only", "Llm")):
    for key, kt in (("flagged", "Flagged"), ("found", "Found")):
        k, n = rate(venue, cond, key)
        mac(f"Venue{tag}{kt}", pct(k, n)); mac(f"Venue{tag}{kt}Count", f"{k} of {n}" if n else "--")
# The size of the set as sampled; the per-condition counts above say how many ran.
mac("VenueN", str(sum(1 for _ in (HERE.parent / "eval" / "data" / "venue_papers.jsonl").open())))

# Time per check (seconds, mean over English test items).
for cond, tag in (("deployed", "Old"), ("v2_full", "New")):
    secs = [r.get("seconds", 0) for r in en.get(cond, {}).values()]
    mac(f"{tag}Seconds", f"{sum(secs) / len(secs):.0f}" if secs else "--")

# Model cost per check from recorded tokens, at Grok 4.1 Fast's list price ($0.20 / $0.50 per
# million input / output tokens). v2 rows hold the label call; the plan's tokens are plan_usage.
PRICE_IN, PRICE_OUT = 0.20e-6, 0.50e-6
for cond, tag in (("deployed", "Old"), ("v2_full", "New")):
    costs = []
    for r in en.get(cond, {}).values():
        if "tokens_in" not in r:
            continue
        tin, tout = r["tokens_in"], r["tokens_out"]
        if cond.startswith("v2_"):
            u = r.get("plan_usage") or {}
            tin, tout = tin + u.get("in", 0), tout + u.get("out", 0)
        costs.append(tin * PRICE_IN + tout * PRICE_OUT)
    mac(f"{tag}CostCents", f"{100 * sum(costs) / len(costs):.2f}" if costs else "--")

# Experiments added after review: ablation, AI Scientist baseline, reworded ideas,
# same-field controls, word overlap. Each lives in its own result file.
def load_files(*names):
    rows = []
    for n in names:
        f = RES / n
        if f.exists():
            rows += [json.loads(l) for l in f.open()]
    rows = [r for r in rows if not (r.get("arxiv_blocked") or r.get("openalex_blocked"))]
    by = defaultdict(dict)
    for r in rows:
        if r["cond"] == "ai_scientist":  # same strict rule as above: it must cite the source
            r = {**r, "match_loose": r.get("match_is_gold"), "match_is_gold": r.get("cited_is_gold")}
        by[r["cond"]][r["key"]] = r
    return by


def both(by, cond, key, tag):
    k, n = rate(by, cond, key)
    mac(tag, pct(k, n)); mac(tag + "Count", f"{k} of {n}" if n else "--")


abl = load_files("test_en.jsonl", "test_en.oa.jsonl", "test_en.ablation.jsonl", "test_en.ais.jsonl")
for key, kt in (("flagged", "Flagged"), ("found", "Found")):
    both(abl, "deployed_oa", key, f"Abl{kt}")
    both(abl, "ai_scientist", key, f"Ais{kt}")
both(abl, "ai_scientist", "any_ap", "AisAnyAp")
_ais = list(abl.get("ai_scientist", {}).values())
_kl = sum(1 for r in _ais if r["overlap"] == "already_published" and r.get("match_loose"))
mac("AisLooseFlagged", pct(_kl, len(_ais))); mac("AisLooseFlaggedCount", f"{_kl} of {len(_ais)}")
pv, x, y, n = paired_p(abl, "v2_openalex", "ai_scientist")
mac("NewOaVsAisP", fmt_p(pv) if n else "--"); mac("NewOaVsAisWins", str(x)); mac("NewOaVsAisLosses", str(y))
# Same pairing under the looser rule for the AI Scientist (source among the last results it read).
def _ais_loose(r):
    return r["overlap"] == "already_published" and bool(r.get("match_loose"))
for a, tag in (("v2_openalex", "NewOaVsAisLoose"), ("v2_full", "NewVsAisLoose")):
    _c = set(abl.get(a, {})) & set(abl.get("ai_scientist", {}))
    _x = sum(1 for k in _c if metrics(abl[a][k])["flagged"] and not _ais_loose(abl["ai_scientist"][k]))
    _y = sum(1 for k in _c if _ais_loose(abl["ai_scientist"][k]) and not metrics(abl[a][k])["flagged"])
    mac(f"{tag}P", fmt_p(mcnemar_exact(_x, _y)) if _c else "--"); mac(f"{tag}Wins", str(_x)); mac(f"{tag}Losses", str(_y))
for a, b, tag in (("v2_full", "deployed_oa", "NewVsAbl"), ("deployed_oa", "deployed", "AblVsOld"), ("v2_full", "ai_scientist", "NewVsAis")):
    pv, x, y, n = paired_p(abl, a, b)
    mac(f"{tag}P", fmt_p(pv) if n else "--"); mac(f"{tag}Wins", str(x) if n else "--"); mac(f"{tag}Losses", str(y) if n else "--")
for setname, tag in (("controls", "Ctl"), ("venue", "Venue")):
    ais = load_files(f"{setname}.ais.jsonl")
    both(ais, "ai_scientist", "any_ap" if setname == "controls" else "flagged", f"{tag}Ais")
srch = [r.get("searches", 0) for r in abl.get("ai_scientist", {}).values()]
mac("AisSearches", f"{sum(srch) / len(srch):.1f}" if srch else "--")

rw = load_files("test_reworded.jsonl", "test_reworded.oa.jsonl")
for cond, tag in (("deployed", "Old"), ("v2_arxiv", "NewAx"), ("v2_openalex", "NewOa"), ("v2_full", "New")):
    for key, kt in (("flagged", "Flagged"), ("found", "Found")):
        both(rw, cond, key, f"Rw{tag}{kt}")
pv, x, y, n = paired_p(rw, "v2_full", "deployed")
mac("RwNewVsOldP", fmt_p(pv) if n else "--"); mac("RwNewOnly", str(x) if n else "--"); mac("RwOldOnly", str(y) if n else "--")

# Paraphrases that keep field terms (eval/data/paraphrase.jsonl, eval/build_paraphrase.py).
pp = load_files("test_paraphrase.jsonl", "test_paraphrase.oa.jsonl")
for cond, tag in (("deployed", "Old"), ("v2_openalex", "NewOa"), ("v2_full", "New")):
    for key, kt in (("flagged", "Flagged"), ("found", "Found")):
        both(pp, cond, key, f"Pp{tag}{kt}")
paired(pp, "v2_full", "deployed", "flagged", "Pp")
_ppf = HERE.parent / "eval" / "data" / "paraphrase.jsonl"
if _ppf.exists():
    _ov = [json.loads(l).get("overlap") for l in _ppf.open()]
    _ov = [o for o in _ov if isinstance(o, (int, float))]
    mac("PpOverlapSrc", f"{100 * sum(_ov) / len(_ov):.0f}\\%" if _ov else "--")
else:
    mac("PpOverlapSrc", "--")

# Word overlap of the one-sentence short versions with their source abstracts.
_vf = HERE.parent / "eval" / "data" / "variants.jsonl"
if _vf.exists():
    sys.path.insert(0, str(HERE.parent / "eval"))
    import overlap as _ovm  # noqa: E402
    _papers = _ovm.load_papers()
    _vals = []
    for _l in _vf.open():
        _v = json.loads(_l)
        _sh = _v.get("short") or _v.get("idea_short")
        _pp = _papers.get(_v.get("arxiv_id"))
        if _sh and _pp:
            _vals.append(_ovm.overlap(_sh, _ovm.source_text(_pp)))
    mac("ShortOverlapSrc", f"{100 * sum(_vals) / len(_vals):.0f}\\%" if _vals else "--")
else:
    mac("ShortOverlapSrc", "--")

# Self-improvement loop (eval/rsi.py: plain loop; eval/rsi2.py: loop with a validation gate).
_r2f = HERE.parent / "eval" / "results" / "rsi2.json"
if _r2f.exists():
    _r2 = json.load(_r2f.open())
    _hm, _hp, _pt = _r2["heldout_main_reviewer"], _r2["heldout_panel_reviewer"], _r2["paired_tests"]
    def _p(x):
        return "p<0.001" if x < 0.001 else f"p={x:.3f}" if x < 0.01 else f"p={x:.2f}"
    mac("RsiNone", f"{_hm['none']['mean']:.1f}")
    mac("RsiFirst", f"{_hm['r0']['mean']:.1f}")
    mac("RsiLast", f"{_hm['r3']['mean']:.1f}")
    _a = _pt["r3_vs_none"]["main_reviewer"]
    mac("RsiGain", f"{_a['mean_diff']:+.2f}"); mac("RsiGainP", _p(_a["p"]))
    mac("RsiUp", f"{_a['ideas_up']} of {_a['ideas_up'] + _a['ideas_down'] + (9 - _a['n'])}")
    _b = _pt["r3_vs_none"]["panel_reviewer"]
    mac("RsiPanelGain", f"{_b['mean_diff']:+.2f}"); mac("RsiPanelP", _p(_b["p"]))
    _c = _pt["r3_vs_r0"]["main_reviewer"]
    mac("RsiRounds", f"{_c['mean_diff']:+.2f}"); mac("RsiRoundsP", _p(_c["p"]))
    _d = _pt["r0_vs_none"]["main_reviewer"]
    mac("RsiFirstGain", f"{_d['mean_diff']:+.2f}"); mac("RsiFirstP", _p(_d["p"]))
    mac("RsiFirstUp", f"{_d['ideas_up']} of 9")
    mac("RsiPanelFirstP", _p(_pt["r0_vs_none"]["panel_reviewer"]["p"]))
    mac("RsiPanelFirstGain", f"{_pt['r0_vs_none']['panel_reviewer']['mean_diff']:+.2f}")
    _pc0 = {k: _r2["per_criterion_change"]["r3_minus_none"][k] - _r2["per_criterion_change"]["r3_minus_r0"][k]
            for k in _r2["per_criterion_change"]["r3_minus_none"]}
    for _k, _n in [("feasibility", "Feas"), ("timeline", "Time"), ("data_honesty", "Data"), ("falsifiability", "Fals")]:
        mac(f"RsiFirstCrit{_n}", f"{_pc0[_k]:+.1f}".replace("-", "$-$"))
    _rt0 = _r2["rounds_table"]
    mac("RsiRoundOneRules", str(_rt0[0]["rules_at_end"] - _rt0[0]["rules_at_start"]))
    mac("RsiRoundThreeRules", str(_rt0[2]["rules_at_end"] - _rt0[2]["rules_at_start"]))
    mac("RsiRoundOneScore", f"{_rt0[0]['heldout_main']:.2f}")
    mac("RsiRoundTwoScore", f"{_rt0[1]['heldout_main']:.2f}")
    mac("RsiWordsFirst", f"{_rt0[0]['heldout_words']:.0f}")
    mac("RsiDrift", f"{abs(round(_rt0[0]['heldout_main'], 2) - round(_rt0[1]['heldout_main'], 2)):.2f}")
    mac("RsiWordsNone", f"{_hm['none']['mean_words']:.0f}"); mac("RsiWordsLast", f"{_hm['r3']['mean_words']:.0f}")
    _rt = _r2["rounds_table"]
    mac("RsiRulesLast", str(_rt[-1]["rules_at_end"]))
    mac("RsiRejected", str(sum(1 for r in _rt if not r["candidates_accepted"])))
    _pc = _r2["per_criterion_change"]["r3_minus_none"]
    for _k, _n in [("feasibility", "Feas"), ("timeline", "Time"), ("data_honesty", "Data"), ("falsifiability", "Fals")]:
        mac(f"RsiCrit{_n}", f"{_pc[_k]:+.1f}".replace("-", "$-$"))
    mac("RsiCost", f"\\${_r2['cost_usd_total']:.2f}")
    _o = _r2["original_loop_corrected"]["paired_tests"]
    mac("RsiOldGain", f"{_o['r3_vs_none']['mean_diff']:+.2f}"); mac("RsiOldP", _p(_o["r3_vs_none"]["p"]))
    mac("RsiOldRounds", f"{_o['r3_vs_r0']['mean_diff']:+.2f}")
    mac("RsiOldFirstGain", f"{_o['r0_vs_none']['mean_diff']:+.2f}"); mac("RsiOldFirstP", _p(_o["r0_vs_none"]["p"]))
    mac("RsiProdGain", f"{_o['production_vs_none']['mean_diff']:+.2f}"); mac("RsiProdP", _p(_o["production_vs_none"]["p"]))

def _ci(ci):
    """Wilson 95% interval of a win rate, as a percent range."""
    return f"{100 * ci[0]:.0f}--{100 * ci[1]:.0f}\\%" if ci else "n/a"


# Blind pairwise judge from another model family (eval/rsi_xjudge.py).
_xf = HERE.parent / "eval" / "results" / "rsi_xjudge.json"
if _xf.exists():
    _x = json.load(_xf.open())
    mac("XjModel", _x["judge"]["model"])
    for _cmp, _t in (("rsi2:none_vs_r0", "First"), ("rsi2:none_vs_r3", "Last")):
        _c = _x["comparisons"][_cmp]
        _dec = _c["treatment_wins"] + _c["treatment_losses"]
        mac(f"Xj{_t}Win", f"{_c['treatment_wins']} of {_dec}")
        mac(f"Xj{_t}P", f"p={_c['sign_test_p_pairs']:.2f}")
        mac(f"Xj{_t}CI", _ci(_c.get("wilson95")))
    _c = _x["comparisons"]["rsi2:r0_vs_r3"]
    mac("XjRoundsWin", f"{_c['treatment_wins']} of {_c['treatment_wins'] + _c['treatment_losses']}")
    mac("XjRoundsP", f"p={_c['sign_test_p_pairs']:.2f}")
    _pairs = {}
    for _l in (HERE.parent / "eval" / "results" / "rsi_xjudge.jsonl").open():
        _j = json.loads(_l)
        if "error" not in _j and _j.get("cmp") in ("rsi2:none_vs_r0", "rsi2:none_vs_r3"):
            _pairs[(_j["cmp"], _j["idea"], _j["sample"])] = _j["words_treatment"] > _j["words_control"]
    mac("XjLonger", f"{sum(_pairs.values())} of {len(_pairs)}")

# Length-matched rerun of round one (eval/rsi_lenmatch.py): both arms under one word limit.
_lf = HERE.parent / "eval" / "results" / "rsi_lenmatch.json"
if _lf.exists():
    _m = json.load(_lf.open())
    _g, _w, _jd = _m["grok"], _m["words"], _m["judge"]
    mac("LmLimit", str(_m["word_limit"]))
    mac("LmNone", f"{_g['mean_none']:.1f}"); mac("LmFirst", f"{_g['mean_r0']:.1f}")
    mac("LmGain", f"{_g['gain']:+.2f}".replace("-", "$-$")); mac("LmP", _p(_g["wilcoxon"]["p"]))
    mac("LmUp", f"{_g['ideas_up']} of {_m['ideas']}")
    mac("LmWordsNone", str(round(_w["mean_none"]))); mac("LmWordsFirst", str(round(_w["mean_r0"])))
    mac("LmJudgeWin", f"{_jd['r0_wins']} of {_jd['r0_wins'] + _jd['none_wins']}")
    mac("LmJudgeP", f"p={_jd['sign_test_p']:.2f}" if _jd["sign_test_p"] is not None else "p=n/a")
    mac("LmJudgeCI", _ci(_jd.get("wilson95_r0_win_rate")))
    mac("LmLonger", f"{_jd['r0_draft_longer_in_pairs']} of {_jd['pairs']}")

# Second outside judge, Claude (eval/rsi_cjudge.py), same protocol as rsi_xjudge.py.
_cf = HERE.parent / "eval" / "results" / "rsi_cjudge.json"
if _cf.exists():
    _cj = json.load(_cf.open())
    mac("CjModel", "Claude Opus 5.5" if _cj["judge"]["model"] == "claude-opus-5-5" else _cj["judge"]["model"])
    _ps = []
    for _cmp, _t in (("rsi2:none_vs_r0", "First"), ("rsi2:none_vs_r3", "Last"),
                     ("rsi2:r0_vs_r3", "Rounds"), ("len600:none_vs_r0", "Len")):
        _c = _cj["comparisons"][_cmp]
        mac(f"Cj{_t}Win", f"{_c['treatment_wins']} of {_c['treatment_wins'] + _c['treatment_losses']}")
        mac(f"Cj{_t}P", f"p={_c['sign_test_p_pairs']:.2f}")
        mac(f"Cj{_t}CI", _ci(_c.get("wilson95")))
        _ps.append(_c["sign_test_p_pairs"])
    _ag = _cj["agreement_with_deepseek"]
    mac("CjAgree", f"{_ag['same_pair_result']} of {_ag['pairs_judged_by_both']}")
    mac("CjCost", f"\\${_cj['cost_usd']:.0f}")
    # smallest p over every outside-judge comparison reported in the main text
    if _xf.exists() and _lf.exists():
        _ps += [_x["comparisons"][k]["sign_test_p_pairs"] for k in ("rsi2:none_vs_r0", "rsi2:none_vs_r3")]
        _ps.append(_jd["sign_test_p"])
        mac("JudgeMinP", f"p$>${math.floor(min(_ps) * 100) / 100:.2f}")

cs = load_files("controls_same.jsonl")
for cond, tag in (("deployed", "Old"), ("v2_full", "New"), ("llm_only", "Llm"), ("v2_openalex", "NewOa"), ("v2_arxiv", "NewAx")):
    both(cs, cond, "any_ap", f"CtlSame{tag}AnyAp")
ctl = load("controls")
_k1, _n1 = rate(ctl, "v2_full", "any_ap"); _k2, _n2 = rate(cs, "v2_full", "any_ap")
mac("CtlAllN", str(_n1 + _n2)); mac("CtlAllNewAnyApCount", f"{_k1 + _k2} of {_n1 + _n2}")
for cond, tag in (("v2_full", "New"), ("deployed", "Old")):
    for name, bydict in (("Ctl", ctl), ("CtlSame", cs)):
        rows = list(bydict.get(cond, {}).values())
        part = sum(r.get("overlap") == "partial" for r in rows)
        mac(f"{name}{tag}Partial", f"{part} of {len(rows)}" if rows else "--")

ov = RES / "overlap.json"
if ov.exists():
    o = json.loads(ov.read_text())
    mac("OverlapSrc", f"{100 * o['en']['summary']['source_mean']:.0f}\\%")
    mac("OverlapRand", f"{100 * o['en']['summary']['random_mean']:.0f}\\%")
    mac("RwOverlapSrc", f"{100 * o['reworded']['summary']['source_mean']:.1f}\\%")
    mac("RwOverlapRand", f"{100 * o['reworded']['summary']['random_mean']:.0f}\\%")
    for t in ("low", "high"):
        tt = o["en_terciles"][t]
        mac(f"Ter{t.title()}New", f"{tt['v2_full']['flagged_pct']:.0f}\\%"); mac(f"Ter{t.title()}Old", f"{tt['deployed']['flagged_pct']:.0f}\\%")
        mac(f"Ter{t.title()}Range", f"{100 * tt['overlap_min']:.0f}--{100 * tt['overlap_max']:.0f}\\%")
    # Paired test inside the lowest overlap third, same split as eval/overlap.py by_tercile.
    _ord = sorted(o["en"]["items"], key=lambda r: (r["overlap_source"], r["key"]))
    _low = {r["key"] for r in _ord[: len(_ord) // 3]}
    _sub = {c: {k: v for k, v in en.get(c, {}).items() if k in _low} for c in ("v2_full", "deployed")}
    _pv, _x, _y, _n = paired_p(_sub, "v2_full", "deployed")
    mac("TerLowWins", str(_x)); mac("TerLowLosses", str(_y)); mac("TerLowP", fmt_p(_pv))

# Human check: the author's verdicts (eval/results/human_check.json, from eval/score_human.py --json).
hc = RES / "human_check.json"
if hc.exists():
    J = json.loads(hc.read_text())["judges"].get("author")
    if J:
        def kn(d, tag):
            mac(tag, f"{d['k']} of {d['n']}")
            mac(tag + "Lo", f"{100 * d['ci95'][0]:.0f}\\%")
        mac("HumanN", str(J["answered"]))
        kn(J["ap_precision"]["strict_sample"], "HumanApYes")
        mac("HumanApYesN", str(J["ap_precision"]["strict_sample"]["n"]))
        mac("HumanApAnchor", str(J["ap_precision"]["flagged_anchor_strict"]["n"]))
        kn(J["nonsource_named"]["labeled_partial_supported"], "HumanParSup")
        kn(J["nonsource_named"]["genuine_strict"], "HumanNonsrcYes")
        kn(J["controls"]["partial_supported"], "HumanCtlParSup")
        kn(J["controls"]["partial_actually_done"], "HumanCtlDone")

# Label stability (eval/stability.py), separation (eval/separation.py), lexical ranking (eval/leakage.py).
for _name in ("stability", "separation", "leakage"):
    _f = RES / f"{_name}.json"
    if not _f.exists():
        continue
    _d = json.loads(_f.read_text())
    if _name == "stability":
        mac("StabSame", f"{_d['identical_labels']} of {_d['items']}")
        mac("StabKappa", f"{_d['fleiss_kappa_3label']:.2f}")
        _fl = [v["flagged"] for v in _d["per_run"].values()]
        mac("StabFlagLo", str(min(_fl))); mac("StabFlagHi", str(max(_fl)))
    elif _name == "separation":
        for _c, _t in (("v2_full", "New"), ("deployed", "Old")):
            _ctl = _d["conditions"][_c]["controls"]
            mac(f"Auroc{_t}", f"{_ctl['auroc']:.2f}")
            mac(f"Auroc{_t}Ci", "{:.2f}--{:.2f}".format(*_ctl["auroc_ci95"]))
    else:
        _ip = _d["summary"]["among_in_pool"]
        mac("LexInPool", str(_ip["n"])); mac("LexBmFirst", str(_ip["bm25_raw_rank1"])); mac("LexRerankFirst", str(_ip["rerank_rank1"]))

# Deployment: the public instance's own counters (eval/results/live_stats.json, saved from /api/stats).
live = RES / "live_stats.json"
if live.exists():
    st = json.loads(live.read_text())
    mac("LiveRuns", f"{st['runs']:,}"); mac("LiveProposals", f"{st['proposals']:,}")
    mac("LivePapers", f"{st['papers_indexed']:,}"); mac("LiveDate", "{} December 2026".format(int(st["fetched_utc"][8:10])))
else:
    for k in ("LiveRuns", "LiveProposals", "LivePapers", "LiveDate"):
        mac(k, "--")

# Larger review-loop test with two outside judges (eval/rsi3.py, plan eval/RSI3_PREREG.md) and its
# rerun with claims of work not done forbidden in both arms (eval/rsi3b.py, plan eval/RSI3B_PREREG.md).
_r3f, _r3bf = RES / "rsi3.json", RES / "rsi3b.json"
if _r3f.exists() and _r3bf.exists():
    _r3, _r3b = json.loads(_r3f.read_text()), json.loads(_r3bf.read_text())

    def _share(c):
        return f"{100 * c['favour_rules'] / (c['favour_rules'] + c['favour_none']):.0f}\\%"

    def _wins(c):
        return f"{c['favour_rules']} of {c['favour_rules'] + c['favour_none']}"

    def _jud(tag, c):
        mac(f"{tag}Pct", _share(c)); mac(f"{tag}Win", _wins(c))
        mac(f"{tag}CI", _ci(c["wilson95"])); mac(f"{tag}P", fmt_p(c["p_exact_two_sided"]))

    _s3, _s3b = _r3["settings"], _r3b["settings"]
    assert _s3["rules_text"] == _s3b["rules_text"] and _r3["ideas"]["n"] == _r3b["ideas"]["n"]
    mac("RtN", str(_r3["ideas"]["n"])); mac("RtRules", str(_s3["n_rules"])); mac("RtLimit", str(_s3["word_limit"]))
    mac("RtSeed", str(_s3["seed"]))
    _jud("Rt", _r3["primary"])
    _jud("RtDs", _r3["secondary_exploratory"]["per_judge"]["deepseek"])
    _jud("RtCl", _r3["secondary_exploratory"]["per_judge"]["claude"])
    _jud("RtbDs", _r3b["secondary_exploratory"]["per_judge"]["deepseek"])
    _jud("RtbPrim", _r3b["primary"])
    _jud("RtbCl", _r3b["subsets"]["claude_complete_pairs"])
    _jud("RtbNeither", _r3b["subsets"]["neither_draft_flagged"])
    mac("RtbClPairs", str(_r3b["subsets"]["claude_complete_pairs"]["pairs"]))
    _clj = _r3b["secondary_exploratory"]["per_judge"]["claude"]
    mac("RtbClJudged", f"{_clj['single_judgments']} of {2 * _r3b['ideas']['n']}")
    mac("RtMissing", str(_r3["primary"]["pairs_with_a_missing_judge"]))
    # DeepSeek at equal length (logistic fit on the log length ratio, rsi3).
    _lg = _r3["secondary_exploratory"]["length"]["logistic_on_log_length_ratio"]["deepseek"]
    mac("RtDsEqLen", f"{100 * _lg['p_rules_at_equal_length']:.0f}\\%")
    # Claims of work not done, by the fixed text pattern (written while reading rsi3 drafts).
    _fb = _r3b["fabrication"]
    mac("RtFlagRules", str(_fb["rsi3_same_regex"]["rules"])); mac("RtFlagNone", str(_fb["rsi3_same_regex"]["none"]))
    mac("RtbFlagRules", str(_fb["rules"]["flagged"])); mac("RtbFlagNone", str(_fb["none"]["flagged"]))
    # Links in the rerun's final drafts, HTTP-checked by eval/check_links.py (dead = 404/410; a lower bound).
    _lkf = RES / "rsi3b_links.json"
    if _lkf.exists():
        _lk = json.loads(_lkf.read_text())
        _lr, _ln0 = _lk["arms"]["rules"], _lk["arms"]["none"]
        mac("RtbDeadRules", str(_lr["drafts_with_a_dead_url"])); mac("RtbDeadNone", str(_ln0["drafts_with_a_dead_url"]))
        mac("RtbUrlRules", str(_lr["drafts_with_any_url"])); mac("RtbUrlNone", str(_ln0["drafts_with_any_url"]))
        mac("RtbGitRules", str(_lr["github_mentions"])); mac("RtbGitNone", str(_ln0["github_mentions"]))
        mac("RtbGitDead", str(_lr["github_mentions_dead"]))
        mac("RtbUrlsChecked", str(_lk["unique_urls_checked"]))
        mac("RtbLinkDate", "{} December {}".format(int(_lk["checked_at_utc"][8:10]), _lk["checked_at_utc"][:4]))
    else:
        print("WARNING: rsi3b_links.json missing; link macros not written")
    _sp = _fb["spot_check"]["by_arm"]["rules"]
    mac("RtbSpotFab", f"{_sp.get('fabricated', 0)} of {sum(_sp.values())}")
    # Per idea, how DeepSeek's pair result moved from rsi3 to rsi3b (exact two-sided sign test).
    _a = {q["idea"]: q["judges"]["deepseek"]["result"] for q in _r3["pairs_detail"]}
    _b = {q["idea"]: q["judges"]["deepseek"]["result"] for q in _r3b["pairs_detail"]}
    _up = sum(1 for k in _a if _b[k] > _a[k]); _dn = sum(1 for k in _a if _b[k] < _a[k])
    _n, _k = _up + _dn, min(_up, _dn)
    _ps = min(1.0, 2 * sum(math.comb(_n, i) for i in range(_k + 1)) / 2 ** _n)
    mac("RtShiftUp", str(_up)); mac("RtShiftDown", str(_dn)); mac("RtShiftP", fmt_p(_ps))
    # In-family Grok reviewer and lengths.
    for _tag, _d in (("Rt", _r3), ("Rtb", _r3b)):
        _g = _d["secondary_exploratory"]["grok_in_family_reviewer"]
        mac(f"{_tag}GrokNone", f"{_g['mean_none']:.2f}"); mac(f"{_tag}GrokRules", f"{_g['mean_rules']:.2f}")
        mac(f"{_tag}GrokGain", f"{_g['mean_diff']:+.2f}"); mac(f"{_tag}GrokP", fmt_p(_g["wilcoxon"]["p"]))
        mac(f"{_tag}GrokUp", f"{_g['ideas_up']} of {_d['ideas']['n']}")
        _ln = _d["secondary_exploratory"]["length"]
        mac(f"{_tag}WordsNone", f"{_ln['words_mean_none']:.0f}"); mac(f"{_tag}WordsRules", f"{_ln['words_mean_rules']:.0f}")
        mac(f"{_tag}Longer", f"{_ln['pairs_rules_longer']} of {_ln['pairs']}")
        mac(f"{_tag}Cost", f"\\${_d['cost']['total_usd']:.0f}")
    mac("RtbRedraft", str(_r3b["secondary_exploratory"]["length"]["redrafted_rules"]))
    mac("RtbOverLimit", str(_r3b["secondary_exploratory"]["length"]["over_limit_after_redraft_rules"]))
    mac("RtOverLimit", str(_r3["secondary_exploratory"]["length"]["over_limit_rules"]))
    _src = _r3["ideas"]["by_source"]
    mac("RtBench", str(_src["benchmark"])); mac("RtVenue", str(_src["venue"]))
    mac("RtCtl", str(_src["control_same"] + _src["control_cross"]))
else:
    print("WARNING: rsi3/rsi3b results missing; larger review-loop macros not written")

# Outside use of the public instance: totals only, from eval/live_usage.py (eval/results/live_usage.json).
# Lower bound drops the team's browsers, launch-day browsers and browsers with 8+ runs; upper bound drops only the team's.
_uf = RES / "live_usage.json"
if _uf.exists():
    import datetime as _dt
    _u = json.loads(_uf.read_text())

    def _day(s, year=True):
        d = _dt.date.fromisoformat(s)
        return f"{d.day} {d.strftime('%B')}" + (f" {d.year}" if year else "")

    for _tag, _key in (("Lo", "lower_bound"), ("Hi", "upper_bound")):
        _b = _u[_key]
        mac(f"Use{_tag}Browsers", str(_b["browsers"])); mac(f"Use{_tag}Runs", str(_b["runs"]))
        mac(f"Use{_tag}Props", str(_b["runs_with_proposal"])); mac(f"Use{_tag}PropBrowsers", str(_b["browsers_reaching_proposal"]))
        mac(f"Use{_tag}Back", str(_b["browsers_back_another_day"])); mac(f"Use{_tag}Multi", str(_b["browsers_with_2plus_runs"]))
        _pc = _b["runs_reaching_stage_pct"]
        for _st, _nm in (("papers", "Papers"), ("ideas", "Ideas"), ("prior-work check", "Check")):
            mac(f"Use{_tag}{_nm}Pct", f"{_pc[_st]}\\%")
        # The proposal share uses the same count as the proposal row of the table.
        mac(f"Use{_tag}PropPct", f"{100 * _b['runs_with_proposal'] / _b['runs']:.0f}\\%")
        mac(f"Use{_tag}Words", str(_b["interest_words_median"]))
        mac(f"Use{_tag}First", _day(_b["first_run"], year=False)); mac(f"Use{_tag}Last", _day(_b["last_run"]))
    mac("UseTeamBrowsers", str(_u["team_browsers_identified"]))
    mac("UseAllRuns", str(_u["all_runs_in_index"])); mac("UseNoCookie", str(_u["runs_without_browser_id"]))
    mac("UseHeavy", re.search(r"with (\d+)\+ runs", _u["lower_bound_rule"]).group(1))
    mac("UseTelDays", re.search(r"keeps (\d+) days", _u["telemetry_30d"]["note"]).group(1))
    _t = _u["telemetry_30d"]
    mac("UseTelFrom", _day(_t["window"][0], year=False)); mac("UseTelTo", _day(_t["window"][1]))
    mac("UseRatingsUp", str(_t["proposal_ratings"].get("up", 0))); mac("UseRatingsDown", str(_t["proposal_ratings"].get("down", 0)))
    mac("UseLoads", str(_t["app_loads"])); mac("UseLoadsBack", f"{_t['app_loads_returning_pct']}\\%")
    mac("UseTelRuns", str(_t["runs_created"])); mac("UseTelEdited", str(_t["runs_with_edited_search_phrases"]))
else:
    print("WARNING: eval/results/live_usage.json missing; usage macros not written")

# ---- Macros added in the December 16 edit: numbers that were typed by hand before. ----
DATA = HERE.parent / "eval" / "data"


def _lines(name):
    f = DATA / name
    return sum(1 for _ in f.open()) if f.exists() else None


# Benchmark sizes from the data files: all ideas, development split, and the two kinds of control.
_bench = _lines("ideas.jsonl")
if _bench is not None and macros.get("TestN", "--") != "--":
    mac("BenchN", str(_bench)); mac("DevN", str(_bench - int(macros["TestN"])))
mac("CtlCrossN", str(_lines("controls.jsonl") or "--")); mac("CtlSameN", str(_lines("controls_same.jsonl") or "--"))

# Upper end of the Wilson 95% interval for already-published labels on cross-field controls.
_k, _n = rate(ctl, "v2_full", "any_ap")
mac("CtlNewAnyApHi", f"{100 * wilson(_k, _n)[1]:.0f}\\%" if _n else "--")

# Middle overlap third (the text says the new check flags more in every third).
if ov.exists():
    _tm = o["en_terciles"]["mid"]
    mac("TerMidNew", f"{_tm['v2_full']['flagged_pct']:.0f}\\%"); mac("TerMidOld", f"{_tm['deployed']['flagged_pct']:.0f}\\%")

# Label stability: mean flagged rate over the three labeling runs (the headline run is one of them).
_sf = RES / "stability.json"
if _sf.exists():
    _sd = json.loads(_sf.read_text())
    mac("StabFlagMean", f"{100 * _sd['flagged_rate']['mean']:.0f}\\%")

# The text describes the labels alone as the score, so report the label-only AUROC.
_spf = RES / "separation.json"
if _spf.exists():
    _sp = json.loads(_spf.read_text())
    for _c, _t in (("v2_full", "New"), ("deployed", "Old")):
        _cc = _sp["conditions"][_c]["controls"]
        if "auroc_label_only" in _cc:
            mac(f"Auroc{_t}", f"{_cc['auroc_label_only']:.2f}")
            mac(f"Auroc{_t}Ci", "{:.2f}--{:.2f}".format(*_cc["auroc_label_only_ci95"]))

# Human check: median seconds per judged pair.
if hc.exists() and J:
    mac("HumanSecs", f"{J['seconds_per_item_median']:.0f}")

# Live rule list: its size (from /api/stats) and how many of our runs its rules came from.
if live.exists():
    mac("LiveRules", str(st["guardrails_learned"]))
_prf = RES / "rsi_prod_rules.json"
if _prf.exists():
    _pr = json.loads(_prf.read_text())
    mac("LiveRuleRuns", str(len({r["learned_from"] for r in _pr})))

# OpenAlex list price per search (a constant, kept here with the model prices above).
mac("OpenAlexPrice", "0.001")

# Review-loop experiment: idea counts, merge threshold and held-out composition (eval/rsi2.py).
if _r2f.exists():
    _set = _r2["settings"]
    _held = list(_hm["none"]["per_idea"])
    _train = set(_set["half_a"]) | set(_set["half_b"])
    mac("RsiHeldN", str(len(_held))); mac("RsiTrainN", str(len(_train))); mac("RsiAllN", str(len(_held) + len(_train)))
    mac("RsiMergeAbove", str(_set["consolidate_above"]))
    _fields = {}
    for _l in (RES / "rsi2.jsonl").open():
        _j = json.loads(_l)
        if _j.get("phase") == "heldout" and "idea" in _j:
            _fields[_j["idea"]] = _j.get("field") or ""
    mac("RsiHeldNonEn", str(sum("question)" in f for f in _fields.values())))
    mac("RsiHeldDet", str(sum(f == "object detection" for f in _fields.values())))
    # RsiHeldSameRun (object-detection ideas from one run) is set in the final-edit block below.

# Outside judges: pairs per comparison and the win rate a sign test needs over the counted-pair
# range of the four main-text comparisons (round one against no rules, with and without the limit).
if _xf.exists() and _cf.exists() and _lf.exists():
    _x = json.load(_xf.open()); _cj = json.load(_cf.open()); _jd = json.load(_lf.open())["judge"]
    mac("JudgePairs", str(_x["comparisons"]["rsi2:none_vs_r0"]["pairs"]))
    mac("XjRoundsPairs", str(_x["comparisons"]["rsi2:r0_vs_r3"]["pairs"]))
    _counted = [_x["comparisons"]["rsi2:none_vs_r0"]["treatment_wins"] + _x["comparisons"]["rsi2:none_vs_r0"]["treatment_losses"],
                _cj["comparisons"]["rsi2:none_vs_r0"]["treatment_wins"] + _cj["comparisons"]["rsi2:none_vs_r0"]["treatment_losses"],
                _jd["r0_wins"] + _jd["none_wins"],
                _cj["comparisons"]["len600:none_vs_r0"]["treatment_wins"] + _cj["comparisons"]["len600:none_vs_r0"]["treatment_losses"]]

    def _sign_p(k, n):
        tail = sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n
        return min(1.0, 2 * tail)

    _need = [min(k for k in range(n + 1) if k > n / 2 and _sign_p(k, n) < 0.05) / n for n in range(min(_counted), max(_counted) + 1)]
    mac("SignPairsLo", str(min(_counted))); mac("SignPairsHi", str(max(_counted)))
    mac("SignMinRate", f"{100 * min(_need):.0f}\\%")

# ---- Macros added in the final edit (December 16): counts that were still typed by hand. ----
_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
          9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
_TIMES = {1: "once", 2: "twice", 3: "three times"}


def _w(n):
    return _WORDS.get(n, str(n))


def _even_split(rows, field):
    """(items per group, number of groups) when every group has the same size, else (None, None)."""
    c = defaultdict(int)
    for r in rows:
        c[r.get(field)] += 1
    sizes = set(c.values())
    return (sizes.pop(), len(c)) if len(sizes) == 1 else (None, None)


# Benchmark sampling: arXiv papers per primary category, venue papers per OpenAlex field.
for _fn, _field, _t in (("papers.jsonl", "category", "Bench"), ("venue_papers.jsonl", "field", "Venue")):
    _f = DATA / _fn
    _per, _groups = _even_split([json.loads(l) for l in _f.open()], _field) if _f.exists() else (None, None)
    _lbl = "Cat" if _t == "Bench" else "Field"
    mac(f"{_t}Per{_lbl}", _w(_per) if _per else "--"); mac(f"{_t}{_lbl}s", _w(_groups) if _groups else "--")

# Translated ideas per language (same count for every language in test_xx).
_per, _nl = _even_split(list(xx.get("v2_full", {}).values()), "lang")
mac("XxPerLang", str(_per) if _per else "--")

# Found sources outside the eight labeled works: only the AI Scientist check, which reads its own
# results over several rounds, may have them (Table 1 caption says so).
_outside = sorted({r["cond"] for f in ("test_en.jsonl", "test_en.oa.jsonl", "test_en.ablation.jsonl", "test_en.ais.jsonl")
                   if (RES / f).exists() for r in map(json.loads, (RES / f).open())
                   if r.get("gold_rank") is not None and r["gold_rank"] > 8})
assert set(_outside) <= {"ai_scientist"}, f"found sources ranked below 8 in {_outside}: fix the Table 1 caption"
mac("AisFoundOutsideCount", str(sum(1 for r in abl.get("ai_scientist", {}).values()
                                     if r.get("gold_rank") is not None and r["gold_rank"] > 8)))

# Review loop (eval/rsi2.py): split sizes, acceptance-test drafts, panel score range.
if _r2f.exists():
    _set = _r2["settings"]
    mac("RsiHalfN", _w(len(_set["half_a"])))
    mac("RsiGateTimes", _TIMES.get(_set["samples_gate"], f"{_set['samples_gate']} times"))
    mac("RsiGateDrafts", _w(len(_set["half_a"]) * _set["samples_gate"]))
    _pd = {int(k): v for k, v in _r2["panel_score_distribution_heldout"].items() if v > 0}
    mac("RsiPanelMin", str(min(_pd))); mac("RsiPanelMax", str(max(_pd)))
    # The text says "Of those [object-detection ideas], N come from one run".
    _det_runs = defaultdict(int)
    for _i, _fld in _fields.items():
        if _fld == "object detection":
            _det_runs[_i.split(":")[0]] += 1
    mac("RsiHeldSameRun", str(max(_det_runs.values())) if _det_runs else "--")

# Earlier loop (eval/rsi.py): its rule cap and the round in which the list first reached it.
# The cap is lacuna/config.py GUARDRAILS_MAX as recorded in that run's settings; the live list
# runs with the same setting.
_r1f = RES / "rsi.json"
if _r1f.exists():
    _r1 = json.load(_r1f.open())
    _cap = _r1["settings"]["guardrails_max"]
    mac("RsiOldCap", str(_cap)); mac("LiveRuleCap", str(_cap))
    _rc = _r1["rule_counts"]
    mac("RsiOldTimes", _TIMES.get(_r1["settings"]["samples_per_heldout_idea"], "--"))
    if live.exists() and st["guardrails_learned"] != _cap:
        print(f"warning: live list has {st['guardrails_learned']} rules, cap {_cap}: Section 2 says it is full")
    _hit = [int(k[1:]) for k in sorted(_rc) if k[:1] == "r" and k[1:].isdigit() and _rc[k] >= _cap]
    mac("RsiOldCapRound", _w(min(_hit) + 1) if _hit else "--")

out = ["% Generated by tools/make_numbers.py from eval/results; do not edit by hand."]
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(HERE / "numbers.tex").write_text("\n".join(out) + "\n")
print(f"{len(macros)} macros; headline flagged new {macros['NewFlagged']} vs old {macros['OldFlagged']} ({macros['NewVsOldP']})")

# Figure of the review loop (fig/rsi.pdf), built from the same result files.
try:
    import runpy
    runpy.run_path(str(HERE / "tools" / "make_fig_rsi.py"), run_name="__main__")
except Exception as e:  # the macros above must still be written if matplotlib is missing
    print(f"warning: fig/rsi.pdf not rebuilt ({e})")
