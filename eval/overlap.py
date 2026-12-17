"""How much of each idea's wording comes from its source paper? (the circularity check)

For every test idea we count its content words (lowercased, stopwords and generic research
words removed, light suffix stemming) and report the share that also appear in the source
paper's title + abstract. As a floor, the same share against 20 random other abstracts from
the benchmark (mean). Done for the English ideas (idea_en) and, when eval/data/reworded.jsonl
exists, for the reworded set (build_reworded.py).

It also splits the existing test_en results (read-only) into overlap terciles and reports
found / flagged for `deployed` and `v2_full` in each, to show whether detection depends on
how much wording the idea shares with its source.

Usage: .venv/bin/python eval/overlap.py [--out eval/results/overlap.json]
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "eval" / "data"
RESULTS = ROOT / "eval" / "results"

STOPWORDS = set("""
a about above across after again against all almost along already also although always am among an and
another any anyone anything are around as at away be became because become becomes been before being
below between beyond both but by can cannot could did do does doing done down during each either else
enough even ever every few for from further get gets given gives go had has have having he her here
hers him his how however i if in into is it its itself just less let like many may me might more most
much must my neither no nor not now of off often on once one only onto or other others otherwise our
ours out over own per perhaps rather same several she should since so some such than that the their
theirs them themselves then there therefore these they this those though through thus to together too
toward towards two under until up upon us very via was we well were what whatever when where whether
which while who whom whose why will with within without would yet you your three four five first second
instead whereas still across etc ie eg i.e e.g versus vs
""".split())

# Words any research idea or abstract uses regardless of topic. Shared generic words say
# nothing about whether an idea was copied from its abstract, so they are not counted.
GENERIC = set("""
approach approaches method methods methodology technique techniques framework frameworks system systems
model models modeling modelling paper papers work works study studies research propose proposed proposes
proposing present presents presented introduce introduces introduced show shows shown demonstrate
demonstrates result results finding findings experiment experiments experimental evaluate evaluates
evaluated evaluation evaluations performance perform performs improve improves improved improvement
improvements novel new existing current prior previous recent state art based using use used uses
problem problems task tasks setting settings test tests testing whether across various different
several multiple single large small high low better best good strong significant significantly
effective effectively efficient efficiently key main core simple general specific way ways able
data dataset datasets analysis analyze analyse measure measures measured measuring compare compared
comparing comparison baseline baselines achieve achieves achieved build builds building design designs
designed develop develops developed make makes made provide provides provided enable enables enabled
apply applies applied application applications instead rather also idea ideas aim aims goal goals
approach-based number set sets type types kind kinds level levels range part parts form forms case
cases first second third one two three four five term terms whole well often many much
""".split())

_SUFFIXES = ("izations", "ization", "ational", "ations", "ation", "ments", "ment", "ness", "ities", "ity",
             "ings", "ing", "edly", "ies", "ied", "ers", "er", "ed", "es", "ly", "s")


def stem(w: str) -> str:
    """Light suffix stripping: enough to merge plural / verb forms, never below 4 letters.
    A final silent 'e' is dropped so encode / encoded / encoding share one stem."""
    base = w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            if suf == "s" and w.endswith("ss"):
                break
            base = w[: -len(suf)]
            if suf in ("ies", "ied"):
                base += "y"
            break
    if base.endswith("e") and len(base) >= 5:
        base = base[:-1]
    return base


def content_tokens(text: str) -> list[tuple[str, str]]:
    """(surface word, stem) for every content word in text, in order."""
    out = []
    for w in re.findall(r"[a-z][a-z0-9]*", (text or "").lower()):
        if len(w) < 2 or w in STOPWORDS or w in GENERIC:
            continue
        s = stem(w)
        if s in GENERIC or stem(s) in GENERIC:
            continue
        out.append((w, s))
    return out


def stems(text: str) -> set[str]:
    return {s for _, s in content_tokens(text)}


def overlap(idea: str, source: str) -> float:
    """Share of the idea's distinct content stems that also occur in the source text."""
    a = stems(idea)
    if not a:
        return 0.0
    return len(a & stems(source)) / len(a)


def shared_words(idea: str, source: str) -> list[str]:
    """The idea's surface words whose stem occurs in the source (for retry prompts)."""
    src = stems(source)
    seen, out = set(), []
    for w, s in content_tokens(idea):
        if s in src and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def source_text(paper: dict) -> str:
    return f"{paper['title']}. {paper['abstract']}"


def load_papers() -> dict:
    return {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").open()}


def per_item(ideas: dict, papers: dict, n_random: int = 20, seed: int = 2027) -> list[dict]:
    ids = sorted(papers)
    rows = []
    for key in sorted(ideas):
        idea = ideas[key]
        rng = random.Random(f"{seed}:{key}")
        others = rng.sample([i for i in ids if i != key], n_random)
        rand = [overlap(idea, source_text(papers[o])) for o in others]
        rows.append({
            "key": key,
            "n_content": len(stems(idea)),
            "overlap_source": round(overlap(idea, source_text(papers[key])), 4),
            "overlap_random_mean": round(sum(rand) / len(rand), 4),
            "shared": shared_words(idea, source_text(papers[key])),
        })
    return rows


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    src = sorted(r["overlap_source"] for r in rows)
    rnd = [r["overlap_random_mean"] for r in rows]
    n = len(src)
    med = src[n // 2] if n % 2 else (src[n // 2 - 1] + src[n // 2]) / 2
    return {
        "n": n,
        "source_mean": round(sum(src) / n, 4),
        "source_median": round(med, 4),
        "source_min": src[0],
        "source_max": src[-1],
        "random_mean": round(sum(rnd) / n, 4),
        "below_15pct": sum(1 for x in src if x < 0.15),
    }


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.open():
        r = json.loads(line)
        if r.get("arxiv_blocked") or r.get("openalex_blocked"):
            continue
        out.append(r)
    return out


def by_tercile(items: list[dict], files: list[Path], conds=("deployed", "v2_full")) -> dict:
    """found / flagged per condition within overlap terciles (low / mid / high)."""
    res_by = defaultdict(dict)
    for f in files:
        for r in _rows(f):
            if r.get("lang") == "en" and r["cond"] in conds:
                res_by[r["cond"]][r["key"]] = r
    ordered = sorted(items, key=lambda r: (r["overlap_source"], r["key"]))
    n = len(ordered)
    cuts = [ordered[: n // 3], ordered[n // 3: 2 * n // 3], ordered[2 * n // 3:]]
    out = {}
    for name, group in zip(("low", "mid", "high"), cuts):
        keys = [r["key"] for r in group]
        ov = [r["overlap_source"] for r in group]
        g = {"n_items": len(keys), "overlap_min": min(ov), "overlap_max": max(ov),
             "overlap_mean": round(sum(ov) / len(ov), 4)}
        for c in conds:
            rows = [res_by[c][k] for k in keys if k in res_by[c]]
            found = sum(1 for r in rows if r.get("in_pool"))
            flagged = sum(1 for r in rows if r["overlap"] == "already_published" and r.get("match_is_gold"))
            g[c] = {"n": len(rows), "found": found, "flagged": flagged,
                    "found_pct": round(100 * found / len(rows), 1) if rows else None,
                    "flagged_pct": round(100 * flagged / len(rows), 1) if rows else None}
        out[name] = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "overlap.json"))
    args = ap.parse_args()
    papers = load_papers()
    test = {k for k, p in papers.items() if p["split"] == "test"}
    ideas_en = {}
    for line in (DATA / "ideas.jsonl").open():
        r = json.loads(line)
        if r["arxiv_id"] in test:
            ideas_en[r["arxiv_id"]] = r["idea_en"]
    en = per_item(ideas_en, papers)
    result = {
        "definition": ("share of the idea's distinct content-word stems (stopwords and generic research "
                       "words removed, light suffix stemming) that occur in the source title + abstract; "
                       "random = mean over 20 other benchmark abstracts (seeded per item)"),
        "en": {"summary": summary(en), "items": en},
        "en_terciles": by_tercile(en, [RESULTS / "test_en.jsonl", RESULTS / "test_en.oa.jsonl"]),
    }
    rw_path = DATA / "reworded.jsonl"
    if rw_path.exists():
        rw_all = [json.loads(l) for l in rw_path.open()]
        rw_ideas = {r["arxiv_id"]: r["idea_reworded"] for r in rw_all if r.get("keep")}
        rw = per_item(rw_ideas, papers)
        result["reworded"] = {"summary": summary(rw), "n_attempted": len(rw_all), "items": rw}
        rw_files = [RESULTS / "test_reworded.jsonl", RESULTS / "test_reworded.oa.jsonl"]
        if any(f.exists() for f in rw_files):
            # The same idea keys, scored on their reworded text.
            rw_rows = defaultdict(dict)
            for f in rw_files:
                for r in _rows(f):
                    rw_rows[r["cond"]][r["key"]] = r
            result["reworded_results"] = {
                c: {"n": len(d), "found": sum(1 for r in d.values() if r.get("in_pool")),
                    "flagged": sum(1 for r in d.values() if r["overlap"] == "already_published" and r.get("match_is_gold"))}
                for c, d in rw_rows.items()}
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))

    s = result["en"]["summary"]
    print(f"English test ideas (n={s['n']}): overlap with source mean {s['source_mean']:.1%} "
          f"(median {s['source_median']:.1%}), with 20 random abstracts {s['random_mean']:.1%}")
    if "reworded" in result:
        s = result["reworded"]["summary"]
        print(f"Reworded (kept {s['n']} of {result['reworded']['n_attempted']}): overlap with source mean "
              f"{s.get('source_mean', 0):.1%}, random {s.get('random_mean', 0):.1%}")
    print("\nterciles of English overlap   deployed found/flagged   v2_full found/flagged")
    for name, g in result["en_terciles"].items():
        d, v = g["deployed"], g["v2_full"]
        print(f"  {name:<4} {g['overlap_min']:.0%}-{g['overlap_max']:.0%} (n={g['n_items']})"
              f"      {d['found']}/{d['flagged']} of {d['n']}"
              f"                 {v['found']}/{v['flagged']} of {v['n']}")
    if "reworded_results" in result:
        print("\nreworded results:", json.dumps(result["reworded_results"]))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
