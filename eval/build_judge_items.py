"""Build the items for the human check (eval/judge.py): one idea and one paper the check named.

Each item pairs a benchmark idea with the work the new check (v2_full) named as closest, so
a person can say whether that paper already does the idea. Reads only local files: result
rows in eval/results, abstracts from eval/cache, .arxiv_cache and the benchmark data. No
network calls. Deterministic (seed), and safe to rerun as more results land: item ids are
stable, and every item someone has already judged is kept.

Strata (the system label and category are stored but never shown to the judge):
  nonsource_ap   source sets, labeled already_published, named work is not the source
  control_ap     controls labeled already_published (no source exists)
  nearmiss_ap    near-miss variants labeled already_published
  nonsource_par  source sets, labeled partial, named work is not the source
  control_par    controls labeled partial
  flagged        labeled already_published and the named work is the source (sanity anchor)

Selection under the cap: the three *_ap strata first, then up to --anchors flagged rows,
then the partial strata, sampled in proportion to their sizes when they do not all fit.

  .venv/bin/python eval/build_judge_items.py            # writes eval/data/judge_items.jsonl
  .venv/bin/python eval/build_judge_items.py --cap 60 --anchors 15 --seed 2027
"""

import argparse
import glob
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
DATA = EVAL / "data"
RESULTS = EVAL / "results"
OUT = DATA / "judge_items.jsonl"

# Result sets that feed the human check (dev was used for tuning, so it is left out).
SETS = {"test_en": "source", "test_xx": "source", "venue": "source", "controls": "control",
        "test_nearmiss": "nearmiss"}
COND = "v2_full"
AP, PAR = "already_published", "partial"
STRATA_ORDER = ["nonsource_ap", "control_ap", "nearmiss_ap", "flagged", "nonsource_par", "control_par"]


def norm_id(i):
    i = (i or "").strip()
    if i.startswith("openalex:"):
        return i
    return re.sub(r"v\d+$", "", i)


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def stable_id(*parts):
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- result rows

def load_rows():
    """v2_full rows from every result file (arXiv-phase and .oa files), unblocked only.

    Returns {set_name: [row, ...]} with set_name like test_en, controls, venue.
    """
    out = defaultdict(list)
    for f in sorted(glob.glob(str(RESULTS / "*.jsonl"))):
        name = Path(f).name
        if name.startswith("human_judgments"):
            continue
        base = name[: -len(".jsonl")]
        base = base[: -len(".oa")] if base.endswith(".oa") else base
        if base not in SETS:
            continue
        try:
            lines = Path(f).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:  # a line being written right now
                continue
            if r.get("cond") != COND or r.get("arxiv_blocked") or r.get("openalex_blocked"):
                continue
            r["_set"] = base
            out[base].append(r)
    # A rerun (--redo-blocked) can leave two rows for one key; keep the last.
    for s, rows in out.items():
        last = {}
        for r in rows:
            last[(r["key"], r.get("lang"))] = r
        out[s] = list(last.values())
    return out


def stratum(set_name, row):
    kind = SETS[set_name]
    label, idx = row.get("overlap"), row.get("match_index")
    if not idx or label not in (AP, PAR):
        return None
    gold = bool(row.get("match_is_gold"))
    if kind == "control":
        return "control_ap" if label == AP else "control_par"
    if kind == "nearmiss":
        return "nearmiss_ap" if label == AP else None
    if gold:
        return "flagged" if label == AP else None
    return "nonsource_ap" if label == AP else "nonsource_par"


def strata_population(rows_by_set=None):
    """Number of rows in each stratum (for weighting in score_human.py)."""
    rows_by_set = rows_by_set if rows_by_set is not None else load_rows()
    c = Counter()
    for s, rows in rows_by_set.items():
        for r in rows:
            st = stratum(s, r)
            if st:
                c[st] += 1
    return c


# ---------------------------------------------------------------- texts

def load_ideas():
    """English idea text per benchmark key, per set kind."""
    ideas = {}
    for line in (DATA / "ideas.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        ideas[("source", r["arxiv_id"])] = r["idea_en"]
    vf = DATA / "variants.jsonl"
    if vf.exists():
        for line in vf.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("idea_nearmiss"):
                ideas[("nearmiss", r["arxiv_id"])] = r["idea_nearmiss"]
    vi = DATA / "venue_ideas.jsonl"
    if vi.exists():
        for line in vi.open(encoding="utf-8"):
            r = json.loads(line)
            ideas[("source", r["openalex_id"])] = r["idea_en"]
    for line in (DATA / "controls.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        ideas[("control", r["control_id"])] = r["idea_en"]
    return ideas


def paper_index():
    """Every paper record in the local caches, by normalized id and by normalized title."""
    by_id, by_title = {}, {}

    def add(d):
        if not d or not d.get("title"):
            return
        rec = {"title": d.get("title", "").strip(), "abstract": (d.get("abstract") or "").strip(),
               "venue": d.get("venue"), "year": d.get("year"), "source": d.get("source")}
        for key, table in ((norm_id(d.get("arxiv_id") or d.get("id")), by_id), (norm_title(d["title"]), by_title)):
            if not key:
                continue
            old = table.get(key)
            # Prefer a record with an abstract, then one with venue/year filled in.
            if old is None or (not old["abstract"] and rec["abstract"]) or \
                    (bool(old["abstract"]) == bool(rec["abstract"]) and not old.get("year") and rec.get("year")):
                table[key] = rec

    for line in (DATA / "papers.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        add({**d, "source": "arxiv", "venue": "arXiv"})
    vp = DATA / "venue_papers.jsonl"
    if vp.exists():
        for line in vp.open(encoding="utf-8"):
            d = json.loads(line)
            add({**d, "arxiv_id": "openalex:" + d["openalex_id"], "source": "openalex"})
    files = glob.glob(str(EVAL / "cache" / "*.json")) + glob.glob(str(EVAL / "cache" / "openalex" / "*.json")) \
        + glob.glob(str(ROOT / ".arxiv_cache" / "*.json"))
    for f in files:
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        papers = d.get("papers", []) if isinstance(d, dict) else d
        for p in papers if isinstance(papers, list) else []:
            if isinstance(p, dict):
                add(p)
    return by_id, by_title


def arxiv_year(pid):
    m = re.match(r"^(\d{2})(\d{2})\.\d{4,5}$", pid)
    if m:
        return 2000 + int(m.group(1))
    m = re.search(r"/(\d{2})\d{5}$", pid)
    if m:
        y = int(m.group(1))
        return 1900 + y if y > 90 else 2000 + y
    return None


def resolve(shown_entry, by_id, by_title):
    pid = norm_id(shown_entry.get("id"))
    rec = by_id.get(pid)
    if rec is None or not rec["abstract"]:
        rec = by_title.get(norm_title(shown_entry.get("title"))) or rec
    rec = dict(rec or {"title": shown_entry.get("title", ""), "abstract": "", "venue": None, "year": None})
    src = shown_entry.get("src") or rec.get("source") or "arxiv"
    venue = rec.get("venue")
    year = rec.get("year")
    if not pid.startswith("openalex:"):
        venue = venue or "arXiv"
        year = year or arxiv_year(pid)
    return {"title": rec["title"] or shown_entry.get("title", ""), "abstract": rec["abstract"],
            "venue": venue, "year": year, "src": src, "id": pid}


# ---------------------------------------------------------------- selection

def proportional(sizes, budget):
    """Largest-remainder split of budget across strata, never above a stratum's size."""
    total = sum(sizes.values())
    if budget <= 0 or total == 0:
        return {k: 0 for k in sizes}
    if total <= budget:
        return dict(sizes)
    quota = {k: budget * v / total for k, v in sizes.items()}
    take = {k: min(sizes[k], int(q)) for k, q in quota.items()}
    for k in sorted(sizes, key=lambda k: (-(quota[k] - int(quota[k])), k)):
        if sum(take.values()) >= budget:
            break
        if take[k] < sizes[k]:
            take[k] += 1
    return take


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=int, default=60, help="most new items (already-judged items are always kept)")
    ap.add_argument("--anchors", type=int, default=15, help="flagged rows (named work is the source) to include")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    rows_by_set = load_rows()
    ideas = load_ideas()
    by_id, by_title = paper_index()

    # Every candidate (idea, named paper) pair, deduplicated: an English idea and its
    # translation that named the same paper become one item.
    cands = {}
    for s in [s for s in SETS if s in rows_by_set]:
        kind = SETS[s]
        for r in sorted(rows_by_set[s], key=lambda r: (r["key"], r.get("lang", ""))):
            st = stratum(s, r)
            if not st:
                continue
            m = r["shown"][r["match_index"] - 1]
            idea = ideas.get((kind, r["key"]))
            if not idea:
                continue
            paper = resolve(m, by_id, by_title)
            iid = stable_id(kind, r["key"], paper["id"] or norm_title(paper["title"]))
            row_meta = {"set": s, "lang": r.get("lang"), "label": r["overlap"],
                        "named_is_source": bool(r.get("match_is_gold")), "stratum": st,
                        "match_index": r["match_index"]}
            if iid in cands:
                cands[iid]["rows"].append(row_meta)
                continue
            cands[iid] = {"id": iid, "idea": idea, "paper": paper, "key": r["key"], "kind": kind,
                          "stratum": st, "label": r["overlap"], "rows": [row_meta]}

    # Items someone has already judged stay in, whatever the cap.
    judged = set()
    for f in glob.glob(str(RESULTS / "human_judgments*.jsonl")):
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            try:
                judged.add(json.loads(line)["item_id"])
            except (ValueError, KeyError):
                pass
    old = {}
    if Path(args.out).exists():
        for line in Path(args.out).read_text(encoding="utf-8").splitlines():
            it = json.loads(line)
            old[it["id"]] = it
    kept = {i: cands.get(i, old.get(i)) for i in judged if i in cands or i in old}

    rng = random.Random(args.seed)
    by_stratum = defaultdict(list)
    for iid in sorted(cands):
        if iid not in kept:
            by_stratum[cands[iid]["stratum"]].append(iid)
    for st in by_stratum:
        rng.shuffle(by_stratum[st])
    # Kept items count toward their stratum's share, so reruns do not inflate it.
    kept_count = Counter(it["stratum"] for it in kept.values())

    budget = max(0, args.cap - len(kept))
    chosen = []

    def take(strata, limit):
        nonlocal budget
        sizes = {st: len(by_stratum.get(st, [])) for st in strata}
        n = proportional(sizes, min(budget, limit))
        for st in strata:
            chosen.extend(by_stratum.get(st, [])[: n[st]])
            by_stratum[st] = by_stratum.get(st, [])[n[st]:]
        budget -= sum(n.values())

    # Anchors are reserved before the partial rows but after the false-alarm candidates.
    anchors = max(0, args.anchors - kept_count["flagged"])
    reserve = max(0, min(anchors, len(by_stratum.get("flagged", [])), budget))
    budget -= reserve
    take(["nonsource_ap", "control_ap", "nearmiss_ap"], 10 ** 9)
    budget += reserve
    take(["flagged"], anchors)
    take(["nonsource_par", "control_par"], 10 ** 9)

    items = list(kept.values()) + [cands[i] for i in chosen]
    # Blind order: shuffled with the seed, but stable for items already on the list so a
    # rerun does not reorder what a judge has seen; new items go after them in random order.
    old_order = [i for i in old if i in {it["id"] for it in items}]
    pos = {i: n for n, i in enumerate(old_order)}
    new = sorted([it for it in items if it["id"] not in pos], key=lambda it: it["id"])
    random.Random(args.seed + 1).shuffle(new)
    items = sorted([it for it in items if it["id"] in pos], key=lambda it: pos[it["id"]]) + new

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    pop = strata_population(rows_by_set)
    got = Counter(it["stratum"] for it in items)
    no_abs = sum(1 for it in items if not it["paper"]["abstract"])
    print(f"{len(items)} items -> {args.out} ({len(kept)} kept because already judged)")
    print("rows per set:", {s: len(r) for s, r in sorted(rows_by_set.items())})
    for st in STRATA_ORDER:
        print(f"  {st:14s} {got[st]:3d} of {pop[st]}")
    print(f"items with no abstract in the local caches: {no_abs}")


if __name__ == "__main__":
    main()
