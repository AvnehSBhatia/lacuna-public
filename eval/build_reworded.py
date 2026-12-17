"""Reworded test ideas: same problem and core approach, none of the source paper's words.

Answers the circularity concern (ideas paraphrase their source abstract, so a keyword search
may find the source by its own words). For each of the 96 test ideas the main model (Grok,
via LLMClient) rewrites the idea using no non-generic content word that occurs in the source
title or abstract: synonyms, and descriptions instead of names. Every rewrite is checked
with the same tokenizer as overlap.py; a rewrite that still shares words is retried (up to 3
times) with the offending words listed. A separate call, shown the abstract, judges whether
the rewrite still states the same problem and core approach (`faithful`).

Items are kept (`keep`) when the final rewrite shares fewer than 15% of its content words
with the source. run_prior_work.py --lang reworded runs the kept items.

Usage: .venv/bin/python eval/build_reworded.py [--limit N] [--force]
Writes eval/data/reworded.jsonl (resumable: items already written are skipped).
"""

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from lacuna.llm import LLMClient  # noqa: E402
from overlap import content_tokens, overlap, shared_words, source_text  # noqa: E402

DATA = ROOT / "eval" / "data"
OUT = DATA / "reworded.jsonl"
KEEP_BELOW = 0.15
MAX_WORDS = 60
RETRIES = 3

_lock = threading.Lock()
_tokens = {"in": 0, "out": 0}


def _usage(tin, tout):
    with _lock:
        _tokens["in"] += tin
        _tokens["out"] += tout


SYSTEM = ("You rewrite research ideas in different words while keeping their meaning exactly. "
          "Respond as strict JSON.")


def rewrite_prompt(paper: dict, idea: str, banned: list[str], offending: list[str] | None, previous: str | None) -> str:
    text = (
        f"Paper title: {paper['title']}\n\nPaper abstract: {paper['abstract']}\n\n"
        f"A student's research idea based on this paper:\n\"{idea}\"\n\n"
        "Rewrite the student's idea so that it keeps the SAME problem and the SAME core approach, "
        "but uses NONE of the content words that appear in the paper's title or abstract. Use "
        "synonyms and plain descriptions instead; describe named methods, datasets, models and "
        "acronyms by what they are or do instead of naming them. Different forms of a banned word "
        "(plural, -ing, -ed, -tion) are also banned. Generic words (method, model, approach, data, "
        "task, evaluate, improve, propose, test and the like) and function words are allowed. "
        f"Write 2 or 3 sentences, at most {MAX_WORDS} words, as a student proposal, with no "
        "results and no invented names.\n\n"
        f"Banned words: {', '.join(banned)}\n\n"
    )
    if previous and not offending:
        text += (f"Your previous rewrite was:\n\"{previous}\"\n\nIt is longer than {MAX_WORDS} words. "
                 "Shorten it without adding any banned word.\n\n")
    if previous and offending:
        text += (f"Your previous rewrite was:\n\"{previous}\"\n\nIt still used these banned words: "
                 f"{', '.join(offending)}. Replace every one of them (and their other forms) with "
                 "a synonym or a description, keeping the meaning.\n\n")
    return text + 'Return JSON: {"idea": "the rewritten idea"}'


JUDGE = (
    "Paper title: {title}\n\nPaper abstract: {abstract}\n\nA reworded research idea:\n\"{idea}\"\n\n"
    "Does the reworded idea describe the SAME problem and the SAME core approach as this paper "
    "(a reader who knows the paper would recognise it), even though it uses different words? "
    "Minor details may be missing.\n\n"
    'Return JSON: {{"same_problem": true|false, "same_approach": true|false, "note": "one short sentence"}}'
)


def banned_words(paper: dict) -> list[str]:
    seen, out = set(), []
    for w, s in content_tokens(source_text(paper)):
        if s not in seen:
            seen.add(s)
            out.append(w)
    return out


def build_one(paper: dict, idea: str) -> dict:
    client = LLMClient(on_usage=_usage)
    src = source_text(paper)
    banned = banned_words(paper)
    attempts = []
    text, offending = None, None  # previous rewrite and its banned words, for the retry prompt
    for attempt in range(1 + RETRIES):
        out = client.chat_json(SYSTEM, rewrite_prompt(paper, idea, banned, offending, text),
                               temperature=0.7 if attempt == 0 else 0.5, required_keys=["idea"])
        text = " ".join(str(out.get("idea") or "").split())
        offending = shared_words(text, src)
        attempts.append({"idea": text, "shared": offending, "overlap": round(overlap(text, src), 4),
                         "words": len(text.split())})
        if not offending and len(text.split()) <= MAX_WORDS:
            break
    # Keep the attempt with the lowest overlap (ties: the later one).
    best = min(reversed(attempts), key=lambda a: (a["overlap"], a["words"] > MAX_WORDS))
    judge = client.chat_json("You compare research ideas with papers. Respond as strict JSON.",
                             JUDGE.format(title=paper["title"], abstract=paper["abstract"], idea=best["idea"]),
                             temperature=0.0, required_keys=["same_problem", "same_approach"])
    as_bool = lambda v: v is True or str(v).strip().lower() == "true"
    faithful = as_bool(judge.get("same_problem")) and as_bool(judge.get("same_approach"))
    return {
        "arxiv_id": paper["arxiv_id"],
        "idea_en": idea,
        "idea_reworded": best["idea"],
        "overlap_en": round(overlap(idea, src), 4),
        "overlap_reworded": best["overlap"],
        "shared": best["shared"],
        "words": best["words"],
        "n_attempts": len(attempts),
        "attempts": attempts,
        "faithful": faithful,
        "judge": {"same_problem": as_bool(judge.get("same_problem")),
                  "same_approach": as_bool(judge.get("same_approach")),
                  "note": str(judge.get("note", ""))[:300]},
        "keep": best["overlap"] < KEEP_BELOW,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="rebuild items already in the output")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").open()}
    ideas = [json.loads(l) for l in (DATA / "ideas.jsonl").open()]
    todo = [r for r in ideas if papers[r["arxiv_id"]]["split"] == "test"]
    if args.limit:
        todo = todo[: args.limit]
    done = {}
    if out.exists() and not args.force:
        done = {json.loads(l)["arxiv_id"]: json.loads(l) for l in out.open()}
    todo = [r for r in todo if r["arxiv_id"] not in done]
    print(f"{len(todo)} to build, {len(done)} already in {out}", flush=True)
    rows = dict(done)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(build_one, papers[r["arxiv_id"]], r["idea_en"]): r["arxiv_id"] for r in todo}
        for i, f in enumerate(futs, 1):
            try:
                rows[futs[f]] = f.result()
            except Exception as exc:
                print("FAILED", futs[f], repr(exc)[:200], flush=True)
                continue
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)}  tokens in={_tokens['in']} out={_tokens['out']}", flush=True)
    # Written in ideas.jsonl order so the file is stable across reruns.
    order = [r["arxiv_id"] for r in ideas if r["arxiv_id"] in rows]
    tmp = out.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in order))
    os.replace(tmp, out)
    allr = [rows[k] for k in order]
    kept = [r for r in allr if r["keep"]]
    n = max(1, len(allr))
    print(f"\n{len(allr)} rewritten; kept {len(kept)} with overlap < {KEEP_BELOW:.0%}; "
          f"zero shared words: {sum(1 for r in allr if not r['shared'])}; "
          f"judged faithful: {sum(1 for r in allr if r['faithful'])} (kept and faithful: "
          f"{sum(1 for r in kept if r['faithful'])})")
    print(f"mean overlap: English {sum(r['overlap_en'] for r in allr) / n:.1%} -> reworded "
          f"{sum(r['overlap_reworded'] for r in allr) / n:.1%}")


if __name__ == "__main__":
    main()
