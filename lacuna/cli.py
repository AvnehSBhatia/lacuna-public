"""Command-line use of Lacuna, without the web UI.

    python -m lacuna novelty "Train a diffusion model to generate airfoils for target lift"
    python -m lacuna novelty --json "..."            # machine-readable verdict
    python -m lacuna run "how do bats navigate in clutter" --level undergraduate --pick 1

`novelty` runs only the prior-work check (about 20 s). `run` runs the whole
pipeline headless: subtopics, papers, cards, ideas, clusters, then the deep
dive and a drafted proposal for the idea ranked `--pick`. The run is saved
under runs/<id>/ like a web run, so it can be opened in the app afterwards.
Both need LACUNA_AZURE_API_KEY (see .env.example).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid


def _print_novelty(v: dict) -> None:
    labels = {"already_published": "ALREADY PUBLISHED", "partial": "PARTLY DONE BEFORE", "none_found": "NO CLOSE MATCH FOUND"}
    print(f"\nOverlap: {labels.get(v.get('overlap'), v.get('overlap'))}")
    m = v.get("overlap_match")
    if m:
        print(f"  closest: {m['title']}  {m.get('url') or ''}")
    print(f"Novelty confidence: {v['confidence']}  ({v['retrieved_count']} works searched in "
          f"{' + '.join({'arxiv': 'arXiv', 'openalex': 'OpenAlex'}.get(s, s) for s in (v.get('sources_searched') or ['arxiv']))})")
    print(f"Verdict: {v['verdict']}")
    if v.get("main_risk"):
        print(f"Main risk: {v['main_risk']}")
    for w in v.get("closest_works", [])[:5]:
        print(f"  - {w['title']}\n      similar: {w['similar_because']}\n      different: {w['different_because']}")


def cmd_novelty(args) -> int:
    from . import stages
    from .llm import LLMClient

    v = stages.deep_dive(LLMClient(), args.idea)
    if args.json:
        print(json.dumps(v, ensure_ascii=False, indent=1))
    else:
        _print_novelty(v)
    return 0


def cmd_run(args) -> int:
    from .pipeline import Pipeline

    run_id = args.run_id or uuid.uuid4().hex[:8]
    p = Pipeline(run_id)
    p.start(args.question, goal=args.goal, level=args.level)
    t0 = time.time()
    step = lambda msg: print(f"[{run_id} {time.time() - t0:6.1f}s] {msg}", file=sys.stderr, flush=True)
    step("reading the question"); subs = p.subtopics()
    step(f"subtopics: {', '.join(subs)}")
    step("surveying arXiv"); papers = p.fetch_papers()
    step(f"{len(papers)} papers selected"); p.build_cards()
    step("generating ideas (10 lenses per paper)"); ideas = p.generate_ideas()
    step(f"{len(ideas)} ideas; clustering and ranking"); ranked = p.cluster_and_rank()
    rows = [m["summary"] for c in ranked["clusters"] for m in c["members"]]
    if not rows:
        step("no ranked ideas"); return 1
    idea = rows[min(max(args.pick, 1), len(rows)) - 1]
    step(f"novelty check for: {idea[:90]}"); dive = p.deep_dive(idea)
    step("drafting the proposal"); prop = p.proposal(idea)
    if args.audit:
        step("self-audit"); p.audit_proposal(idea)
    usage = p.state.get("usage_total") or [0, 0]
    step(f"done: {usage[0]} tokens in, {usage[1]} tokens out")
    if args.json:
        print(json.dumps({"run_id": run_id, "idea": idea, "novelty": dive, "proposal": prop["sections"],
                          "usage_total": usage, "seconds": round(time.time() - t0, 1)},
                         ensure_ascii=False, indent=1))
    else:
        _print_novelty(dive)
        print(f"\nProposal written to {prop['path']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lacuna", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("novelty", help="check whether an idea has already been done")
    n.add_argument("idea")
    n.add_argument("--json", action="store_true")
    n.set_defaults(fn=cmd_novelty)
    r = sub.add_parser("run", help="run the full pipeline headless")
    r.add_argument("question")
    r.add_argument("--level", default="undergraduate", choices=["high school", "undergraduate", "advanced"])
    r.add_argument("--goal", default=None)
    r.add_argument("--pick", type=int, default=1, help="rank of the idea to take to a proposal")
    r.add_argument("--audit", action="store_true", help="also run the reasoning-model self-audit")
    r.add_argument("--run-id", default=None)
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return args.fn(args)
