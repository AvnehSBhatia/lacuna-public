"""Outside use of the deployed app, as totals only, for the paper.

Reads production storage READ-ONLY (Upstash REST: HGETALL runs:meta, SCAN + LRANGE on
the 30-day telemetry lists t:YYYYMMDD) and writes eval/results/live_usage.json. The output
holds counts and shares only: no browser IDs, IP hashes, interests or proposal text.

Who counts as outside the team. Runs are keyed by an anonymous browser cookie (lac_uid).
  upper bound: every run with a cookie, minus the browsers of the team's own reviewed runs
               (the runs the live rules were learned from, eval/results/rsi_prod_rules.json).
  lower bound: also drops every browser active on launch day or the day after
               (2026-08-26/27, when the team tested the live site) and every browser
               with 8 or more runs. This removes some real users too, on purpose.
A browser is not a person: one person can use several browsers or clear cookies.
Organization runs (STEM Fellowship pilots the classroom features) are counted with
all other runs; no organization is broken out.

  .venv/bin/python eval/live_usage.py            # pull and write the summary
"""
from __future__ import annotations

import collections
import json
import statistics as st
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "results" / "live_usage.json"
LAUNCH_DAYS = ("2026-08-26", "2026-08-27")
HEAVY = 8
ORDER = ["ready", "subtopics_done", "papers_done", "cards_done", "ideas_done",
         "clusters_done", "deep_dive_done", "proposal_done"]
STAGE_NAMES = {"papers_done": "papers", "cards_done": "paper summaries", "ideas_done": "ideas",
               "deep_dive_done": "prior-work check", "proposal_done": "proposal"}


def _env() -> dict:
    env = {}
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


_E = _env()
_READ_ONLY = {"HGETALL", "LRANGE", "LLEN", "SCAN"}


def cmd(*args):
    assert args[0] in _READ_ONLY, "read-only client"
    r = requests.post(_E["UPSTASH_REDIS_REST_URL"], json=list(args), timeout=60,
                      headers={"Authorization": "Bearer " + _E["UPSTASH_REDIS_REST_TOKEN"]})
    r.raise_for_status()
    return r.json()["result"]


def pull():
    flat = cmd("HGETALL", "runs:meta")
    meta = {flat[i]: json.loads(flat[i + 1]) for i in range(0, len(flat), 2)}
    keys, cur = [], "0"
    while True:
        cur, ks = cmd("SCAN", cur, "MATCH", "t:*", "COUNT", 1000)
        keys += ks
        if cur == "0":
            break
    events = []
    for d in sorted(k for k in keys if k[2:].isdigit()):
        n = cmd("LLEN", d)
        for s in range(0, n, 1000):
            events += [json.loads(x) for x in cmd("LRANGE", d, s, s + 999)]
    return meta, events


def group_stats(us: dict) -> dict:
    runs = [x for r in us.values() for x in r]
    rank = collections.Counter(ORDER.index(x["status"]) for x in runs if x["status"] in ORDER)
    reach = {STAGE_NAMES[s]: sum(c for k, c in rank.items() if k >= i)
             for i, s in enumerate(ORDER) if s in STAGE_NAMES}
    with_prop = [x for x in runs if x.get("proposal_idea") is not None]
    return {
        "browsers": len(us),
        "runs": len(runs),
        "runs_with_proposal": len(with_prop),
        "browsers_reaching_proposal": sum(1 for r in us.values() if any(x.get("proposal_idea") is not None for x in r)),
        "browsers_back_another_day": sum(1 for r in us.values() if len({x["created_at"][:10] for x in r}) > 1),
        "browsers_with_2plus_runs": sum(1 for r in us.values() if len(r) > 1),
        "runs_reaching_stage": reach,
        "runs_reaching_stage_pct": {k: round(100 * v / len(runs)) for k, v in reach.items()},
        "interest_words_median": st.median(len(x["idea"].split()) for x in runs),
        "first_run": min(x["created_at"] for x in runs)[:10],
        "last_run": max(x["created_at"] for x in runs)[:10],
    }


def main():
    meta, events = pull()
    team_runs = {r["learned_from"].replace("run ", "") for r in
                 json.loads((ROOT / "eval" / "results" / "rsi_prod_rules.json").read_text())}
    team = {meta[r].get("uid") for r in team_runs if r in meta} - {None}
    by = collections.defaultdict(list)
    for v in meta.values():
        if v.get("uid"):
            by[v["uid"]].append(v)
    launch = lambda r: any(x["created_at"][:10] in LAUNCH_DAYS for x in r)  # noqa: E731
    upper = {u: r for u, r in by.items() if u not in team}
    lower = {u: r for u, r in upper.items() if not launch(r) and len(r) < HEAVY}

    E = lambda t: [e for e in events if e.get("e") == t]  # noqa: E731
    team_run_ids = {k for k, v in meta.items() if v.get("uid") in team}
    ratings = [e for e in E("ui:rating") if e.get("run") not in team_run_ids]
    boots = E("ui:boot")
    created = {e.get("run") for e in E("run_created")}
    edited = {e.get("run") for e in E("subtopics_edited")} & created
    level = collections.Counter(str(e.get("v")) for e in E("ui:opt") if e.get("k") == "level")
    waits = collections.defaultdict(list)
    for e in E("ui:stage_wait"):
        if e.get("ms"):
            waits[e.get("label")].append(e["ms"] / 1000)
    ats = [e.get("at") for e in events if isinstance(e.get("at"), (int, float))]
    from datetime import datetime, timezone
    day = lambda t: datetime.fromtimestamp(t / (1000 if t > 1e11 else 1), timezone.utc).date().isoformat()  # noqa: E731

    res = {
        "question": "How much has the deployed app been used by people outside the team?",
        "all_runs_in_index": len(meta),
        "runs_without_browser_id": sum(1 for v in meta.values() if not v.get("uid")),
        "team_browsers_identified": len(team),
        "upper_bound": group_stats(upper),
        "lower_bound": group_stats(lower),
        "lower_bound_rule": f"drop the team's {len(team)} identified browsers, every browser active on "
                            f"{' or '.join(LAUNCH_DAYS)}, and every browser with {HEAVY}+ runs",
        "telemetry_30d": {
            "window": [day(min(ats)), day(max(ats))] if ats else None,
            "note": "telemetry keeps 30 days and cannot separate team visits; treat as all visitors",
            "runs_created": len(created),
            "runs_with_edited_search_phrases": len(edited),
            "proposal_ratings": dict(collections.Counter(str(e.get("v")) for e in ratings)),
            "proposal_ratings_runs": len({e.get("run") for e in ratings}),
            "level_choices": dict(level),
            "app_loads": len(boots),
            "app_loads_returning_pct": round(100 * sum(1 for b in boots if b.get("returning")) / len(boots)) if boots else None,
            "app_loads_mobile_pct": round(100 * sum(1 for b in boots if b.get("mob")) / len(boots)) if boots else None,
            "app_loads_non_english_browser": sum(1 for b in boots if (b.get("lang") or "en")[:2] != "en"),
            "stage_wait_median_s": {k: round(st.median(v)) for k, v in waits.items() if len(v) >= 5},
            "reviews_pasted": len(E("review_ingested")),
        },
        "caveats": [
            "A browser is not a person; cookies can be cleared and people use several devices.",
            "The lower bound removes some real users on purpose; the upper bound may keep a few team browsers.",
            "Ratings are optional and rare; they are not a quality estimate.",
        ],
    }
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("upper_bound", "lower_bound")}, indent=1))


if __name__ == "__main__":
    main()
