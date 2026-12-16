"""End-to-end live test: drives every pipeline stage through the running server.

Usage: .venv/bin/python tests/e2e_live.py [base_url] [idea]
"""

import json
import sys
import time

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
IDEA = sys.argv[2] if len(sys.argv) > 2 else (
    "AI for predicting battery degradation using physics-informed neural networks"
)


def step(name):
    print(f"\n=== {name} ===", flush=True)


def timed(label, fn):
    t0 = time.time()
    result = fn()
    print(f"  {label}: {time.time() - t0:.1f}s", flush=True)
    return result


def main():
    step("create run")
    r = requests.post(
        f"{BASE}/api/runs",
        json={"idea": IDEA, "goal": "most novel", "level": "undergraduate"},
        timeout=30,
    )
    r.raise_for_status()
    run_id = r.json()["run_id"]
    print("  run_id:", run_id)

    def post(path, body=None):
        resp = requests.post(f"{BASE}/api/runs/{run_id}{path}", json=body, timeout=600)
        if resp.status_code != 200:
            raise RuntimeError(f"{path} -> {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    step("stage 1: subtopics")
    subs = timed("subtopics", lambda: post("/subtopics")["subtopics"])
    print(" ", subs)

    step("stage 1: papers")
    papers = timed("diverse papers", lambda: post("/papers")["papers"])
    for p in papers:
        print(f"  - {p['arxiv_id']:16s} {p['title'][:64]}")

    step("stage 2: cards")
    cards = timed("cards", lambda: post("/cards")["cards"])
    ok_cards = [c for c in cards if c.get("what_they_built")]
    print(f"  {len(ok_cards)}/{len(cards)} cards complete")
    print("  sample:", json.dumps(ok_cards[0], indent=2)[:500] if ok_cards else "none")

    step("steering (queued mid-run)")
    resp = post("/steer", {"message": "prefer ideas that reuse public datasets"})
    print(" ", resp["note"])

    step("stage 3: ideas (10 lenses x papers)")
    data = timed("ideas", lambda: post("/ideas"))
    ideas = data["ideas"]
    lenses_seen = sorted({i["lens"] for i in ideas})
    per_paper = {}
    for i in ideas:
        per_paper[i["source_paper_id"]] = per_paper.get(i["source_paper_id"], 0) + 1
    print(f"  {len(ideas)} ideas | lenses covered: {len(lenses_seen)}/10")
    print("  per-paper counts:", per_paper)

    step("stage 4: clusters")
    cl = timed("cluster+rank", lambda: post("/clusters"))
    print(f"  {cl['n_clusters']} clusters, {cl['noise_count']} noise ideas")
    top = cl["clusters"][0]
    print(f"  top cluster #{top['rank']}: score {top['opportunity_score']} ({top['size']} ideas)")
    print("   sources:", [s[:44] for s in top["source_titles"][:4]])

    graph = requests.get(f"{BASE}/api/runs/{run_id}/graph", timeout=60).json()
    print(f"  graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")

    conv = requests.get(f"{BASE}/api/runs/{run_id}/convergence/{top['label']}", timeout=300).json()
    print("  convergence:", conv["explanation"][:220], "...")

    step("idea correction")
    target = ideas[0]
    patched = requests.patch(
        f"{BASE}/api/runs/{run_id}/ideas/{target['global_id']}",
        json={"summary": "[corrected] " + target["summary"][:180]},
        timeout=30,
    ).json()
    print(" ", patched["note"])

    step("stage 7: deep dive (2 picks, concurrent)")
    from concurrent.futures import ThreadPoolExecutor

    picks = [c["members"][0]["summary"] for c in cl["clusters"][:2]] or [top["members"][0]["summary"]]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(picks)) as pool:
        dives = list(pool.map(lambda i: post("/deep_dive", {"idea_text": i}), picks))
    print(f"  {len(dives)} dives in {time.time() - t0:.1f}s")
    for dd in dives:
        print(f"  - scanned {dd['retrieved_count']}, confidence {dd['confidence']}: {dd['idea_text'][:64]}")

    step("stage 8: proposals (concurrent)")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(picks)) as pool:
        props = list(pool.map(lambda i: post("/proposal", {"idea_text": i}), picks))
    print(f"  {len(props)} proposals in {time.time() - t0:.1f}s")
    for prop in props:
        empty = [k for k, v in prop["sections"].items() if not str(v).strip()]
        assert not empty, f"proposal has empty sections: {empty}"
        print("  saved to:", prop["path"])

    step("review loop")
    gr = requests.get(f"{BASE}/api/guardrails", timeout=30).json()["guardrails"]
    print(f"  guardrail store: {len(gr)} learned rules")
    bad = requests.post(
        f"{BASE}/api/runs/{run_id}/proposal/review",
        json={"idea_text": "no such idea", "review": "x" * 40},
        timeout=60,
    )
    assert bad.status_code == 400, f"expected 400 for unknown idea, got {bad.status_code}"
    print("  review endpoint rejects unknown ideas: ok")

    step("done")
    print(f"Run {run_id} completed all stages.")


if __name__ == "__main__":
    main()
