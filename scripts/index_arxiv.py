"""Continuous arXiv indexer: keep expanding the shared paper corpus.

Runs on a trusted machine (your laptop — arXiv serves residential IPs
reliably where it blocks cloud egress) and grows the retrieval substrate the
deployed beta depends on:

  - every search result is embedded (Azure, 1536-dim) and upserted into the
    shared Redis corpus that production searches semantically
  - every query result also lands in the shared arXiv query cache, so those
    topics work on production even while arXiv refuses its IPs

The frontier is self-expanding: it starts from ~70 broad seed topics across
arXiv's fields, then mines retrieved titles for frequent bigrams/trigrams it
hasn't queried yet, so coverage drifts organically into subfields. State
checkpoints to .arxiv_cache/indexer_state.json; safe to stop and restart.

Pacing respects arXiv's 3s rule (the fetcher's global pace lock). Redis
command use is modest: ~6-10 commands per live query, and cache hits cost 1.

Run:
    LACUNA_STORAGE=redis LACUNA_EMBED_BACKEND=azure \
        .venv/bin/python scripts/index_arxiv.py            # until --cap
    ... index_arxiv.py --queries 50                        # bounded batch
    ... index_arxiv.py --cap 6000                          # raise corpus cap

The cap exists because production cold-starts load the whole corpus from
Upstash; ~4k papers ≈ 25MB per cold start is a sane free-tier ceiling.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lacuna import arxiv_client, corpus, storage  # noqa: E402
from lacuna.arxiv_client import ArxivFetcher  # noqa: E402
from lacuna.config import ARXIV_CACHE_DIR, EMBED_BACKEND  # noqa: E402

# Frontier terms are synthetic — nobody re-searches them, so keep them out of
# the shared (paid) Redis query cache. They still feed the corpus and disk cache.
arxiv_client.skip_remote_cache = True

SEEDS = [
    # ML / AI
    "diffusion models", "reinforcement learning from human feedback", "graph neural networks",
    "transformer architecture efficiency", "neural implicit representations", "contrastive learning",
    "federated learning", "neural architecture search", "uncertainty quantification deep learning",
    "physics-informed neural networks", "large language model evaluation", "retrieval augmented generation",
    "model compression quantization", "continual learning catastrophic forgetting", "multimodal learning",
    # physics / engineering
    "computational fluid dynamics turbulence", "topology optimization", "aerodynamic shape optimization",
    "quantum error correction", "photonic computing", "battery electrode materials",
    "superconducting qubits", "plasma confinement", "metamaterials design", "soft robotics actuation",
    "orbital mechanics trajectory optimization", "acoustic levitation",
    # bio / med adjacent (arXiv q-bio)
    "protein structure prediction", "single cell RNA sequencing analysis", "cardiac electrophysiology modeling",
    "medical image segmentation", "hemodynamics simulation", "biomechanics gait analysis",
    "epidemic modeling networks", "neural decoding brain computer interface",
    # math / stats / theory
    "optimal transport", "stochastic differential equations machine learning", "causal inference observational",
    "high dimensional statistics", "random matrix theory", "compressed sensing", "bayesian optimization",
    "spectral graph theory", "mean field games",
    # earth / astro / misc
    "climate model downscaling", "exoplanet atmosphere characterization", "gravitational wave detection",
    "remote sensing land cover", "seismic inversion deep learning", "radio interferometry imaging",
    # systems / security / HCI
    "differential privacy", "program synthesis", "distributed consensus protocols",
    "side channel attacks", "human robot interaction", "recommender systems fairness",
    "speech synthesis prosody", "time series forecasting", "anomaly detection streaming",
    "knowledge graph embedding", "combinatorial optimization learning", "swarm robotics coordination",
    "wireless channel estimation", "quantum machine learning", "materials property prediction",
    "inverse problems regularization", "point cloud registration", "event camera vision",
    "legged locomotion control", "molecular dynamics coarse graining", "traffic flow prediction",
]

STATE_PATH = ARXIV_CACHE_DIR / "indexer_state.json"
STOP_WORDS = set("a an the of for with via and or in on to from using towards toward under over "
                 "between through by is are based deep neural learning model models method methods "
                 "approach approaches analysis study survey review new novel".split())


def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {"done": [], "frontier": [], "stats": {"queries": 0, "indexed": 0}}


def save_state(st: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(STATE_PATH)


def mine_queries(titles: list[str], done: set[str]) -> list[str]:
    """Frequent 2-3 word technical phrases from result titles = the frontier."""
    grams: Counter = Counter()
    for title in titles:
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z-]{2,}", title.lower())
                 if w not in STOP_WORDS]
        for n in (2, 3):
            for i in range(len(words) - n + 1):
                grams[" ".join(words[i : i + n])] += 1
    return [g for g, c in grams.most_common(40) if c >= 2 and g not in done][:8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=0, help="stop after N queries (0 = run to cap)")
    ap.add_argument("--cap", type=int, default=4000, help="stop once the corpus holds this many papers")
    args = ap.parse_args()

    assert storage.REMOTE, "run with LACUNA_STORAGE=redis (the point is the shared corpus)"
    assert EMBED_BACKEND == "azure", "run with LACUNA_EMBED_BACKEND=azure (prod vector space)"

    st = load_state()
    done = set(st["done"])
    frontier: list[str] = [q for q in st["frontier"] if q not in done]
    frontier += [s for s in SEEDS if s not in done and s not in frontier]

    fetcher = ArxivFetcher()
    ran = 0
    print(f"corpus size {corpus.size()}, cap {args.cap}; {len(frontier)} queries queued")
    while frontier:
        size = corpus.size()
        if size >= args.cap:
            print(f"cap reached: {size} papers indexed — raise --cap to keep going")
            break
        if args.queries and ran >= args.queries:
            print(f"query budget spent ({ran})")
            break
        q = frontier.pop(0)
        done.add(q)
        try:
            papers = fetcher.search(q, max_results=40)
        except Exception as exc:
            print(f"  ✗ {q}: {str(exc)[:90]}")
            time.sleep(10)
            continue
        corpus.add(papers)  # the fetcher hook may already have most; dedupe handles it
        ran += 1
        new_size = corpus.size()
        st["stats"]["queries"] += 1
        st["stats"]["indexed"] += max(0, new_size - size)
        frontier.extend(mine_queries([p.title for p in papers], done | set(frontier)))
        print(f"  [{new_size:>5}] +{max(0, new_size - size):<3} {q}   (frontier {len(frontier)})", flush=True)
        st["done"], st["frontier"] = sorted(done), frontier[:600]
        save_state(st)
    chunks = corpus.consolidate()  # defragment: fewer chunks = cheaper cold starts
    print(f"done: {ran} queries this session, corpus at {corpus.size()} papers, {chunks} chunks")


if __name__ == "__main__":
    main()
