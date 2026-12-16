"""One-time backfill: re-embed the local paper corpus with the Azure
embeddings deployment and push it to the shared Redis corpus.

Run AFTER deploying text-embedding-3-small on the Azure resource:

    LACUNA_STORAGE=redis LACUNA_EMBED_BACKEND=azure \
        .venv/bin/python scripts/backfill_corpus_azure.py

The Redis corpus is namespaced by embedding dimension, so this creates the
1536-dim corpus the deployed site searches, alongside (not replacing) the
local 384-dim files. Cost: ~2 cents of embeddings for ~1k papers. Idempotent —
already-indexed papers are skipped.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lacuna import corpus, storage  # noqa: E402
from lacuna.arxiv_client import Paper  # noqa: E402
from lacuna.config import BASE_DIR, EMBED_BACKEND  # noqa: E402

assert storage.REMOTE, "run with LACUNA_STORAGE=redis"
assert EMBED_BACKEND == "azure", "run with LACUNA_EMBED_BACKEND=azure"

meta_path = BASE_DIR / ".arxiv_cache" / "corpus" / "papers.jsonl"
papers = []
for line in meta_path.read_text().splitlines():
    if not line.strip():
        continue
    d = json.loads(line)
    papers.append(Paper(d["arxiv_id"], d["title"], d["abstract"], d.get("authors", []), d.get("url", "")))

print(f"{len(papers)} papers in the local corpus; embedding + pushing in batches...")
total = 0
for i in range(0, len(papers), 100):
    total += corpus.add(papers[i : i + 100])
    print(f"  {min(i + 100, len(papers))}/{len(papers)} processed ({total} new)")
print(f"done: {total} papers added to the shared corpus (size now {corpus.size()})")
