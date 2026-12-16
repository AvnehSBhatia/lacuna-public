#!/usr/bin/env python3
"""Offline regression smoke test for venue enrichment/persistence.

Run: .venv/bin/python scripts/offline_research_smoke.py
No key, model download, or network request is required.
"""
from lacuna.arxiv_client import Paper
from lacuna.venue_client import _decode

record = {"arxiv_id": "openalex:https://openalex.org/W1", "title": "Robust tiny models", "abstract": "A public benchmark.", "authors": ["Ada"], "url": "https://doi.org/x", "source": "openalex", "venue": "NeurIPS", "year": 2024, "citations": 12}
paper = _decode([record])[0]
assert paper.source == "openalex" and paper.venue == "NeurIPS"
assert paper.to_dict()["citations"] == 12
# Legacy arXiv records remain valid with sensible defaults.
legacy = Paper("2401.00001", "Old record", "abstract", [], "")
assert legacy.to_dict()["source"] == "arxiv"
print("offline research smoke: OK")
