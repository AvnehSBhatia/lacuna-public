"""Offline contract tests for :mod:`lacuna.venue_client`.

Run with: python -m unittest tests/test_venue_client_offline.py
"""
import unittest
from unittest.mock import Mock, patch

import requests

from lacuna import venue_client
from lacuna.arxiv_client import Paper


class VenueClientOfflineTests(unittest.TestCase):
    def test_openreview_parses_v1_and_v2_notes_without_http(self):
        payload = {
            "notes": [
                {
                    "id": "v1-note",
                    "content": {
                        "title": "Robust Learning",
                        "abstract": "Learning safely with signals.",
                        "authors": ["Ada", "Bob"],
                        "venue": "ICLR 2025",
                        "doi": "10.1000/robust",
                    },
                },
                {
                    "id": {"value": "v2-note"},
                    "content": {
                        "title": {"value": "Signal Models"},
                        "abstract": {"value": "Models for signal processing."},
                        "authors": {"value": [{"value": "Cy"}, "Dee"]},
                        "venueid": {"value": "NeurIPS.cc/2024/Conference"},
                    },
                },
                {"id": "broken", "content": {"abstract": "No title"}},
            ]
        }
        response = Mock()
        response.json.return_value = payload
        response.raise_for_status.return_value = None

        with patch.object(venue_client.requests, "get", return_value=response) as get:
            papers = venue_client._openreview_invitation(
                "ICLR", 2024, "ICLR.cc/2024/Conference/-/Submission", "robust signal", 12
            )

        self.assertEqual(get.call_count, 1)
        self.assertEqual([p.arxiv_id for p in papers], ["openreview:v1-note", "openreview:v2-note"])
        self.assertEqual(papers[0].authors, ["Ada", "Bob"])
        self.assertEqual(papers[0].venue, "ICLR 2025")
        self.assertEqual(papers[0].year, 2025)
        self.assertEqual(papers[0].doi, "10.1000/robust")
        self.assertEqual(papers[1].authors, ["Cy", "Dee"])
        self.assertEqual(papers[1].year, 2024)
        self.assertEqual(papers[1].url, "https://openreview.net/forum?id=v2-note")
        self.assertEqual(papers[0]._query_score, 2)

    def test_deduplicate_uses_provider_id_doi_and_normalized_title(self):
        first = Paper("openalex:1", "A Study: Signals!", "", [], "https://doi.org/10.1/example")
        same_id = Paper("openalex:1", "Different title", "", [], "")
        same_doi = Paper("openreview:2", "Other title", "", [], "")
        same_doi.doi = "doi.org/10.1/example."
        same_title = Paper("openreview:3", "a study signals", "", [], "")
        distinct = Paper("openreview:4", "Distinct result", "", [], "")

        unique = venue_client._deduplicate([first, same_id, same_doi, same_title, distinct])

        self.assertEqual(unique, [first, distinct])

    def test_search_returns_stale_cache_when_all_providers_fail(self):
        stale = Paper("openreview:cached", "Cached result", "", [], "https://openreview.net/forum?id=cached")
        stale.source, stale.venue, stale.year, stale.citations, stale.doi = "openreview", "ICLR 2024", 2024, 0, ""
        failure = requests.RequestException("offline")

        with patch.object(venue_client, "VENUE_RETRIEVAL", True), \
             patch.object(venue_client, "_cache", return_value=([stale], False)), \
             patch.object(venue_client, "_openalex", side_effect=failure), \
             patch.object(venue_client, "_openreview", side_effect=failure), \
             patch.object(venue_client, "_save") as save:
            result = venue_client.search("offline query", max_results=3)

        self.assertEqual(result, [stale])
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
