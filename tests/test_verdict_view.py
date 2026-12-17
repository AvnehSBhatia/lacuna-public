"""The novelty verdict card's view model (lacuna/static/index.html, verdictModel).

Runs the pure function under node: the label wording, the novelty clamp that
mirrors stages.deep_dive, the count line, and that the card names one closest
work which the judged list marks. Skipped when node is not installed.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = Path(__file__).resolve().parent.parent / "lacuna" / "static" / "index.html"
NODE = shutil.which("node")


def _model(dive: dict) -> dict:
    src = HTML.read_text()
    block = re.search(r"/\* verdict-model:start \*/(.*?)/\* verdict-model:end \*/", src, re.S).group(1)
    script = block + "\nprocess.stdout.write(JSON.stringify(verdictModel(" + json.dumps(dive) + ")));"
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout)


def _dive(**kw) -> dict:
    base = {
        "retrieved_count": 67,
        "confidence": "High",
        "overlap": "partial",
        "sources_searched": ["arxiv", "openalex"],
        "sources": [
            {"title": "Source paper", "url": "http://arxiv.org/abs/2411.16260v3", "arxiv_id": "2411.16260v3"},
            {"title": "TinyGSM", "url": "http://arxiv.org/abs/2312.09241v1", "arxiv_id": "2312.09241v1"},
            {"title": "Verifiers", "url": "https://doi.org/x", "arxiv_id": "openalex:W1"},
        ] + [{"title": f"W{i}", "url": "", "arxiv_id": f"2401.0000{i}"} for i in range(5)],
        "closest_works": [
            {"title": "Verifiers", "url": "https://doi.org/x", "arxiv_id": "openalex:W1",
             "similar_because": "same task", "different_because": "no algebra"},
            {"title": "TinyGSM", "url": "http://arxiv.org/abs/2312.09241v1", "arxiv_id": "2312.09241v1",
             "similar_because": "small models", "different_because": "synthetic data"},
        ],
        "overlap_match": {"title": "TinyGSM", "url": "http://arxiv.org/abs/2312.09241v1",
                          "arxiv_id": "2312.09241v1", "venue": "arXiv", "is_source_paper": False},
    }
    base.update(kw)
    return base


pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def test_already_published_forces_low_novelty():
    m = _model(_dive(overlap="already_published", confidence="High"))
    assert m["name"] == "Already published"
    assert m["novelty"]["level"] == "low" and m["novelty"]["cls"] == "lo" and m["novelty"]["forced"]
    assert m["novelty"]["text"] == "Novelty: low"


def test_thin_search_forces_low_and_says_so():
    m = _model(_dive(retrieved_count=3, overlap="none_found", confidence="High"))
    assert m["novelty"]["level"] == "low" and m["thin"]
    assert "failed search" in m["why"]


def test_partial_keeps_model_confidence():
    m = _model(_dive(confidence="Medium-High"))
    assert m["name"] == "Partly done before"
    assert m["novelty"]["text"] == "Novelty: medium-high" and not m["novelty"]["forced"]


def test_labels_are_plain():
    assert _model(_dive(overlap="none_found", overlap_match=None))["name"] == "Nothing close found"


def test_closest_is_the_labeled_match_and_marked_once():
    # closest_works[0] is a different paper; the card must name overlap_match.
    m = _model(_dive())
    assert m["closest"]["title"] == "TinyGSM"
    marked = [w["title"] for w in m["judged"] if w["isClosest"]]
    assert marked == ["TinyGSM"]


def test_closest_falls_back_to_first_closest_work():
    m = _model(_dive(overlap="none_found", overlap_match=None))
    assert m["closest"]["title"] == "Verifiers"
    assert [w["title"] for w in m["judged"] if w["isClosest"]] == ["Verifiers"]


def test_count_line_uses_real_counts():
    assert _model(_dive())["countLine"] == "67 works found · 8 judged · arXiv + OpenAlex"


def test_judged_list_carries_year_venue_and_comparison():
    j = {w["title"]: w for w in _model(_dive())["judged"]}
    assert j["TinyGSM"]["year"] == "2023" and j["TinyGSM"]["venue"] == "arXiv"
    assert j["TinyGSM"]["shares"] == "small models" and j["TinyGSM"]["differs"] == "synthetic data"
    assert j["Verifiers"]["source"] == "OpenAlex" and j["Verifiers"]["venue"] == ""
    assert j["W0"]["shares"] == ""


def test_novelty_hidden_for_partial_and_none_found():
    # A confidence level beside these labels reads as reassurance the search cannot give.
    assert _model(_dive(confidence="High"))["novelty"]["show"] is False
    assert _model(_dive(overlap="none_found", overlap_match=None, confidence="High"))["novelty"]["show"] is False


def test_novelty_shown_when_forced_low():
    assert _model(_dive(overlap="already_published"))["novelty"]["show"] is True
    assert _model(_dive(retrieved_count=3, overlap="none_found"))["novelty"]["show"] is True


def test_sample_note_is_plain():
    assert _model(_dive())["sampleNote"] == "A search covers a sample of the literature, not all of it."


def test_verdict_card_never_prints_novelty_when_hidden():
    src = HTML.read_text()
    card = re.search(r"function verdictCard\(p, v\) \{(.*?)\n\}\n", src, re.S).group(1)
    assert "vm.novelty.show ?" in card and "vm.sampleNote" in card
