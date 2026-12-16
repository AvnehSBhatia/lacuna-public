"""Proposal sections and gate results must render as text, whatever shape the model returns."""
from lacuna.stages import _looks_english, _section_text


def test_risk_objects_render_as_text():
    out = _section_text([{"name": "timeline_honesty", "trigger": "week 2 slips", "fallback": "drop the ablation"},
                         {"name": "data_quality", "trigger": "missing cycles", "fallback": "use B0005"}])
    assert "{" not in out and "'" not in out
    assert out.startswith("1) Timeline honesty: trigger week 2 slips")
    assert "2) Data quality" in out


def test_plain_and_empty_sections():
    assert _section_text("plain text") == "plain text"
    assert _section_text(None) == ""
    assert _section_text(["only one"]) == "only one"


def test_ascii_non_english_questions_get_detected():
    assert _looks_english("How can machine learning predict wildfire spread from satellite images?")
    assert _looks_english("diffusion for airfoil generation")
    assert not _looks_english("aprendizaje automatico para detectar enfermedades en cultivos con fotos del celular")
    assert not _looks_english("pembelajaran mesin untuk mendeteksi penyakit tanaman dari foto")
    assert not _looks_english("machine learning se fasal ki bimari kaise pehchane")
