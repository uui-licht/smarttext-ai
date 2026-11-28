import json

import pytest

from src import exporter, keywords, summarizer, syntactic_ner
from src.telemetry import TelemetryLogger, timed


# ---------------------------------------------------------------- spaCy
def test_pos_and_ner(sample_text):
    out = syntactic_ner.analyze(sample_text)
    labels = {e["label"] for e in out["entities"]}
    assert {"PERSON", "GPE", "MONEY", "DATE"} <= labels
    persons = {e["text"] for e in out["entities"] if e["label"] == "PERSON"}
    assert "Ayesha Khan" in persons
    assert out["pos_counts"]["NOUN"] > 0 and out["pos_counts"]["VERB"] > 0


def test_entity_filter_and_html_escaping():
    text = "<script>x</script> Imran Khan visited Karachi."
    out = syntactic_ner.analyze(text)
    only_gpe = syntactic_ner.filter_entities(out["entities"], ["GPE"])
    assert all(e["label"] == "GPE" for e in only_gpe)
    html = syntactic_ner.render_entities_html(text, out["entities"])
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<mark" in html


# ---------------------------------------------------------------- keywords
@pytest.mark.parametrize("method", ["yake", "tfidf"])
def test_keywords(sample_text, method):
    kws = keywords.extract_keywords(sample_text, method=method, top_n=8)
    assert 0 < len(kws) <= 8
    rel = [k["relevance"] for k in kws]
    assert max(rel) == 1.0 and min(rel) >= 0.0
    assert rel == sorted(rel, reverse=True)


def test_keywords_stopword_only_text():
    assert keywords.tfidf_keywords("the and of the") == []


# ---------------------------------------------------------------- summarizer
def test_sentence_split_keeps_abbreviations():
    s = summarizer.split_sentences("Dr. Ali met Mr. Khan in the U.S. today. They talked. Fine!")
    assert s[0].startswith("Dr. Ali met Mr. Khan") and len(s) == 3


def test_textrank_ratio_and_order(sample_text):
    sents = summarizer.split_sentences(sample_text)
    out = summarizer.textrank_summary(sample_text, ratio=0.25)
    assert len(out["sentences"]) == round(len(sents) * 0.25)
    positions = [sents.index(s) for s in out["sentences"]]
    assert positions == sorted(positions)
    assert summarizer.compression_ratio(sample_text, out["summary"]) < 0.5


def test_textrank_single_sentence():
    assert summarizer.textrank_summary("Only one sentence here.")["summary"] == "Only one sentence here."


# ---------------------------------------------------------------- telemetry
def test_telemetry_logger():
    tel = TelemetryLogger()
    result, rec = tel.run("t", "m", lambda: {"confidence": 0.9})
    assert result["confidence"] == 0.9 and rec.latency_ms >= 0 and rec.confidence == 0.9
    _, ms = timed(sum, [1, 2, 3])
    assert ms >= 0
    assert tel.to_rows()[0]["model"] == "m"


# ---------------------------------------------------------------- exporter
def _report():
    return exporter.build_report(
        "Some “quoted” text — with unicode. اردو",
        entities=[{"text": "Lahore", "label": "GPE"}],
        sentiment={"classical": {"model": "LR", "label": "Positive", "confidence": 0.8, "latency_ms": 1.2}},
        keywords=[{"keyword": "lahore", "relevance": 1.0}],
        summary={"extractive": "A summary."},
        telemetry=[{"task": "x", "model": "y", "latency_ms": 2.0, "confidence": None}],
        roman_urdu=None)


def test_export_json_csv():
    rep = _report()
    assert "roman_urdu" not in rep
    data = json.loads(exporter.to_json(rep))
    assert data["metadata"]["words"] == 7
    csv_text = exporter.to_csv(rep)
    assert csv_text.startswith("section,field,value")
    assert "entities[0].label,GPE" in csv_text


def test_export_pdf():
    pdf = exporter.to_pdf(_report())
    assert pdf[:5] == b"%PDF-" and len(pdf) > 1000
