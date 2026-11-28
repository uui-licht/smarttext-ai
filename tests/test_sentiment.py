import pytest

from src import sentiment, summarizer

needs_en = pytest.mark.skipif(not sentiment.EN_MODEL_PATH.exists(),
                              reason="English model not trained yet")
needs_ru = pytest.mark.skipif(not sentiment.RU_MODEL_PATH.exists(),
                              reason="Roman Urdu model not trained yet")


def test_normalizers():
    assert sentiment.normalize_english("Great<br />MOVIE http://x.com") == "great movie"
    assert sentiment.normalize_roman_urdu("Bohtttt ACHAAA!!! 👍") == "bohtt achaa!!"


def test_neutral_threshold():
    assert sentiment._apply_neutral("Positive", 0.55, binary=True) == "Neutral"
    assert sentiment._apply_neutral("Positive", 0.95, binary=True) == "Positive"
    assert sentiment._apply_neutral("Positive", 0.40, binary=False) == "Positive"


def test_chunking():
    chunks = sentiment.chunk_words("w " * 650, size=300)
    assert [len(c.split()) for c in chunks] == [300, 300, 50]


@needs_en
def test_classical_english():
    m = sentiment.ClassicalEnglish()
    pos = m.predict("An absolutely wonderful, moving film with brilliant acting. I loved it.")
    neg = m.predict("Terrible, boring and a complete waste of time. The worst movie ever.")
    assert pos["raw_label"] == "Positive" and neg["raw_label"] == "Negative"
    assert abs(sum(pos["probabilities"].values()) - 1) < 1e-3


@needs_ru
def test_roman_urdu():
    m = sentiment.RomanUrduClassifier()
    r = m.predict("ye bohat acha hai, mujhe bohat pasand aya")
    assert set(r["probabilities"]) == {"Negative", "Neutral", "Positive"}
    assert r["label"] == "Positive"
    assert m.predict("bohat bekaar aur ghatiya cheez hai")["label"] == "Negative"


@needs_en
def test_compare_without_transformer():
    r = sentiment.compare_english("good", sentiment.ClassicalEnglish(), None)
    assert "transformer" not in r and r["classical"]["latency_ms"] >= 0


@pytest.mark.slow
@needs_en
def test_distilbert_compare():
    bert = sentiment.DistilBertEnglish()
    r = sentiment.compare_english("I really love this phone, it is fantastic.",
                                  sentiment.ClassicalEnglish(), bert)
    assert r["transformer"]["label"] == "Positive" and "agreement" in r
    long = bert.predict("This is great. " * 400)  # 1,200 words -> 4 chunks
    assert long["chunks"] == 4


@pytest.mark.slow
def test_distilbart(sample_text):
    bart = summarizer.DistilBartSummarizer()
    out = bart.summarize(sample_text, ratio=0.2)
    assert 10 < len(out["summary"].split()) < len(sample_text.split())
