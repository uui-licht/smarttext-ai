"""Layer 3 - Keyword & keyphrase extraction (YAKE and TF-IDF)."""
from __future__ import annotations

import re

import numpy as np


def _normalise(scores: list[float], higher_is_better: bool = True) -> list[float]:
    """Scale scores to 0..1 where 1 is the most relevant keyword."""
    if not scores:
        return []
    arr = np.asarray(scores, dtype=float)
    if not higher_is_better:
        arr = -arr
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return [1.0] * len(arr)
    return [round(float(x), 4) for x in (arr - lo) / (hi - lo)]


def yake_keywords(text: str, top_n: int = 10, max_ngram: int = 3,
                  lang: str = "en") -> list[dict]:
    """YAKE: unsupervised, lower raw score = more relevant."""
    import yake

    extractor = yake.KeywordExtractor(lan=lang, n=max_ngram, dedupLim=0.9,
                                      top=top_n, features=None)
    pairs = extractor.extract_keywords(text)
    pairs = sorted(pairs, key=lambda x: x[1])[:top_n]
    norm = _normalise([s for _, s in pairs], higher_is_better=False)
    return [{"keyword": k, "raw_score": round(float(s), 6), "relevance": n}
            for (k, s), n in zip(pairs, norm)]


def _split_chunks(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    return parts or [text]


def tfidf_keywords(text: str, top_n: int = 10, ngram_range=(1, 2)) -> list[dict]:
    """TF-IDF over the document's sentences; a term's score is its summed weight."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    chunks = _split_chunks(text)
    vec = TfidfVectorizer(stop_words="english", ngram_range=ngram_range,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b",
                          sublinear_tf=True)
    try:
        X = vec.fit_transform(chunks)
    except ValueError:  # only stop words / empty vocabulary
        return []
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = scores.argsort()[::-1][:top_n]
    raw = [float(scores[i]) for i in order]
    norm = _normalise(raw)
    return [{"keyword": terms[i], "raw_score": round(r, 6), "relevance": n}
            for i, r, n in zip(order, raw, norm)]


def extract_keywords(text: str, method: str = "yake", top_n: int = 10) -> list[dict]:
    method = method.lower()
    if method == "yake":
        return yake_keywords(text, top_n=top_n)
    if method in ("tfidf", "tf-idf"):
        return tfidf_keywords(text, top_n=top_n)
    raise ValueError(f"Unknown keyword method: {method}")
