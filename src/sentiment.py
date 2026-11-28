"""Layer 3 - Comparative sentiment analysis.

* English classical baseline: TF-IDF + Logistic Regression (.joblib)
* English transformer: distilbert-base-uncased-finetuned-sst-2-english
* Roman Urdu: character n-gram (1,3) TF-IDF + Logistic Regression (.joblib)

Both English models are binary (trained on IMDB / SST-2). A prediction whose
top-class probability is below NEUTRAL_THRESHOLD is reported as "Neutral",
so the UI can show Positive / Negative / Neutral as the spec asks. The Roman
Urdu dataset has a real Neutral class.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .telemetry import timed

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
EN_MODEL_PATH = MODELS_DIR / "english_tfidf_lr.joblib"
RU_MODEL_PATH = MODELS_DIR / "roman_urdu_char_tfidf_lr.joblib"
DISTILBERT_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
NEUTRAL_THRESHOLD = 0.60
CHUNK_WORDS = 300  # ~400 word-pieces, under DistilBERT's 512 limit

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9!?' ]+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")


def normalize_english(text: str) -> str:
    """Normalisation used both when training and predicting (classical model)."""
    text = _TAG_RE.sub(" ", text.lower())
    text = _URL_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_roman_urdu(text: str) -> str:
    """Lower-case, drop URLs/symbols, squeeze 'bohtttt' -> 'bohtt'."""
    text = _URL_RE.sub(" ", str(text).lower())
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _REPEAT_RE.sub(r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _apply_neutral(label: str, confidence: float, binary: bool,
                   threshold: float = NEUTRAL_THRESHOLD) -> str:
    if binary and confidence < threshold:
        return "Neutral"
    return label


class ModelNotTrainedError(FileNotFoundError):
    pass


@lru_cache(maxsize=4)
def load_joblib(path: str):
    import joblib

    p = Path(path)
    if not p.exists():
        raise ModelNotTrainedError(
            f"{p.name} not found. Train it first: see README (notebooks/).")
    return joblib.load(p)


def _predict_pipeline(pipe, text: str, binary: bool) -> dict:
    proba = pipe.predict_proba([text])[0]
    classes = [str(c) for c in pipe.classes_]
    best = int(proba.argmax())
    conf = float(proba[best])
    return {"label": _apply_neutral(classes[best], conf, binary),
            "raw_label": classes[best], "confidence": conf,
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)}}


class ClassicalEnglish:
    name = "TF-IDF + Logistic Regression"

    def __init__(self, path: Path = EN_MODEL_PATH):
        self.pipe = load_joblib(str(path))

    def predict(self, text: str) -> dict:
        return _predict_pipeline(self.pipe, normalize_english(text), binary=True)


class RomanUrduClassifier:
    name = "Char n-gram (1,3) TF-IDF + Logistic Regression"

    def __init__(self, path: Path = RU_MODEL_PATH):
        self.pipe = load_joblib(str(path))

    def predict(self, text: str) -> dict:
        return _predict_pipeline(self.pipe, normalize_roman_urdu(text), binary=False)


def chunk_words(text: str, size: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [text]


class DistilBertEnglish:
    """Lazy-loaded Hugging Face pipeline; long text is chunked and averaged."""
    name = "DistilBERT (SST-2)"

    def __init__(self, model_name: str = DISTILBERT_NAME):
        from transformers import pipeline

        self.clf = pipeline("sentiment-analysis", model=model_name,
                            tokenizer=model_name, device=-1, top_k=None)

    def predict(self, text: str) -> dict:
        chunks = chunk_words(text)
        outputs = self.clf(chunks, truncation=True, max_length=512, batch_size=8)
        weights = [len(c.split()) for c in chunks]
        total = float(sum(weights))
        agg: dict[str, float] = {}
        for out, w in zip(outputs, weights):
            for item in out:
                lab = item["label"].capitalize()  # POSITIVE -> Positive
                agg[lab] = agg.get(lab, 0.0) + item["score"] * w / total
        best = max(agg, key=agg.get)
        conf = agg[best]
        return {"label": _apply_neutral(best, conf, binary=True), "raw_label": best,
                "confidence": float(conf), "chunks": len(chunks),
                "probabilities": {k: round(v, 4) for k, v in agg.items()}}


def compare_english(text: str, classical: ClassicalEnglish,
                    transformer: DistilBertEnglish | None) -> dict:
    """Run both English models and report agreement and latency (ms)."""
    c_res, c_ms = timed(classical.predict, text)
    result = {"classical": {**c_res, "model": classical.name, "latency_ms": round(c_ms, 2)}}
    if transformer is not None:
        t_res, t_ms = timed(transformer.predict, text)
        result["transformer"] = {**t_res, "model": transformer.name,
                                 "latency_ms": round(t_ms, 2)}
        result["agreement"] = c_res["label"] == t_res["label"]
    return result
