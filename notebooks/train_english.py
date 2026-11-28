"""Train the English classical sentiment model: TF-IDF + Logistic Regression.

Data: IMDB (stanfordnlp/imdb on Hugging Face), 25,000 train / 25,000 test.
C is chosen on a 10% validation split of the training set, then the model
is refit on the full training set and scored once on the IMDB test split
and on the SST-2 validation split (cross-domain check).

Run:  python notebooks/train_english.py
"""
from __future__ import annotations

import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from _common import (MODELS_DIR, SEED, Timer, classification_report_dict,
                     latency_stats, save_results)
from src.sentiment import EN_MODEL_PATH, normalize_english

LABELS = ["Negative", "Positive"]


def make_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  max_features=200_000, sublinear_tf=True)),
        ("lr", LogisticRegression(C=C, max_iter=2000, solver="liblinear")),
    ])


def main():
    from datasets import load_dataset

    imdb = load_dataset("stanfordnlp/imdb")
    X_train = [normalize_english(t) for t in imdb["train"]["text"]]
    y_train = [LABELS[i] for i in imdb["train"]["label"]]
    X_test = [normalize_english(t) for t in imdb["test"]["text"]]
    y_test = [LABELS[i] for i in imdb["test"]["label"]]

    # --- choose C on a validation split of the training data
    Xtr, Xval, ytr, yval = train_test_split(X_train, y_train, test_size=0.1,
                                            random_state=SEED, stratify=y_train)
    search = {}
    for C in (0.5, 1.0, 2.0, 4.0, 8.0):
        p = make_pipeline(C).fit(Xtr, ytr)
        search[C] = round(f1_score(yval, p.predict(Xval), average="macro"), 4)
        print(f"C={C}: val macro-F1={search[C]}")
    best_C = max(search, key=search.get)

    # --- final fit on the full training set
    pipe = make_pipeline(best_C)
    with Timer() as t:
        pipe.fit(X_train, y_train)
    joblib.dump(pipe, EN_MODEL_PATH, compress=3)
    print(f"saved {EN_MODEL_PATH} (train {t.seconds:.1f}s)")

    with Timer() as tt:
        pred = pipe.predict(X_test)
    imdb_metrics = classification_report_dict(y_test, pred, LABELS)

    sst = load_dataset("stanfordnlp/sst2", split="validation")
    sst_X = [normalize_english(t) for t in sst["sentence"]]
    sst_y = [LABELS[i] for i in sst["label"]]
    sst_metrics = classification_report_dict(sst_y, pipe.predict(sst_X), LABELS)

    # single-document latency, as the app calls it
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_test), 500, replace=False)
    lat = []
    for i in idx:
        s = time.perf_counter()
        pipe.predict_proba([X_test[i]])
        lat.append((time.perf_counter() - s) * 1000)

    save_results("english_classical", {
        "model": "TF-IDF (1-2 grams, sublinear, max 200k features) + LogisticRegression",
        "train_data": "stanfordnlp/imdb train (25,000 reviews)",
        "validation_search_macro_f1": {str(k): v for k, v in search.items()},
        "best_C": best_C,
        "train_seconds": round(t.seconds, 2),
        "vocabulary_size": len(pipe.named_steps["tfidf"].vocabulary_),
        "imdb_test": {**imdb_metrics, "batch_predict_seconds": round(tt.seconds, 2)},
        "sst2_validation_cross_domain": sst_metrics,
        "single_document_latency_imdb_500": latency_stats(lat),
        "model_file": str(EN_MODEL_PATH.relative_to(MODELS_DIR.parent)),
    })
    print("IMDB test accuracy", imdb_metrics["accuracy"], "macro F1", imdb_metrics["f1_macro"])
    print("SST-2 val accuracy", sst_metrics["accuracy"])


if __name__ == "__main__":
    main()
