"""Train the Roman Urdu sentiment classifier (char n-gram TF-IDF + LR).

Data: "Roman Urdu Data Set" (Sharf & Rahman, UCI ML Repository #458),
https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set
~20k Roman Urdu sentences labelled Positive / Negative / Neutral. The
Kaggle copy named in the spec requires a login, so the public UCI source
is downloaded instead (the same corpus).

Cleaning (all counts are written to the results file):
* rows with an empty sentence are dropped
* the one misspelt label "Neative" is mapped to "Negative"
* exact duplicate sentences (after normalisation) are dropped, keeping the
  first, so the same sentence can't appear in both train and test

Split: stratified 80/20, seed 42. C is tuned with 5-fold CV on train only.
A word-level TF-IDF + LR baseline is trained on the same split for comparison.

Run:  python notebooks/train_roman_urdu.py
"""
from __future__ import annotations

import io
import time
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from _common import (DATA_DIR, MODELS_DIR, SEED, Timer, classification_report_dict,
                     latency_stats, save_results)
from src.sentiment import RU_MODEL_PATH, normalize_roman_urdu

URL = "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip"
RAW_DIR = DATA_DIR / "roman_urdu_raw"
CSV_NAME = "Roman Urdu DataSet.csv"
LABELS = ["Negative", "Neutral", "Positive"]


def load_raw() -> pd.DataFrame:
    path = RAW_DIR / CSV_NAME
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print("downloading", URL)
        data = urllib.request.urlopen(URL, timeout=600).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extract(CSV_NAME, RAW_DIR)
    # file has no header: sentence, label, (mostly empty) third column
    return pd.read_csv(path, header=None, names=["text", "label", "extra"],
                       encoding="utf-8", keep_default_na=False, dtype=str)


def char_pipeline(C=1.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                                  sublinear_tf=True, min_df=2)),
        ("lr", LogisticRegression(C=C, max_iter=3000)),
    ])


def word_pipeline(C=1.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                  sublinear_tf=True, min_df=1)),
        ("lr", LogisticRegression(C=C, max_iter=3000)),
    ])


def main():
    raw = load_raw()
    stats = {"raw_rows": int(len(raw)),
             "raw_label_counts": raw["label"].value_counts().to_dict()}
    df = raw.copy()
    df["label"] = df["label"].str.strip().replace({"Neative": "Negative"})
    df["norm"] = df["text"].map(normalize_roman_urdu)
    df = df[df["norm"].str.len() > 0]
    stats["after_dropping_empty"] = int(len(df))
    df = df[df["label"].isin(LABELS)]
    stats["after_dropping_unknown_labels"] = int(len(df))
    df = df.drop_duplicates(subset="norm", keep="first")
    stats["after_dropping_duplicates"] = int(len(df))
    stats["clean_label_counts"] = df["label"].value_counts().to_dict()
    print(stats)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["norm"].tolist(), df["label"].tolist(), test_size=0.2,
        random_state=SEED, stratify=df["label"])

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results = {}
    for name, factory in (("char_ngram_1_3", char_pipeline), ("word_ngram_1_2_baseline", word_pipeline)):
        gs = GridSearchCV(factory(), {"lr__C": [0.5, 1, 2, 4, 8]}, cv=cv,
                          scoring="f1_weighted", n_jobs=-1)
        with Timer() as t:
            gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        pred = best.predict(X_te)
        results[name] = {
            "best_C": gs.best_params_["lr__C"],
            "cv_weighted_f1_by_C": {str(c): round(s, 4) for c, s in
                                    zip(gs.cv_results_["param_lr__C"], gs.cv_results_["mean_test_score"])},
            "grid_search_seconds": round(t.seconds, 2),
            "test": classification_report_dict(y_te, pred, LABELS),
        }
        print(name, results[name]["test"]["accuracy"], results[name]["test"]["f1_weighted"])
        if name == "char_ngram_1_3":
            joblib.dump(best, RU_MODEL_PATH, compress=3)
            print("saved", RU_MODEL_PATH)
            lat = []
            for s in X_te[:500]:
                t0 = time.perf_counter()
                best.predict_proba([s])
                lat.append((time.perf_counter() - t0) * 1000)
            results[name]["single_sentence_latency_500"] = latency_stats(lat)
            results[name]["vocabulary_size"] = len(best.named_steps["tfidf"].vocabulary_)

    # spelling-variation check from the spec ('acha' / 'achha' / 'accha')
    model = joblib.load(RU_MODEL_PATH)
    variants = ["acha", "achha", "accha", "bohat acha", "boht acha", "bohot bura", "bura"]
    probs = model.predict_proba(variants)
    variant_preds = {v: {c: round(float(p), 4) for c, p in zip(model.classes_, pr)}
                     for v, pr in zip(variants, probs)}

    save_results("roman_urdu", {
        "dataset": "UCI Roman Urdu Data Set (id 458), " + URL,
        "cleaning": stats,
        "split": {"train": len(X_tr), "test": len(X_te), "stratified": True, "seed": SEED},
        "models": results,
        "spelling_variant_probabilities": variant_preds,
        "model_file": str(RU_MODEL_PATH.relative_to(MODELS_DIR.parent)),
    })


if __name__ == "__main__":
    main()
