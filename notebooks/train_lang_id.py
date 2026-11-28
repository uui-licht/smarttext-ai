"""Train the Roman Urdu layer of the language detector.

fastText lid.176 has no Roman Urdu class, so a binary char n-gram model
decides "Roman Urdu" vs "any other Latin-script text".

Positives: UCI Roman Urdu sentences (deduplicated, 80% train split).
Negatives: SIB-200 *train* split of every Latin-script language, 20,000
SST-2 train sentences (short informal English) and English news sentences
from CNN/DailyMail *train* (20,000 random + every sentence naming South Asian
people/places from 30,000 articles; v1 of this model, trained without them,
called "The weather in Karachi was very hot today." Roman Urdu).
Held-out test sets (never seen in training): the 20% Roman Urdu split,
SIB-200 *test* split of every Latin-script language, SST-2 validation, and
CNN/DailyMail *test* sentences (random, and the South Asia subset).

Features: capitalised words that do not start a sentence are dropped first
(src.language_id.mask_names), so names like Karachi or Imran Khan, which
both languages share, do not decide the answer.

Run:  python notebooks/train_lang_id.py
"""
from __future__ import annotations

import random

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from _common import SEED, Timer, classification_report_dict, save_results
from lang_id_data import cnn_sentences, load_sib, roman_urdu_split, sib_configs, sst2_sentences
from src.language_id import RU_LAYER_PATH, ru_features
from src.sentiment import normalize_roman_urdu


def pipeline(C=4.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True,
                                  min_df=3, max_features=300_000)),
        ("lr", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


def main():
    latin = [c for c in sib_configs() if c.endswith("_Latn")]
    ru_tr, ru_te, ru_stats = roman_urdu_split()
    sib_tr = load_sib("train", latin)
    sib_te = load_sib("test", latin)
    rnd = random.Random(SEED)
    sst_tr = rnd.sample(sst2_sentences("train"), 20_000)
    sst_te = sst2_sentences("validation")

    cnn_all, cnn_sa = cnn_sentences("train", 30_000)
    cnn_sa_set = set(cnn_sa)
    cnn_tr = rnd.sample([s for s in cnn_all if s not in cnn_sa_set], 20_000) + cnn_sa
    cnn_te_all, cnn_te_sa = cnn_sentences("test", 4_000)
    cnn_te_rand = rnd.sample(cnn_te_all, 5_000)
    hard = {"cnn_test_random_5000": cnn_te_rand, "cnn_test_south_asia": cnn_te_sa}
    previous = None
    if RU_LAYER_PATH.exists():  # false-positive rate of the model being replaced
        old = joblib.load(RU_LAYER_PATH)
        previous = {k: round(float(old.predict([normalize_roman_urdu(x) for x in v]).mean()), 4)
                    for k, v in hard.items()}
        print("previous model false-positive rates", previous)

    neg_tr = [ru_features(t) for t in list(sib_tr["text"]) + sst_tr + cnn_tr]
    ru_tr = [ru_features(t) for t in ru_tr]
    ru_te = [ru_features(t) for t in ru_te]
    X = ru_tr + neg_tr
    y = [1] * len(ru_tr) + [0] * len(neg_tr)
    print(f"train: {len(ru_tr)} Roman Urdu, {len(neg_tr)} other ({len(latin)} Latin-script SIB languages + SST-2 + CNN/DM)")

    gs = GridSearchCV(pipeline(), {"lr__C": [1, 4, 16]}, scoring="f1",
                      cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=3)
    with Timer() as t:
        gs.fit(X, y)
    model = gs.best_estimator_
    joblib.dump(model, RU_LAYER_PATH, compress=3)
    print("saved", RU_LAYER_PATH, "best C", gs.best_params_)

    sib_te_norm = [ru_features(s) for s in sib_te["text"]]
    sst_te_norm = [ru_features(s) for s in sst_te]
    X_te = ru_te + sib_te_norm + sst_te_norm
    y_te = [1] * len(ru_te) + [0] * (len(sib_te_norm) + len(sst_te_norm))
    pred = model.predict(X_te).tolist()
    report = classification_report_dict(["roman_urdu" if v else "other" for v in y_te],
                                        ["roman_urdu" if v else "other" for v in pred],
                                        ["roman_urdu", "other"])

    # false-positive rate per Latin-script language (how often it is called Roman Urdu)
    sib_pred = model.predict(sib_te_norm)
    fp = (sib_te.assign(fp=sib_pred).groupby("config")["fp"].mean().sort_values(ascending=False))
    sst_fp = float(model.predict(sst_te_norm).mean())

    save_results("lang_id_roman_urdu_layer", {
        "task": "Roman Urdu vs other Latin-script text (binary)",
        "data": {"roman_urdu": "UCI Roman Urdu Data Set (id 458), deduplicated", **ru_stats,
                 "negatives": f"SIB-200 Latin-script languages ({len(latin)}) + SST-2"},
        "train_sizes": {"roman_urdu": len(ru_tr), "sib200_train_latin": len(sib_tr), "sst2_train_sample": len(sst_tr),
                        "cnn_dm_train": len(cnn_tr), "cnn_dm_train_south_asia": len(cnn_sa)},
        "test_sizes": {"roman_urdu": len(ru_te), "sib200_test_latin": len(sib_te), "sst2_validation": len(sst_te),
                       **{k: len(v) for k, v in hard.items()}},
        "english_news_false_positive_rate": {k: round(float(model.predict([ru_features(x) for x in v]).mean()), 4)
                                             for k, v in hard.items()},
        "english_news_false_positive_rate_previous_model": previous,
        "best_C": gs.best_params_["lr__C"],
        "cv_f1_by_C": {str(c): round(s, 4) for c, s in
                       zip(gs.cv_results_["param_lr__C"], gs.cv_results_["mean_test_score"])},
        "grid_search_seconds": round(t.seconds, 1),
        "test": report,
        "english_sst2_false_positive_rate": round(sst_fp, 4),
        "sib200_false_positive_rate_by_language_top10": {k: round(float(v), 4) for k, v in fp.head(10).items()},
        "sib200_false_positive_rate_overall": round(float(sib_pred.mean()), 4),
        "model_file": "models/roman_urdu_lid.joblib",
    })
    print("test", report["accuracy"], report["per_class"])


if __name__ == "__main__":
    main()
