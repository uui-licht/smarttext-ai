"""Evaluate language identification on SIB-200 (FLORES-200) test sentences.

* Every SIB-200 language that fastText lid.176 also covers is scored
  (languages lid.176 cannot output are listed as unsupported, not scored).
* Three systems: fastText alone; fastText + Roman Urdu layer; and the full
  detector (+ the Sindhi/Pashto letter rule), so each layer's effect on every
  other language is visible.
* Focus table for languages of Pakistan / the region, full sentences and the
  first 4 words only (short-text robustness).
* Roman Urdu: the held-out 20% UCI split (unseen by the Roman Urdu layer).

Run (after train_lang_id.py):  python notebooks/eval_lang_id.py
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from _common import SEED, latency_stats, save_results
from lang_id_data import (cnn_sentences, flores_to_fasttext, load_sib, roman_urdu_split, same_language,
                          sib_configs)
from src.language_id import ROMAN_URDU, UNDETERMINED, LanguageDetector, fasttext_topk, _prep

FOCUS = ["eng_Latn", "urd_Arab", "snd_Arab", "pnb_Arab", "pan_Guru", "pbt_Arab", "pes_Arab",
         "arb_Arab", "hin_Deva", "ben_Beng", "kas_Arab", "uig_Arab"]


def ft_top1(det, text: str) -> str:
    top = fasttext_topk(det.ft, _prep(text), 1)
    return top[0][0] if top else UNDETERMINED


def first_words(s: str, n: int = 4) -> str:
    return " ".join(s.split()[:n])


def main():
    det = LanguageDetector()
    det_nr = LanguageDetector(letter_rules=False)
    labels = {l.replace("__label__", "") for l in det.ft.get_labels()}
    configs = sib_configs()
    gold = {c: flores_to_fasttext(c, labels) for c in configs}
    supported = [c for c in configs if gold[c]]
    unsupported = [c for c in configs if not gold[c]]
    print(f"{len(supported)} SIB-200 configs scorable, {len(unsupported)} not covered by lid.176")

    df = load_sib("test", supported)
    ft_pred, nr_pred, full_pred, lat = [], [], [], []
    for text in df["text"]:
        ft_pred.append(ft_top1(det, text))
        nr_pred.append(det_nr.detect(text, k=1)["code"])
        t0 = time.perf_counter()
        full_pred.append(det.detect(text, k=1)["code"])
        lat.append((time.perf_counter() - t0) * 1000)
    df["gold"] = df["config"].map(gold)
    df["ft"] = ft_pred
    df["no_rule"] = nr_pred
    df["full"] = full_pred
    df["ok_no_rule"] = [same_language(p, g) for p, g in zip(df["no_rule"], df["gold"])]
    df["ok_ft"] = [same_language(p, g) for p, g in zip(df["ft"], df["gold"])]
    df["ok_full"] = [same_language(p, g) for p, g in zip(df["full"], df["gold"])]

    per_lang = df.groupby("config")[["ok_ft", "ok_no_rule", "ok_full"]].mean()

    def summary(col):
        return {"sentence_accuracy": round(float(df[col].mean()), 4),
                "macro_accuracy_over_languages": round(float(per_lang[col].mean()), 4),
                "languages_at_or_above_95pct": int((per_lang[col] >= 0.95).sum()),
                "languages_below_50pct": int((per_lang[col] < 0.5).sum())}

    focus = {}
    for cfg in [c for c in FOCUS if c in supported]:
        sub = df[df["config"] == cfg]
        short = [det.detect(first_words(t), k=1)["code"] for t in sub["text"]]
        short_nr = [det_nr.detect(first_words(t), k=1)["code"] for t in sub["text"]]
        wrong = Counter(p for p, ok in zip(sub["full"], sub["ok_full"]) if not ok)
        focus[cfg] = {"expected": gold[cfg], "n": int(len(sub)),
                      "accuracy_fasttext": round(float(sub["ok_ft"].mean()), 4),
                      "accuracy_no_letter_rule": round(float(sub["ok_no_rule"].mean()), 4),
                      "accuracy_full": round(float(sub["ok_full"].mean()), 4),
                      "accuracy_first_4_words_no_letter_rule": round(float(np.mean([same_language(p, gold[cfg]) for p in short_nr])), 4),
                      "accuracy_first_4_words_full": round(float(np.mean([same_language(p, gold[cfg]) for p in short])), 4),
                      "wrong_predictions": dict(wrong.most_common(5))}
        print(cfg, focus[cfg])

    # Roman Urdu held-out sentences
    _, ru_te, _ = roman_urdu_split()
    ru_full = [det.detect(s, k=1)["code"] for s in ru_te]
    ru_ft = Counter(ft_top1(det, s) for s in ru_te)
    roman = {"n": len(ru_te),
             "accuracy_full": round(float(np.mean([p == ROMAN_URDU for p in ru_full])), 4),
             "fasttext_alone_top_predictions": dict(ru_ft.most_common(8)),
             "full_wrong_predictions": dict(Counter(p for p in ru_full if p != ROMAN_URDU).most_common(5))}
    print("roman urdu", roman)

    # English news that names South Asian people/places (CNN/DM test; the
    # Roman Urdu layer's training used CNN/DM train only)
    import random
    cnn_all, cnn_sa = cnn_sentences("test", 4_000)
    news = {}
    for name, sents in (("cnn_test_random_2000", random.Random(SEED).sample(cnn_all, 2_000)),
                        ("cnn_test_south_asia", cnn_sa)):
        preds = [det.detect(x, k=1)["code"] for x in sents]
        news[name] = {"n": len(sents), "accuracy_english": round(float(np.mean([p == "en" for p in preds])), 4),
                      "called_roman_urdu": round(float(np.mean([p == ROMAN_URDU for p in preds])), 4),
                      "other_predictions": dict(Counter(p for p in preds if p not in ("en", ROMAN_URDU)).most_common(5))}
    print("english news", news)

    ru_fp = df[df["full"] == ROMAN_URDU]["config"].value_counts()
    worst = per_lang.sort_values("ok_full").head(15)
    # The letter rule was written after seeing Sindhi->Arabic and Pashto->Persian errors
    # on the test split, so it is re-checked on the (unused) SIB-200 train split.
    arabic = [c for c in supported if c.endswith("_Arab")]
    tr = load_sib("train", arabic)
    tr["gold"] = tr["config"].map(gold)
    rule_check = {}
    for cfg, sub in tr.groupby("config"):
        nr = [same_language(det_nr.detect(t, k=1)["code"], gold[cfg]) for t in sub["text"]]
        fu = [same_language(det.detect(t, k=1)["code"], gold[cfg]) for t in sub["text"]]
        rule_check[cfg] = {"n": int(len(sub)), "no_letter_rule": round(float(np.mean(nr)), 4),
                           "full": round(float(np.mean(fu)), 4)}
    print("letter rule on train split", rule_check)
    changed = per_lang[(per_lang["ok_full"] - per_lang["ok_no_rule"]).abs() > 1e-9]
    save_results("lang_id", {
        "dataset": "SIB-200 test split (Davlan/sib200, FLORES-200 sentences), 204 sentences per language",
        "systems": {"fasttext": "fastText lid.176.ftz alone",
                    "no_letter_rule": "fastText + Roman Urdu layer",
                    "full": "fastText + Roman Urdu layer + Sindhi/Pashto letter rule (src/language_id.py)"},
        "languages_scored": len(supported), "sentences_scored": int(len(df)),
        "unsupported_by_lid176": unsupported,
        "scoring_note": "Arabic varieties (ar/arz) and Serbo-Croatian standards (hr/bs/sr/sh) count as one answer each.",
        "overall": {"fasttext": summary("ok_ft"), "no_letter_rule": summary("ok_no_rule"),
                    "full": summary("ok_full")},
        "focus_languages": focus,
        "roman_urdu_heldout": roman,
        "english_news_cnn_dm_test": news,
        "sib_sentences_called_roman_urdu": {k: int(v) for k, v in ru_fp.items()},
        "worst_15_languages_full": {k: {"fasttext": round(float(r.ok_ft), 4), "no_letter_rule": round(float(r.ok_no_rule), 4),
                                         "full": round(float(r.ok_full), 4)}
                                    for k, r in worst.iterrows()},
        "languages_changed_by_letter_rule": {k: {"before": round(float(r.ok_no_rule), 4),
                                                  "after": round(float(r.ok_full), 4)}
                                              for k, r in changed.iterrows()},
        "letter_rule_check_sib200_train_arabic_script": rule_check,
        "latency_full_detector_per_sentence": latency_stats(lat),
    })


if __name__ == "__main__":
    main()
