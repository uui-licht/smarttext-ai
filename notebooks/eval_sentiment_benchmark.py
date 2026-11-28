"""Benchmark English sentiment: classical TF-IDF+LR vs DistilBERT on CPU.

Test sets (both models scored on the same examples):
* SST-2 validation, all 872 sentences. Note: the DistilBERT checkpoint was
  fine-tuned on SST-2 train and this split is its published dev set, so it
  is in-domain for DistilBERT and cross-domain for the IMDB-trained baseline.
* IMDB test, random 1,000 reviews (seed 42). In-domain for the baseline,
  cross-domain for DistilBERT. Reviews longer than 300 words are chunked and
  averaged exactly as in the app.

Latency is measured per document (batch size 1, as in the app), after one
warm-up call, with time.perf_counter(). Model load time is recorded separately.
Accuracy here is binary (no Neutral threshold), because the gold labels are binary.

Run:  python notebooks/eval_sentiment_benchmark.py [--imdb-n 1000]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from _common import SEED, Timer, classification_report_dict, latency_stats, save_results
from src.sentiment import ClassicalEnglish, DistilBertEnglish

LABELS = ["Negative", "Positive"]


def run(model, texts):
    preds, lat = [], []
    model.predict(texts[0])  # warm-up
    for t in texts:
        s = time.perf_counter()
        r = model.predict(t)
        lat.append((time.perf_counter() - s) * 1000)
        preds.append(r["raw_label"])
    return preds, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imdb-n", type=int, default=1000)
    args = ap.parse_args()
    from datasets import load_dataset

    torch.manual_seed(SEED)
    sets = {}
    sst = load_dataset("stanfordnlp/sst2", split="validation")
    sets["sst2_validation"] = (list(sst["sentence"]), [LABELS[i] for i in sst["label"]])
    imdb = load_dataset("stanfordnlp/imdb", split="test")
    idx = np.random.default_rng(SEED).choice(len(imdb), args.imdb_n, replace=False)
    sub = imdb.select(sorted(int(i) for i in idx))
    sets[f"imdb_test_random_{args.imdb_n}"] = (list(sub["text"]), [LABELS[i] for i in sub["label"]])

    with Timer() as t1:
        classical = ClassicalEnglish()
    with Timer() as t2:
        bert = DistilBertEnglish()
    out = {"model_load_seconds": {"classical": round(t1.seconds, 3), "distilbert": round(t2.seconds, 3)},
           "torch_threads": torch.get_num_threads(), "results": {}}

    for name, (X, y) in sets.items():
        res = {"avg_words": round(float(np.mean([len(x.split()) for x in X])), 1)}
        preds = {}
        for key, model in (("classical", classical), ("distilbert", bert)):
            p, lat = run(model, X)
            preds[key] = p
            res[key] = {**classification_report_dict(y, p, LABELS), "latency": latency_stats(lat)}
            print(name, key, res[key]["accuracy"], res[key]["latency"]["mean_ms"], "ms")
        res["agreement_rate"] = round(float(np.mean([a == b for a, b in zip(preds["classical"], preds["distilbert"])])), 4)
        out["results"][name] = res

    # NFR-01 check: a ~500-word document
    long_doc = " ".join(sets[f"imdb_test_random_{args.imdb_n}"][0])
    doc500 = " ".join(long_doc.split()[:500])
    nfr = {}
    for key, model in (("classical", classical), ("distilbert", bert)):
        model.predict(doc500)
        lat = []
        for _ in range(10):
            s = time.perf_counter(); model.predict(doc500); lat.append((time.perf_counter() - s) * 1000)
        nfr[key] = latency_stats(lat)
    out["nfr01_500_word_document_10_runs"] = nfr
    save_results("sentiment_benchmark", out)


if __name__ == "__main__":
    main()
