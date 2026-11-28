"""Evaluate summarization on a CNN/DailyMail validation subset.

Data: abisee/cnn_dailymail 3.0.0, validation split, N random articles (seed 42).
Systems:
* Lead-3 baseline (first 3 sentences) - reference point only
* TextRank (extractive), 3 sentences, same length budget as Lead-3
* DistilBART sshleifer/distilbart-cnn-12-6 (abstractive), input truncated
  to 1024 tokens, 4 beams, max 142 / min 56 tokens (the checkpoint's own
  CNN/DM generation settings)
Metrics: ROUGE-1/2/L F1 (rouge-score, Porter stemmer), compression ratio
(summary words / article words), per-article CPU latency.

Run:  python notebooks/eval_summarization.py [--n 100]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from _common import SEED, Timer, latency_stats, save_results
from src.summarizer import (DistilBartSummarizer, compression_ratio, split_sentences,
                            textrank_summary)


def score(scorer, refs, hyps):
    keys = ("rouge1", "rouge2", "rougeL", "rougeLsum")
    agg = {k: [] for k in keys}
    for r, h in zip(refs, hyps):
        # rougeLsum expects newline-separated sentences
        s = scorer.score("\n".join(split_sentences(r)), "\n".join(split_sentences(h)))
        for k in keys:
            agg[k].append(s[k])
    out = {}
    for k in keys:
        out[k] = {"precision": round(float(np.mean([x.precision for x in agg[k]])), 4),
                  "recall": round(float(np.mean([x.recall for x in agg[k]])), 4),
                  "f1": round(float(np.mean([x.fmeasure for x in agg[k]])), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    from datasets import load_dataset
    from rouge_score import rouge_scorer

    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="validation")
    idx = np.random.default_rng(SEED).choice(len(ds), args.n, replace=False)
    sub = ds.select(sorted(int(i) for i in idx))
    articles, refs = list(sub["article"]), list(sub["highlights"])
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)

    systems, latencies = {}, {}
    systems["lead3"] = [" ".join(split_sentences(a)[:3]) for a in articles]

    tr, lat = [], []
    for a in articles:
        s = time.perf_counter()
        tr.append(textrank_summary(a, max_sentences=3, ratio=1.0)["summary"])
        lat.append((time.perf_counter() - s) * 1000)
    systems["textrank_3_sentences"], latencies["textrank_3_sentences"] = tr, lat

    with Timer() as load:
        bart = DistilBartSummarizer()
    ab, lat = [], []
    for i, a in enumerate(articles):
        s = time.perf_counter()
        ab.append(bart.summarize(a, ratio=None, min_tokens=56, max_tokens=142, chunk=False)["summary"])
        lat.append((time.perf_counter() - s) * 1000)
        if i % 10 == 0:
            print(f"distilbart {i + 1}/{len(articles)}  {lat[-1]:.0f} ms", flush=True)
    systems["distilbart_cnn_12_6"], latencies["distilbart_cnn_12_6"] = ab, lat

    results = {}
    for name, hyps in systems.items():
        results[name] = {
            "rouge": score(scorer, refs, hyps),
            "compression_ratio_mean": round(float(np.mean([compression_ratio(a, h) for a, h in zip(articles, hyps)])), 4),
            "summary_words_mean": round(float(np.mean([len(h.split()) for h in hyps])), 1),
        }
        if name in latencies:
            results[name]["latency"] = latency_stats(latencies[name])
        print(name, results[name]["rouge"]["rouge1"]["f1"], results[name]["rouge"]["rouge2"]["f1"],
              results[name]["rouge"]["rougeL"]["f1"])

    save_results("summarization", {
        "dataset": f"abisee/cnn_dailymail 3.0.0 validation, {args.n} random articles (seed {SEED})",
        "article_words_mean": round(float(np.mean([len(a.split()) for a in articles])), 1),
        "reference_words_mean": round(float(np.mean([len(r.split()) for r in refs])), 1),
        "distilbart_load_seconds": round(load.seconds, 2),
        "systems": results,
        "example": {"article_id": sub[0]["id"], "reference": refs[0],
                    "textrank": systems["textrank_3_sentences"][0],
                    "distilbart": systems["distilbart_cnn_12_6"][0]},
    })


if __name__ == "__main__":
    main()
