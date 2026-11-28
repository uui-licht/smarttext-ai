"""Evaluate keyword extraction (YAKE vs TF-IDF) on the Inspec test set.

Data: midas/inspec (Hugging Face), "extraction" config, test split
(500 scientific abstracts with author-assigned keyphrases). Gold phrases are
the extractive (present-in-text) keyphrases. Predicted and gold phrases are
lower-cased and Porter-stemmed word by word before exact matching.
Metrics: Precision@5, Recall@5, F1@5 (macro-averaged over documents).

Note: TF-IDF here is fitted on the sentences of each single abstract (the
same way the app uses it), not on the whole corpus.

Run:  python notebooks/eval_keywords.py
"""
from __future__ import annotations

import urllib.request

import numpy as np
from nltk.stem import PorterStemmer

from _common import DATA_DIR, save_results
from src.keywords import tfidf_keywords, yake_keywords

STEM = PorterStemmer()
PARQUET_URL = "https://huggingface.co/api/datasets/midas/inspec/parquet/extraction/test/0.parquet"


def norm(phrase: str) -> str:
    return " ".join(STEM.stem(w) for w in phrase.lower().replace("-", " ").split())


def main():
    from datasets import load_dataset

    # The repo's loading script is not supported by datasets>=4, so the
    # Hub's auto-converted parquet export of the same split is read instead.
    local = DATA_DIR / "inspec" / "extraction_test.parquet"
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(urllib.request.urlopen(PARQUET_URL, timeout=300).read())
    ds = load_dataset("parquet", split="train", data_files=str(local))
    docs = [" ".join(toks) for toks in ds["document"]]
    golds = []
    for toks, tags in zip(ds["document"], ds["doc_bio_tags"]):
        phrases, cur = [], []
        for w, t in zip(toks, tags):
            if t == "B":
                if cur:
                    phrases.append(" ".join(cur))
                cur = [w]
            elif t == "I" and cur:
                cur.append(w)
            else:
                if cur:
                    phrases.append(" ".join(cur))
                cur = []
        if cur:
            phrases.append(" ".join(cur))
        golds.append({norm(p) for p in phrases})

    results = {}
    k = 5
    for name, fn in (("yake", lambda d: yake_keywords(d, top_n=k)),
                     ("tfidf", lambda d: tfidf_keywords(d, top_n=k))):
        P, R, F = [], [], []
        for doc, gold in zip(docs, golds):
            if not gold:
                continue
            pred = [norm(x["keyword"]) for x in fn(doc)][:k]
            hits = len(set(pred) & gold)
            p = hits / k
            r = hits / len(gold)
            P.append(p); R.append(r); F.append(2 * p * r / (p + r) if p + r else 0.0)
        results[name] = {"precision_at_5": round(float(np.mean(P)), 4),
                         "recall_at_5": round(float(np.mean(R)), 4),
                         "f1_at_5": round(float(np.mean(F)), 4), "documents": len(P)}
        print(name, results[name])

    save_results("keywords", {
        "dataset": "midas/inspec 'extraction' test split (present keyphrases from BIO tags)",
        "matching": "exact match after lower-casing and Porter stemming",
        "avg_gold_keyphrases": round(float(np.mean([len(g) for g in golds])), 2),
        "results": results})


if __name__ == "__main__":
    main()
