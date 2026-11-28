"""Layer 3 - Hybrid summarization.

* Extractive: TextRank over TF-IDF sentence similarity (PageRank, networkx)
* Abstractive: DistilBART (sshleifer/distilbart-cnn-12-6), lazy loaded
"""
from __future__ import annotations

import re

import numpy as np

DISTILBART_NAME = "sshleifer/distilbart-cnn-12-6"

_ABBREV = ["Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "vs", "etc", "Inc",
           "Ltd", "Co", "Corp", "Gen", "Gov", "Sen", "Rep", "No", "Fig", "e.g", "i.e",
           "U.S", "U.K", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep",
           "Sept", "Oct", "Nov", "Dec"]
_ABBREV_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.")
_SENT_END_RE = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Regex sentence splitter that keeps common abbreviations intact."""
    protected = _ABBREV_RE.sub(lambda m: m.group(1) + "<DOT>", text)
    sents = []
    for para in re.split(r"\n\s*\n", protected):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        sents.extend(s.strip() for s in _SENT_END_RE.split(para) if s.strip())
    return [s.replace("<DOT>", ".") for s in sents]


def _n_select(n_sents: int, ratio: float, min_sents: int = 1) -> int:
    return max(min_sents, min(n_sents, int(round(n_sents * ratio))))


def textrank_summary(text: str, ratio: float = 0.3, max_sentences: int | None = None,
                     damping: float = 0.85) -> dict:
    """Extractive summary; selected sentences are returned in original order."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import networkx as nx

    sents = split_sentences(text)
    if len(sents) <= 1:
        return {"summary": " ".join(sents), "sentences": sents, "scores": [1.0] * len(sents)}
    k = _n_select(len(sents), ratio)
    if max_sentences:
        k = min(k, max_sentences)
    try:
        X = TfidfVectorizer(stop_words="english").fit_transform(sents)
        sim = cosine_similarity(X)
    except ValueError:  # all stop words
        sim = np.ones((len(sents), len(sents)))
    np.fill_diagonal(sim, 0.0)
    graph = nx.from_numpy_array(sim)
    try:
        ranks = nx.pagerank(graph, alpha=damping, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        ranks = {i: 1.0 / len(sents) for i in range(len(sents))}
    top = sorted(sorted(ranks, key=ranks.get, reverse=True)[:k])
    chosen = [sents[i] for i in top]
    return {"summary": " ".join(chosen), "sentences": chosen,
            "scores": [round(float(ranks[i]), 5) for i in top]}


class DistilBartSummarizer:
    """Abstractive summarizer; input longer than 1024 tokens is chunked."""
    name = "DistilBART (CNN/DM 12-6)"
    max_input_tokens = 1024

    def __init__(self, model_name: str = DISTILBART_NAME):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()

    def _chunks(self, text: str) -> list[str]:
        budget = self.max_input_tokens - 24
        chunks, cur, cur_len = [], [], 0
        for s in split_sentences(text) or [text]:
            n = len(self.tokenizer.tokenize(s))
            if cur and cur_len + n > budget:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            cur.append(s)
            cur_len += n
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    def summarize(self, text: str, ratio: float | None = 0.3, num_beams: int = 4,
                  min_tokens: int = 20, max_tokens: int = 200,
                  chunk: bool = True) -> dict:
        """ratio=None uses max_tokens as a fixed length; chunk=False truncates
        the input to 1024 tokens (the standard CNN/DM evaluation setting)."""
        import torch

        parts = []
        chunks = self._chunks(text) if chunk else [text]
        for chunk_text in chunks:
            n_in = len(self.tokenizer.tokenize(chunk_text))
            if ratio is None:
                target = max_tokens
            else:
                target = int(np.clip(n_in * ratio, min_tokens + 10, max_tokens))
            enc = self.tokenizer(chunk_text, return_tensors="pt", truncation=True,
                                 max_length=self.max_input_tokens)
            with torch.inference_mode():
                ids = self.model.generate(
                    **enc, num_beams=num_beams, max_length=target,
                    min_length=min(min_tokens, target - 5), no_repeat_ngram_size=3,
                    length_penalty=2.0, early_stopping=True)
            out = self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
            # CNN/DM-trained BART writes " ." - tidy spacing before punctuation
            parts.append(re.sub(r"\s+([.,!?;:])", r"\1", out))
        return {"summary": " ".join(parts), "chunks": len(chunks)}


def compression_ratio(source: str, summary: str) -> float:
    """Summary words / source words (lower = more compressed)."""
    n_src = len(source.split())
    return round(len(summary.split()) / n_src, 4) if n_src else 0.0
