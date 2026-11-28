"""Evaluate spaCy en_core_web_sm POS tagging and NER on public benchmarks.

POS: Universal Dependencies English-EWT test set (UPOS tags), downloaded
from the official UD GitHub repository. Gold tokenisation is given to spaCy,
so only tagging is measured. Metrics: token accuracy, per-tag and macro
precision/recall/F1.

NER: CoNLL-2003 English test set (eriktks/conll2003 on Hugging Face). spaCy
uses the 18-label OntoNotes scheme, so its labels are mapped to CoNLL's 4:
PERSON->PER, ORG->ORG, GPE/LOC/FAC->LOC,
NORP/EVENT/PRODUCT/WORK_OF_ART/LANGUAGE/LAW->MISC; DATE, MONEY, CARDINAL etc.
are dropped because CoNLL does not annotate them. Scoring is exact span +
type match (entity-level), micro and macro over the 4 types. The mapping is
approximate (e.g. CoNLL tags nationalities as MISC, spaCy as NORP), so the
scores measure how well the off-the-shelf model transfers, not a model
trained on CoNLL.

Run:  python notebooks/eval_ner_pos.py
"""
from __future__ import annotations

import urllib.request
from collections import Counter

from spacy.tokens import Doc

from _common import DATA_DIR, Timer, save_results
from src.syntactic_ner import load_spacy

UD_URL = ("https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/"
          "master/en_ewt-ud-test.conllu")
SPACY_TO_CONLL = {"PERSON": "PER", "ORG": "ORG", "GPE": "LOC", "LOC": "LOC", "FAC": "LOC",
                  "NORP": "MISC", "EVENT": "MISC", "PRODUCT": "MISC", "WORK_OF_ART": "MISC",
                  "LANGUAGE": "MISC", "LAW": "MISC"}
CONLL_TYPES = ["PER", "ORG", "LOC", "MISC"]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def read_conllu(text):
    sents, cur = [], []
    for line in text.splitlines():
        if not line.strip():
            if cur:
                sents.append(cur)
                cur = []
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if "-" in cols[0] or "." in cols[0]:
            continue
        cur.append((cols[1], cols[3]))
    if cur:
        sents.append(cur)
    return sents


def eval_pos(nlp):
    path = DATA_DIR / "ud_en_ewt_test.conllu"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(urllib.request.urlopen(UD_URL, timeout=300).read())
    sents = read_conllu(path.read_text(encoding="utf-8"))
    gold, pred = [], []
    with Timer() as t:
        for s in sents:
            doc = nlp(Doc(nlp.vocab, words=[w for w, _ in s]))
            gold += [g for _, g in s]
            pred += [tok.pos_ for tok in doc]
    tags = sorted(set(gold))
    per_tag, f1s = {}, []
    for tag in tags:
        tp = sum(g == p == tag for g, p in zip(gold, pred))
        fp = sum(p == tag and g != tag for g, p in zip(gold, pred))
        fn = sum(g == tag and p != tag for g, p in zip(gold, pred))
        p_, r_, f_ = prf(tp, fp, fn)
        per_tag[tag] = {"precision": p_, "recall": r_, "f1": f_, "support": tp + fn}
        f1s.append(f_)
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {"dataset": "UD English-EWT test (" + UD_URL + ")", "sentences": len(sents),
            "tokens": len(gold), "accuracy": round(acc, 4),
            "macro_precision": round(sum(v["precision"] for v in per_tag.values()) / len(tags), 4),
            "macro_recall": round(sum(v["recall"] for v in per_tag.values()) / len(tags), 4),
            "macro_f1": round(sum(f1s) / len(f1s), 4), "per_tag": per_tag,
            "seconds": round(t.seconds, 2)}


def iob_spans(tags):
    spans, start, typ = [], None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag == "O" or tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != typ):
            if start is not None:
                spans.append((start, i, typ))
                start, typ = None, None
            if tag != "O":
                start, typ = i, tag[2:]
    return spans


def eval_ner(nlp):
    from datasets import load_dataset

    # auto-converted parquet export (the repo's loading script is unsupported in datasets>=4)
    ds = load_dataset("eriktks/conll2003", split="test", revision="refs/convert/parquet")
    names = ds.features["ner_tags"].feature.names
    counts = {t: Counter() for t in CONLL_TYPES}
    n_sent = 0
    with Timer() as t:
        for row in ds:
            words = row["tokens"]
            if not words or words[0] == "-DOCSTART-":
                continue
            n_sent += 1
            gold = set(iob_spans([names[i] for i in row["ner_tags"]]))
            doc = nlp(Doc(nlp.vocab, words=words))
            pred = {(e.start, e.end, SPACY_TO_CONLL[e.label_]) for e in doc.ents
                    if e.label_ in SPACY_TO_CONLL}
            for typ in CONLL_TYPES:
                g = {s for s in gold if s[2] == typ}
                p = {s for s in pred if s[2] == typ}
                counts[typ]["tp"] += len(g & p)
                counts[typ]["fp"] += len(p - g)
                counts[typ]["fn"] += len(g - p)
    per_type = {}
    for typ, c in counts.items():
        p_, r_, f_ = prf(c["tp"], c["fp"], c["fn"])
        per_type[typ] = {"precision": p_, "recall": r_, "f1": f_, "gold": c["tp"] + c["fn"]}
    tot = Counter()
    for c in counts.values():
        tot.update(c)
    mp, mr, mf = prf(tot["tp"], tot["fp"], tot["fn"])
    no_misc = Counter()
    for typ in ("PER", "ORG", "LOC"):
        no_misc.update(counts[typ])
    return {"dataset": "CoNLL-2003 English test (eriktks/conll2003)", "sentences": n_sent,
            "label_mapping": SPACY_TO_CONLL,
            "micro": dict(zip(("precision", "recall", "f1"), (mp, mr, mf))),
            "macro": {k: round(sum(v[k] for v in per_type.values()) / 4, 4)
                      for k in ("precision", "recall", "f1")},
            "micro_PER_ORG_LOC_only": dict(zip(("precision", "recall", "f1"),
                                               prf(no_misc["tp"], no_misc["fp"], no_misc["fn"]))),
            "per_type": per_type, "seconds": round(t.seconds, 2)}


def main():
    import spacy

    nlp = load_spacy()
    out = {"spacy_version": spacy.__version__, "model": nlp.meta["name"],
           "model_version": nlp.meta["version"]}
    out["pos"] = eval_pos(nlp)
    print("POS accuracy", out["pos"]["accuracy"], "macro F1", out["pos"]["macro_f1"])
    out["ner"] = eval_ner(nlp)
    print("NER micro", out["ner"]["micro"], "macro", out["ner"]["macro"])
    save_results("pos_ner", out)


if __name__ == "__main__":
    main()
