"""Data shared by train_lang_id.py and eval_lang_id.py.

* SIB-200 (Adelani et al. 2024, built on FLORES-200), Hugging Face
  ``Davlan/sib200``: 205 language configs, the same sentences translated
  into each one; splits train 701 / validation 99 / test 204 per language.
* UCI Roman Urdu Data Set (id 458), the same file used for sentiment.
* SST-2 sentences (stanfordnlp/sst2), short informal English, and
  CNN/DailyMail news sentences (abisee/cnn_dailymail 3.0.0), as extra
  "not Roman Urdu" examples. CNN/DM matters because English sentences that
  name Pakistani people and places were mistaken for Roman Urdu without it.
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from _common import SEED
from src.sentiment import normalize_roman_urdu

SIB = "Davlan/sib200"

# FLORES code (ISO 639-3) -> fastText lid.176 label, where langcodes'
# own mapping is wrong for fastText or missing.
OVERRIDES = {
    "als": "sq",   # FLORES als = Tosk Albanian; fastText "als" = Alemannic
    "pbt": "ps", "pnb": "pnb", "azj": "az", "azb": "azb", "khk": "mn", "prs": "fa",
    "ydd": "yi", "plt": "mg", "zsm": "ms", "uzn": "uz", "lvs": "lv", "ekk": "et",
    "kmr": "ku", "ory": "or", "tgl": "tl", "nob": "no", "nno": "nn", "quy": "qu",
    "arz": "arz", "ckb": "ckb", "gaz": "om", "swh": "sw", "npi": "ne", "pes": "fa",
    "arb": "ar", "acm": "ar", "acq": "ar", "aeb": "ar", "ajp": "ar", "apc": "ar",
    "ars": "ar", "ary": "ar",
}
# Labels counted as the same answer (fastText merges or splits these differently
# from FLORES): Arabic varieties, and the Serbo-Croatian standards.
EQUIVALENT = [{"ar", "arz"}, {"hr", "bs", "sr", "sh"}]


def sib_configs() -> list[str]:
    from datasets import get_dataset_config_names

    return sorted(get_dataset_config_names(SIB))


def flores_to_fasttext(config: str, ft_labels: set[str]) -> str | None:
    """'snd_Arab' -> 'sd'; None when lid.176 has no such language."""
    iso3, script = config.split("_", 1)
    if iso3 == "pan" and script == "Guru":
        return "pa"
    code = OVERRIDES.get(iso3)
    if code is None:
        import langcodes

        try:
            code = langcodes.standardize_tag(iso3, macro=True).split("-")[0]
        except Exception:
            return None
    return code if code in ft_labels else None


def same_language(pred: str, gold: str) -> bool:
    if pred == gold:
        return True
    return any(pred in g and gold in g for g in EQUIVALENT)


def load_sib(split: str, configs: list[str] | None = None) -> pd.DataFrame:
    from datasets import load_dataset

    frames = []
    for cfg in configs or sib_configs():
        ds = load_dataset(SIB, cfg, split=split)
        frames.append(pd.DataFrame({"text": ds["text"], "config": cfg}))
    return pd.concat(frames, ignore_index=True)


def roman_urdu_split():
    """Deduplicated UCI Roman Urdu sentences, 80/20 split (seed 42)."""
    from train_roman_urdu import load_raw

    raw = load_raw()
    df = raw.assign(norm=raw["text"].map(normalize_roman_urdu))
    df = df[df["norm"].str.len() >= 3].drop_duplicates(subset="norm")
    # raw sentences (deduplicated on their normalised form), so every feature
    # step applied to the negatives is applied to these too
    tr, te = train_test_split(df["text"].str.strip().tolist(), test_size=0.2, random_state=SEED)
    return tr, te, {"raw_rows": int(len(raw)), "after_dedupe": int(len(df))}


def sst2_sentences(split: str) -> list[str]:
    from datasets import load_dataset

    return load_dataset("stanfordnlp/sst2", split=split)["sentence"]


SOUTH_ASIA = re.compile(r"\b(Pakistan|Pakistani|Karachi|Lahore|Islamabad|Peshawar|Quetta|Sindh|Punjab|"
                        r"India|Indian|Delhi|Mumbai|Bangladesh|Dhaka|Kashmir|Khan|Sharif|Bhutto|Imran)\b")


def cnn_sentences(split: str, n_articles: int, seed: int = SEED) -> tuple[list[str], list[str]]:
    """English news sentences (5-60 words) from CNN/DailyMail.

    Returns (all sentences, the subset that mentions South Asian names/places).
    The second list is the hard case for the Roman Urdu layer.
    """
    import random

    from datasets import load_dataset
    from src.summarizer import split_sentences

    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=split)
    idx = random.Random(seed).sample(range(len(ds)), min(n_articles, len(ds)))
    sents = []
    for art in ds.select(idx)["article"]:
        for s in split_sentences(art):
            if 5 <= len(s.split()) <= 60 and "|" not in s:
                sents.append(s)
    return sents, [s for s in sents if SOUTH_ASIA.search(s)]
