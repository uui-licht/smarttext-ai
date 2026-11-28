"""Language identification.

Three layers, all free and CPU only:

1. fastText ``lid.176.ftz`` (Joulin et al. 2016, CC BY-SA 3.0): 176 languages,
   including Sindhi (sd), Urdu (ur), English (en), Punjabi (pa / pnb),
   Pashto (ps), Persian (fa), Arabic (ar), Hindi (hi) and Balochi-adjacent
   Iranian languages. The file is ~0.9 MB.
2. A Roman Urdu layer. fastText has no "Urdu written in Latin letters" class
   and usually calls it English (or Indonesian, Italian, ...). When the text
   is mostly Latin script, a char n-gram TF-IDF + LR model trained by
   ``notebooks/train_lang_id.py`` decides Roman Urdu vs. not.
3. Unicode script detection, reported alongside the language.

Per-sentence detection is also offered so mixed text (e.g. Urdu + English)
shows the share of each language.
"""
from __future__ import annotations

import re
import time
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FASTTEXT_PATH = ROOT / "models" / "lid.176.ftz"
FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
RU_LAYER_PATH = ROOT / "models" / "roman_urdu_lid.joblib"

ROMAN_URDU = "ur-Latn"
RU_THRESHOLD = 0.5
UNDETERMINED = "und"

# Names for codes langcodes doesn't know or names awkwardly.
_NAMES = {ROMAN_URDU: "Roman Urdu", UNDETERMINED: "Undetermined", "pnb": "Punjabi (Shahmukhi)",
          "pa": "Punjabi (Gurmukhi)", "als": "Alemannic", "sh": "Serbo-Croatian",
          "bh": "Bihari", "nah": "Nahuatl", "eml": "Emilian-Romagnol", "cbk": "Chavacano",
          "ckb": "Kurdish (Sorani)", "ku": "Kurdish (Kurmanji)"}
_NATIVE = {"sd": "سنڌي", "ur": "اردو", ROMAN_URDU: "Roman Urdu", "en": "English", "pnb": "پنجابی",
           "pa": "ਪੰਜਾਬੀ", "ps": "پښتو", "fa": "فارسی", "ar": "العربية", "hi": "हिन्दी",
           "bn": "বাংলা", "zh": "中文"}

_URL = re.compile(r"https?://\S+|www\.\S+")
_NOISE = re.compile(r"[\d_@#]+")
_WS = re.compile(r"\s+")
# sentence ends in Latin and Perso-Arabic scripts (Urdu/Sindhi full stop ۔, Arabic ؟ and ؛), Devanagari danda
_SEG = re.compile(r"(?<=[.!?۔؟؛।])\s+|\n+")

# Pipelines in this app that only work for English input.
ENGLISH_ONLY = ("spaCy POS/NER", "English sentiment", "keywords", "summaries")


_TOKEN = re.compile(r"\S+")
_SENT_END = re.compile(r"[.!?]['\")]*$")


def mask_names(text: str) -> str:
    """Drop capitalised words that don't start a sentence (Karachi, Imran Khan, ...).

    Names are shared by English and Roman Urdu text, so the Roman Urdu layer
    should decide on the other words. Used in training and at prediction time.
    Dropping a capitalised first word as well was tried and measured worse
    (see README), so a name that opens a sentence still counts.
    """
    out, start = [], True
    for tok in _TOKEN.findall(text):
        if start or not tok[:1].isupper():
            out.append(tok)
        start = bool(_SENT_END.search(tok))
    return " ".join(out)


def ru_features(text: str) -> str:
    from .sentiment import normalize_roman_urdu

    return normalize_roman_urdu(mask_names(text))


def split_segments(text: str) -> list[str]:
    return [s.strip() for s in _SEG.split(text) if s and s.strip()]


class LanguageModelMissing(RuntimeError):
    pass


def language_name(code: str) -> str:
    if code in _NAMES:
        return _NAMES[code]
    try:
        import langcodes

        return langcodes.Language.get(code).display_name()
    except Exception:  # unknown code or langcodes not installed
        return code


def native_name(code: str) -> str:
    return _NATIVE.get(code, "")


def script_profile(text: str) -> dict[str, float]:
    """Share of letters per Unicode script (first word of the char name)."""
    counts: Counter = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        try:
            script = unicodedata.name(ch).split(" ")[0]
        except ValueError:
            continue
        if script == "CJK":
            script = "HAN"
        counts[script] += 1
    total = sum(counts.values())
    return {s.title(): round(c / total, 4) for s, c in counts.most_common()} if total else {}


def main_script(text: str) -> str:
    prof = script_profile(text)
    return next(iter(prof), "None")


def _prep(text: str) -> str:
    # fastText's predict() rejects newlines; digits/URLs carry no language signal
    return _WS.sub(" ", _NOISE.sub(" ", _URL.sub(" ", text))).strip()


def _strip_label(label: str) -> str:
    return label.replace("__label__", "")


@lru_cache(maxsize=1)
def load_fasttext(path: str | None = None):
    path = Path(path or FASTTEXT_PATH)
    if not path.exists():
        raise LanguageModelMissing(
            f"{path.name} not found. Download it (0.9 MB) with:\n"
            f"curl -L -o models/lid.176.ftz {FASTTEXT_URL}")
    import fasttext

    fasttext.FastText.eprint = lambda *a, **k: None  # silence the load warning
    return fasttext.load_model(str(path))


@lru_cache(maxsize=1)
def load_ru_layer(path: str | None = None):
    path = Path(path or RU_LAYER_PATH)
    if not path.exists():
        return None
    import joblib

    return joblib.load(path)


def fasttext_topk(model, text: str, k: int = 3) -> list[tuple[str, float]]:
    # model.f.predict avoids fasttext's numpy-1 only wrapper (np.array(copy=False)).
    # Like that wrapper, end the line with a newline: without it the last word is
    # dropped and a one-word input returns no prediction at all.
    pairs = model.f.predict(text + "\n", k, 0.0, "strict")
    return [(_strip_label(lab), float(p)) for p, lab in pairs]


# Letters used by one language of the region and not by Urdu, Arabic or Persian.
# fastText often calls short Sindhi text Arabic and Pashto text Persian (see
# results/lang_id.json); when these letters appear, the language is overridden.
DISTINCT_LETTERS = {
    "sd": set("ٻڄڃڇڊڌڍڏڦڪڳڱڻٺٽٿڀڙ"),
    "ps": set("ټډړږښګڼځڅۍ"),
}
# fastText answers a letter rule may overrule (Arabic-script neighbours only)
_NEIGHBOURS = {"ar", "arz", "fa", "ur", "pnb", "azb", "ps", "sd", "mzn", "ckb", "ug", "ku", "tg"}


def letter_rule(text: str, fasttext_code: str) -> str | None:
    if fasttext_code not in _NEIGHBOURS:
        return None
    counts = {lang: sum(ch in letters for ch in text) for lang, letters in DISTINCT_LETTERS.items()}
    lang, n = max(counts.items(), key=lambda kv: kv[1])
    if n == 0 or lang == fasttext_code or list(counts.values()).count(n) > 1:
        return None
    return lang


class LanguageDetector:
    name = "fastText lid.176 + Roman Urdu layer + letter rule"

    def __init__(self, ft_path: str | None = None, ru_path: str | None = None, letter_rules: bool = True):
        self.ft = load_fasttext(ft_path)
        self.ru = load_ru_layer(ru_path)
        self.letter_rules = letter_rules

    def roman_urdu_prob(self, text: str) -> float | None:
        if self.ru is None:
            return None
        feats = ru_features(text)
        if not feats:
            return None
        proba = self.ru.predict_proba([feats])[0]
        return float(proba[list(self.ru.classes_).index(1)])

    def detect(self, text: str, k: int = 3) -> dict:
        t0 = time.perf_counter()
        clean = _prep(text)
        prof = script_profile(clean)
        script = next(iter(prof), "None")
        top = fasttext_topk(self.ft, clean, k) if clean and prof else []
        if not top:
            return {"code": UNDETERMINED, "name": language_name(UNDETERMINED), "native": "",
                    "confidence": 0.0, "script": script, "scripts": prof, "top": [],
                    "method": "none", "roman_urdu_prob": None,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}
        code, conf, method = top[0][0], top[0][1], "fastText"
        ru_p = None
        if script == "Arabic" and self.letter_rules:
            rule = letter_rule(clean, code)
            if rule:
                # not a probability: the rule fires on letters only that language uses
                top = [(rule, None)] + [(c, p) for c, p in top if c != rule][: k - 1]
                code, conf, method = rule, None, f"{language_name(rule)} letters"
        if script == "Latin" and prof.get("Latin", 0) >= 0.8:
            ru_p = self.roman_urdu_prob(clean)
            if ru_p is not None and ru_p >= RU_THRESHOLD:
                # Roman Urdu takes the top slot; fastText's guesses are scaled below it
                top = [(ROMAN_URDU, ru_p)] + [(c, p * (1 - ru_p)) for c, p in top[: k - 1]]
                code, conf, method = ROMAN_URDU, ru_p, "Roman Urdu layer"
        return {
            "code": code, "name": language_name(code), "native": native_name(code),
            "confidence": None if conf is None else round(conf, 4), "script": script, "scripts": prof,
            "top": [{"code": c, "name": language_name(c), "prob": None if p is None else round(p, 4)}
                    for c, p in top],
            "method": method, "roman_urdu_prob": None if ru_p is None else round(ru_p, 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    def detect_sentences(self, sentences: list[str], min_chars: int = 12) -> dict:
        """Detect each sentence; shares are weighted by sentence length."""
        rows, weight = [], defaultdict(float)
        for s in sentences:
            if len(_prep(s)) < min_chars:
                continue
            d = self.detect(s, k=1)
            rows.append({"sentence": s, "code": d["code"], "name": d["name"],
                         "confidence": d["confidence"], "script": d["script"]})
            weight[d["code"]] += len(s)
        total = sum(weight.values()) or 1.0
        shares = {c: round(w / total, 4) for c, w in sorted(weight.items(), key=lambda kv: -kv[1])}
        return {"sentences": rows, "shares": shares, "mixed": sum(v >= 0.1 for v in shares.values()) > 1}
