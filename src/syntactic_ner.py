"""Layer 3 - Syntactic & entity engine (spaCy en_core_web_sm)."""
from __future__ import annotations

import html
from collections import Counter
from functools import lru_cache

SPACY_MODEL = "en_core_web_sm"

# Categories named in the spec, plus the rest of the UPOS tag set.
POS_LABELS = {
    "NOUN": "Noun", "PROPN": "Proper noun", "VERB": "Verb", "AUX": "Auxiliary",
    "ADJ": "Adjective", "ADV": "Adverb", "PRON": "Pronoun",
    "ADP": "Preposition", "CCONJ": "Conjunction", "SCONJ": "Sub. conjunction",
    "DET": "Determiner", "NUM": "Numeral", "PART": "Particle",
    "INTJ": "Interjection", "PUNCT": "Punctuation", "SYM": "Symbol", "X": "Other",
}

# Main entity types from the spec first; all other spaCy labels still shown.
MAIN_ENTITIES = ["PERSON", "ORG", "GPE", "DATE", "MONEY"]
ENTITY_COLORS = {
    "PERSON": "#f4a261", "ORG": "#2a9d8f", "GPE": "#457b9d", "LOC": "#8ecae6",
    "DATE": "#e9c46a", "TIME": "#f6bd60", "MONEY": "#90be6d", "PERCENT": "#a7c957",
    "NORP": "#cdb4db", "FAC": "#b5838d", "PRODUCT": "#e76f51", "EVENT": "#ffafcc",
    "WORK_OF_ART": "#bde0fe", "LAW": "#adb5bd", "LANGUAGE": "#ffc8dd",
    "QUANTITY": "#d4a373", "ORDINAL": "#ccd5ae", "CARDINAL": "#e9edc9",
}
DEFAULT_COLOR = "#dddddd"

POS_COLORS = {
    "NOUN": "#8ecae6", "PROPN": "#219ebc", "VERB": "#f4a261", "AUX": "#f6bd60",
    "ADJ": "#90be6d", "ADV": "#a7c957", "PRON": "#cdb4db", "ADP": "#e9c46a",
    "CCONJ": "#ffafcc", "SCONJ": "#ffc8dd", "DET": "#dee2e6", "NUM": "#d4a373",
}


@lru_cache(maxsize=1)
def load_spacy(model: str = SPACY_MODEL):
    """Load spaCy once per process (the app also wraps it in st.cache_resource)."""
    import spacy

    nlp = spacy.load(model)
    nlp.max_length = max(nlp.max_length, 2_000_000)
    return nlp


def analyze(text: str, nlp=None):
    """Run spaCy and return a dict with doc, tokens, entities and counts."""
    nlp = nlp or load_spacy()
    doc = nlp(text)
    tokens = [
        {"token": t.text, "lemma": t.lemma_, "pos": t.pos_,
         "pos_label": POS_LABELS.get(t.pos_, t.pos_), "tag": t.tag_,
         "dep": t.dep_, "is_stop": t.is_stop}
        for t in doc if not t.is_space
    ]
    entities = [
        {"text": e.text, "label": e.label_, "start_char": e.start_char,
         "end_char": e.end_char}
        for e in doc.ents
    ]
    pos_counts = Counter(t["pos"] for t in tokens if t["pos"] not in ("PUNCT", "SPACE"))
    ent_counts = Counter(e["label"] for e in entities)
    return {"doc": doc, "tokens": tokens, "entities": entities,
            "pos_counts": dict(pos_counts.most_common()),
            "entity_counts": dict(ent_counts.most_common())}


def filter_entities(entities: list[dict], labels: list[str] | None) -> list[dict]:
    if not labels:
        return list(entities)
    wanted = set(labels)
    return [e for e in entities if e["label"] in wanted]


def _badge(inner: str, label: str, color: str) -> str:
    # Styled by ui/theme.css (class "ent", colour passed as --bc); the inline
    # fallback keeps it readable without the theme.
    return (f'<mark class="ent" style="--bc:{color};background:{color}40;">{inner}'
            f'<span>{label}</span></mark>')


def render_entities_html(text: str, entities: list[dict]) -> str:
    """Inline colour-coded entity badges as HTML (text is escaped)."""
    parts, pos = [], 0
    for e in sorted(entities, key=lambda x: x["start_char"]):
        if e["start_char"] < pos:
            continue
        parts.append(html.escape(text[pos:e["start_char"]]))
        parts.append(_badge(html.escape(text[e["start_char"]:e["end_char"]]),
                            e["label"], ENTITY_COLORS.get(e["label"], DEFAULT_COLOR)))
        pos = e["end_char"]
    parts.append(html.escape(text[pos:]))
    body = "".join(parts).replace("\n", "<br>")
    return f'<div class="ents">{body}</div>'


def render_pos_html(tokens: list[dict], pos_filter: list[str] | None = None) -> str:
    """Token-level POS highlights; tokens outside the filter stay plain."""
    wanted = set(pos_filter or POS_COLORS)
    out = []
    for t in tokens:
        word = html.escape(t["token"])
        if t["pos"] in wanted and t["pos"] in POS_COLORS:
            out.append(_badge(word, t["pos"], POS_COLORS[t["pos"]]))
        else:
            out.append(word)
    return f'<div class="ents">{" ".join(out)}</div>'
