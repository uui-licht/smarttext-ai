"""Layer 2 - Ingestion & sanitization.

Reads raw text, .txt and .pdf input, validates length and cleans the
text with regular expressions while keeping sentence boundaries.
"""
from __future__ import annotations

import html
import io
import re

MAX_WORDS = 10_000

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
# Control / non-printable characters except newline and tab.
_NON_PRINTABLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏﻿]")
_SPACES_RE = re.compile(r"[ \t ]+")
_MANY_NEWLINES_RE = re.compile(r"\n\s*\n+")
# A line that ends without punctuation followed by a lower-case line is
# usually a hard wrap inside one sentence (common in PDFs).
_HARD_WRAP_RE = re.compile(r"(?<![.!?:;\n])\n(?=[a-z])")
_HYPHEN_WRAP_RE = re.compile(r"(\w)-\n(\w)")


class IngestionError(ValueError):
    """Raised for empty, unreadable or oversized input."""


def clean_text(text: str, remove_emails: bool = True) -> str:
    """Regex sanitization: URLs, HTML tags, non-printables, extra spaces.

    Paragraph breaks are kept as a blank line and sentence punctuation is
    left untouched so the summarizer can still split sentences.
    """
    if not text:
        return ""
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    if remove_emails:
        text = _EMAIL_RE.sub(" ", text)
    text = _NON_PRINTABLE_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)
    text = _HARD_WRAP_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MANY_NEWLINES_RE.sub("\n\n", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def validate_text(text: str, max_words: int = MAX_WORDS) -> str:
    """Raise IngestionError for empty or oversized text, else return it."""
    if text is None or not text.strip():
        raise IngestionError("The input text is empty.")
    n = word_count(text)
    if n > max_words:
        raise IngestionError(
            f"The input has {n:,} words; the limit is {max_words:,} words.")
    return text


def read_txt(data: bytes) -> str:
    """Decode an uploaded .txt file (UTF-8 first, then cp1252/latin-1)."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise IngestionError("Could not decode the text file.")


def read_pdf(data: bytes) -> str:
    """Extract text from a PDF with pdfplumber.

    Raises IngestionError for corrupt files and for scanned/image-only
    PDFs that contain no text layer.
    """
    import pdfplumber

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [(p.extract_text() or "") for p in pdf.pages]
    except Exception as exc:  # pdfplumber raises several exception types
        raise IngestionError(f"Could not read the PDF file ({exc.__class__.__name__}).") from exc
    text = "\n\n".join(p for p in pages if p.strip())
    if not text.strip():
        raise IngestionError(
            "No text found in the PDF. It may be a scanned/image PDF, "
            "which needs OCR (out of scope).")
    return text


def load_input(text: str | None = None, filename: str | None = None,
               data: bytes | None = None, max_words: int = MAX_WORDS) -> str:
    """Single entry point used by the UI: read, clean and validate."""
    if data is not None and filename:
        name = filename.lower()
        if name.endswith(".pdf"):
            raw = read_pdf(data)
        elif name.endswith(".txt"):
            raw = read_txt(data)
        else:
            raise IngestionError("Only .txt and .pdf files are supported.")
    else:
        raw = text or ""
    cleaned = clean_text(raw)
    return validate_text(cleaned, max_words)


def linguistic_preprocess(doc, remove_stopwords: bool = False,
                          remove_punct: bool = True) -> list[dict]:
    """Tokens and lemmas from a spaCy Doc, with optional stop-word filter."""
    out = []
    for tok in doc:
        if tok.is_space:
            continue
        if remove_punct and tok.is_punct:
            continue
        if remove_stopwords and tok.is_stop:
            continue
        out.append({"token": tok.text, "lemma": tok.lemma_.lower(),
                    "is_stop": tok.is_stop})
    return out
