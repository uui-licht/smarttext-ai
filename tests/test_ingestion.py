import pytest

from src import ingestion
from src.ingestion import IngestionError


def test_clean_removes_urls_html_and_extra_space():
    raw = "<p>Hello   <b>world</b>!</p> Visit https://example.com now.\x07\n\n\n\nBye."
    out = ingestion.clean_text(raw)
    assert "<" not in out and "http" not in out and "\x07" not in out
    assert "Hello world!" in out
    assert "\n\n\n" not in out and out.endswith("Bye.")


def test_clean_keeps_sentence_boundaries_and_joins_hard_wraps():
    out = ingestion.clean_text("This is a line that\nwraps here. Next sentence.\n\nNew para.")
    assert "line that wraps here. Next sentence." in out
    assert "\n\nNew para." in out


def test_html_entities_unescaped():
    assert ingestion.clean_text("Tom &amp; Jerry") == "Tom & Jerry"


def test_validate_empty_and_oversized():
    with pytest.raises(IngestionError):
        ingestion.validate_text("   ")
    with pytest.raises(IngestionError):
        ingestion.validate_text("word " * 10_001)
    assert ingestion.validate_text("word " * 10_000)


def test_read_txt_encodings():
    assert ingestion.read_txt("café".encode("utf-8")) == "café"
    assert ingestion.read_txt("café".encode("cp1252")) == "café"


def test_load_input_rejects_other_extensions():
    with pytest.raises(IngestionError):
        ingestion.load_input(filename="a.docx", data=b"x")


def _make_pdf(text: str) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    if text:
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_read_pdf_roundtrip():
    data = _make_pdf("SmartText AI reads PDF files. It works well.")
    text = ingestion.load_input(filename="doc.pdf", data=data)
    assert "SmartText AI reads PDF files." in text


def test_blank_pdf_is_reported_as_scanned():
    with pytest.raises(IngestionError, match="scanned"):
        ingestion.read_pdf(_make_pdf(""))


def test_corrupt_pdf():
    with pytest.raises(IngestionError):
        ingestion.read_pdf(b"%PDF-1.4 not really a pdf")


def test_linguistic_preprocess_stopwords():
    from src.syntactic_ner import load_spacy

    doc = load_spacy()("The cats are running quickly.")
    toks = ingestion.linguistic_preprocess(doc, remove_stopwords=True)
    lemmas = [t["lemma"] for t in toks]
    assert "the" not in lemmas and "cat" in lemmas and "run" in lemmas
