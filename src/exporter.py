"""Layer 6 - Report export (JSON, CSV, PDF via fpdf2)."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

_PDF_REPLACEMENTS = {
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
    "—": "-", "…": "...", " ": " ", "•": "-",
}


def build_report(text: str, **sections) -> dict:
    """Assemble one report dict: input metadata plus any analysis sections.

    Typical sections: entities, pos_counts, sentiment, roman_urdu, keywords,
    summary, telemetry. Sections set to None are dropped.
    """
    report = {
        "metadata": {
            "tool": "SmartText AI",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "characters": len(text),
            "words": len(text.split()),
        },
        "input_preview": text[:500],
    }
    report.update({k: v for k, v in sections.items() if v is not None})
    return report


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=str)


def _flatten(prefix: str, value, rows: list):
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, rows)
    elif isinstance(value, list):
        if not value:
            rows.append((prefix, ""))
        for i, v in enumerate(value):
            _flatten(f"{prefix}[{i}]", v, rows)
    else:
        rows.append((prefix, value))


def to_csv(report: dict) -> str:
    """Flat key/value CSV: section, field path, value."""
    rows: list = []
    _flatten("", report, rows)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "field", "value"])
    for path, val in rows:
        section = path.split(".")[0].split("[")[0]
        w.writerow([section, path, val])
    return buf.getvalue()


def _latin1(text) -> str:
    s = str(text)
    for a, b in _PDF_REPLACEMENTS.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def to_pdf(report: dict) -> bytes:
    """Formatted PDF summary report (core Helvetica font, latin-1 text)."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin

    def heading(t):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 60, 110)
        pdf.cell(width, 8, _latin1(t), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Helvetica", "", 10)

    def para(t):
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(width, 5, _latin1(t), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(width, 10, "SmartText AI - Analysis Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    meta = report.get("metadata", {})
    para(f"Generated: {meta.get('generated_at', '')}   Words: {meta.get('words', '')}   "
         f"Characters: {meta.get('characters', '')}")

    heading("Input preview")
    para(report.get("input_preview", ""))

    sent = report.get("sentiment")
    if sent:
        heading("English sentiment")
        for key in ("classical", "transformer"):
            r = sent.get(key)
            if r:
                para(f"{r['model']}: {r['label']} (confidence {r['confidence']:.1%}, "
                     f"{r['latency_ms']:.1f} ms)")
        if "agreement" in sent:
            para(f"Models agree: {'yes' if sent['agreement'] else 'no'}")

    ru = report.get("roman_urdu")
    if ru:
        heading("Roman Urdu sentiment")
        para(f"{ru.get('label')} (confidence {ru.get('confidence', 0):.1%})")

    ents = report.get("entities")
    if ents:
        heading(f"Named entities ({len(ents)})")
        para("; ".join(f"{e['text']} [{e['label']}]" for e in ents[:80]))

    pos = report.get("pos_counts")
    if pos:
        heading("Part-of-speech counts")
        para(", ".join(f"{k}: {v}" for k, v in pos.items()))

    kws = report.get("keywords")
    if kws:
        heading("Keywords")
        para(", ".join(f"{k['keyword']} ({k['relevance']:.2f})" for k in kws))

    summ = report.get("summary")
    if summ:
        for key, label in (("extractive", "Extractive summary (TextRank)"),
                           ("abstractive", "Abstractive summary (DistilBART)")):
            if summ.get(key):
                heading(label)
                para(summ[key])

    tel = report.get("telemetry")
    if tel:
        heading("Telemetry")
        for r in tel:
            conf = "" if r.get("confidence") is None else f", confidence {r['confidence']:.1%}"
            para(f"{r['task']} / {r['model']}: {r['latency_ms']:.1f} ms{conf}")

    return bytes(pdf.output())
