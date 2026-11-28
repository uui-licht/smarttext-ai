"""Presentation helpers for SmartText AI's "Ink & Highlighter" theme (Streamlit)."""
from __future__ import annotations

import html
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

HERE = Path(__file__).resolve().parent

# highlighter yellow + indigo ink; chart series start with indigo so the
# yellow stays reserved for what a chart is about
ACCENT, ACCENT_2 = "#facc15", "#818cf8"
INK_SCALE = [[0, "#10173a"], [0.5, "#6366f1"], [1, "#facc15"]]
LABEL_COLORS = {"Positive": "#34d399", "Negative": "#fb7185", "Neutral": "#94a3b8"}
COLORWAY = ["#818cf8", "#facc15", "#38bdf8", "#c084fc", "#34d399", "#fb7185", "#a5b4fc", "#f59e0b"]

pio.templates["smarttext"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=COLORWAY,
    font=dict(family="Inter, system-ui, sans-serif", color="#eef0fb", size=13),
    title=dict(font=dict(family="Fraunces, Georgia, serif", size=16, color="#eef0fb"), x=0.01),
    xaxis=dict(gridcolor="rgba(165,180,252,.08)", zerolinecolor="rgba(165,180,252,.16)", linecolor="rgba(165,180,252,.16)"),
    yaxis=dict(gridcolor="rgba(165,180,252,.08)", zerolinecolor="rgba(165,180,252,.16)", linecolor="rgba(165,180,252,.16)"),
    legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(l=10, r=10, t=48, b=10),
    hoverlabel=dict(bgcolor="#10173a", bordercolor="#facc15", font=dict(family="Inter", color="#eef0fb")),
))
pio.templates.default = "plotly_dark+smarttext"

# a page of text with one line highlighted
LOGO = ('<svg viewBox="0 0 32 32" aria-hidden="true">'
        '<rect x="4" y="3" width="24" height="26" rx="5" fill="#eef0fb"/>'
        '<rect x="7.5" y="13.6" width="17" height="5.4" rx="1.6" fill="#facc15" transform="skewX(-8)"/>'
        '<path d="M9 9.5h14M9 16.3h12M9 23h8" stroke="#10173a" stroke-width="2.2" stroke-linecap="round"/></svg>')


def md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject() -> None:
    """Theme CSS on every run; the effects script is installed once per page."""
    # read on every run so CSS edits show up without restarting the server
    md(f"<style>{(HERE / 'theme.css').read_text(encoding='utf-8')}</style>")
    import streamlit.components.v1 as components

    with st.container(key="fxhost"):
        components.html(f"<script>{(HERE / 'fx.js').read_text(encoding='utf-8')}</script>", height=0)


def nav(pills: list[str]) -> None:
    chips = "".join(f'<span class="st-pill">{html.escape(p)}</span>' for p in pills)
    md(f'<div class="st-nav"><div class="st-brand">{LOGO}<span class="st-brand-txt"><b>SmartText AI</b>'
       f'<span class="ur-font">متن کا ذہین تجزیہ</span></span></div><div class="st-nav-pills">{chips}</div></div>')


def hero(eyebrow: str, title: str, lede: str) -> None:
    md(f'<section class="st-hero"><p class="eyebrow"><span class="pulse"></span>{html.escape(eyebrow)}</p>'
       f'<h1>{title}</h1><p class="lede">{html.escape(lede)}</p></section>')


def step(n: int | str, title: str, note: str = "") -> None:
    extra = f"<small>{html.escape(note)}</small>" if note else ""
    md(f'<div class="step"><span class="num">{n}</span><h2>{html.escape(title)}</h2>{extra}</div>')


def mini(text: str) -> None:
    md(f'<p class="mini">{html.escape(text)}</p>')


def chart(fig, **kw) -> None:
    """Plotly chart with the glass template (Streamlit's own theme would override it)."""
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False}, **kw)


def _bars(probs: dict[str, float]) -> str:
    rows = []
    for lab, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        rows.append(f'<div class="bar"><div class="bar-top"><b>{html.escape(lab)}</b><span>{p:.1%}</span></div>'
                    f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%"></div></div></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def result_card(model: str, label: str, confidence: float, probs: dict[str, float],
                latency_ms: float | None = None, extra_kpis: dict[str, str] | None = None) -> None:
    """Ring gauge + label badge + probability bars."""
    color = LABEL_COLORS.get(label, ACCENT)
    off = 326.7 * (1 - max(0.0, min(1.0, confidence)))
    kpis = {}
    if latency_ms is not None:
        kpis["Latency"] = f"{latency_ms:.1f} ms"
    kpis.update(extra_kpis or {})
    kpi_html = "".join(f'<span class="kpi">{html.escape(k)} <b>{html.escape(v)}</b></span>' for k, v in kpis.items())
    md(f'<div class="rcard"><div class="rhead"><div class="gauge" style="--gc:{color};--off:{off:.1f}">'
       f'<svg viewBox="0 0 120 120"><circle class="g-track" cx="60" cy="60" r="52"/><circle class="g-val" cx="60" cy="60" r="52"/></svg>'
       f'<div class="g-txt"><b>{confidence * 100:.0f}</b><span>%</span><small>sure</small></div></div>'
       f'<div class="rtitles"><div class="badges"><span class="badge" style="--bc:{color}">{html.escape(label)}</span></div>'
       f'<h3>{html.escape(label)}</h3><p>{html.escape(model)}</p></div></div>'
       f'<div class="block"><h4>Class probabilities</h4>{_bars(probs)}</div>'
       f'<div class="kpis">{kpi_html}</div></div>')


def agreement(agree: bool) -> None:
    c = "var(--ok)" if agree else "var(--warn)"
    text = "Both models agree." if agree else "The models disagree. Check the confidence before trusting either."
    md(f'<div class="agree" style="--c:{c}">{text}</div>')


def block(title: str, body_html: str) -> None:
    md(f'<div class="block"><h4>{html.escape(title)}</h4>{body_html}</div>')


def facts(items: list[tuple[str, str]]) -> None:
    if items:
        md('<section class="facts">' + "".join(
            f'<div class="fact"><b>{html.escape(v)}</b><span>{html.escape(t)}</span></div>' for v, t in items) + "</section>")


def language_card(d: dict, mix: dict | None = None, note: str = "") -> None:
    """Detected language: code tile, English + native name, top guesses, sentence mix."""
    code = d["code"]
    tile = "RU" if code == "ur-Latn" else code.split("-")[0].upper()[:3]
    native = d.get("native") or ""
    native_cls = "naskh" if code == "sd" or code not in ("ur", "pnb") else "ur-font"
    native_html = (f'<span class="{native_cls}" dir="auto">{html.escape(native)}</span>'
                   if native and native != d["name"] else "")
    scripts = [k for k, v in (d.get("scripts") or {}).items() if v >= 0.15] or [d["script"]]
    sub = f"{' + '.join(scripts)} script · {d['method']}"
    head = (f'<div class="lang"><div class="lang-code">{html.escape(tile)}</div><div class="lang-name">'
            f'<b>{html.escape(d["name"])}</b>{native_html}<small>{html.escape(sub)}</small></div></div>')
    probs = {t["name"]: t["prob"] for t in d.get("top", []) if t["prob"] is not None}
    conf = "letter rule" if d["confidence"] is None else f"{d['confidence']:.0%}"
    kpis = {"Confidence": conf, "Latency": f"{d['latency_ms']:.1f} ms"}
    if d.get("roman_urdu_prob") is not None:
        kpis["Roman Urdu layer"] = f"{d['roman_urdu_prob']:.0%}"
    kpi_html = "".join(f'<span class="kpi">{html.escape(k)} <b>{html.escape(v)}</b></span>' for k, v in kpis.items())
    body = head + (f'<div class="block"><h4>fastText top guesses</h4>{_bars(probs)}</div>' if probs else "")
    if mix and len(mix.get("named", {})) > 1:
        segs = "".join(f'<i style="--c:{COLORWAY[i % len(COLORWAY)]};width:{share * 100:.1f}%"></i>'
                       for i, share in enumerate(mix["named"].values()))
        legend = "".join(f'<span style="--c:{COLORWAY[i % len(COLORWAY)]}">{html.escape(n)} <b>{share:.0%}</b></span>'
                         for i, (n, share) in enumerate(mix["named"].items()))
        body += (f'<div class="block"><h4>Language mix · by sentence</h4><div class="mix">{segs}</div>'
                 f'<div class="mix-legend">{legend}</div></div>')
    body += f'<div class="kpis">{kpi_html}</div>'
    if note:
        body += f'<div class="lang-note">{note}</div>'
    md(body)


def footer(text: str) -> None:
    md(f'<div class="st-foot">{html.escape(text)}</div>')
