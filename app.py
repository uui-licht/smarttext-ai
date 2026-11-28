"""SmartText AI - Streamlit entry point (Layer 1: presentation).

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src import exporter, ingestion, keywords, language_id, sentiment, summarizer, syntactic_ner
from src.telemetry import TelemetryLogger, timed

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="SmartText AI", page_icon="🧠", layout="wide",
                   initial_sidebar_state="collapsed")

import ui  # noqa: E402  (after set_page_config: ui sets the plotly template)

ui.inject()


# ---------------------------------------------------------------- cached models
@st.cache_resource(show_spinner="Loading spaCy en_core_web_sm ...")
def get_spacy():
    return syntactic_ner.load_spacy()


@st.cache_resource(show_spinner="Loading TF-IDF + LR model ...")
def get_classical_en():
    return sentiment.ClassicalEnglish()


@st.cache_resource(show_spinner="Loading Roman Urdu model ...")
def get_roman_urdu():
    return sentiment.RomanUrduClassifier()


@st.cache_resource(show_spinner="Loading the language detector ...")
def get_lang_detector():
    return language_id.LanguageDetector()


@st.cache_resource(show_spinner="Loading DistilBERT (first time downloads ~270 MB) ...")
def get_distilbert():
    return sentiment.DistilBertEnglish()


@st.cache_resource(show_spinner="Loading DistilBART (first time downloads ~1.2 GB) ...")
def get_distilbart():
    return summarizer.DistilBartSummarizer()


def load_results() -> dict:
    out = {}
    for p in sorted((ROOT / "results").glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return out


RESULTS = load_results()

# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("text", "")
ss.setdefault("telemetry", TelemetryLogger())
ss.setdefault("results", {})
tel: TelemetryLogger = ss["telemetry"]

SAMPLE_PATH = ROOT / "samples" / "sample_english.txt"
SAMPLE_RU = "Ye phone bohat acha hai, battery bhi zabardast chalti hai. Lekin delivery bohot late thi."
# Short demo inputs for the language detector (written for this app, not taken from a dataset).
LANG_SAMPLES = {
    "اردو": "پاکستان ایک خوبصورت ملک ہے۔ لاہور اپنے تاریخی باغات اور مزیدار کھانوں کے لیے مشہور ہے۔",
    "سنڌي": "سنڌ پاڪستان جو هڪ صوبو آهي. ڪراچي سنڌ جو سڀ کان وڏو شهر آهي ۽ هتي لکين ماڻهو رهن ٿا.",
    "Roman Urdu": SAMPLE_RU,
    "Mixed": "Kal ka match zabardast tha. پاکستان نے آخری اوور میں میچ جیت لیا۔ The crowd in Karachi went wild.",
}


def detect_language(txt: str) -> dict:
    det = get_lang_detector()
    whole = det.detect(txt)
    mix = det.detect_sentences(language_id.split_segments(txt))
    mix["named"] = {language_id.language_name(c): v for c, v in mix["shares"].items()}
    tel.log("Language ID", det.name, whole["latency_ms"], whole["confidence"])
    return {**whole, "mix": mix}


def lang_note(d: dict) -> str:
    if d["code"] == "en":
        return ""
    if d["code"] == language_id.ROMAN_URDU:
        return ("Roman Urdu detected. Use <b>Sentiment → Roman Urdu</b>; it is pre-filled with this text. "
                "spaCy, keywords and summaries are trained on English and will be unreliable here.")
    if d["code"] == language_id.UNDETERMINED:
        return "No letters found, so the language could not be detected."
    return (f"{html.escape(d['name'])} detected. Only language detection supports it: spaCy POS/NER, sentiment, "
            "keywords and summaries in this app are English models, so their output will not be meaningful.")

# ---------------------------------------------------------------- sidebar (settings)
with st.sidebar:
    ui.step("⚙", "Settings")
    use_transformers = st.toggle("Transformer models (DistilBERT / DistilBART)", value=True,
                                 help="Lazy loaded on first use and cached with st.cache_resource.")
    remove_stop = st.checkbox("Remove stop words in token table", value=False)
    top_n = st.slider("Top-N keywords", 5, 30, 10)
    ratio = st.slider("Summary length ratio", 0.1, 0.6, 0.3, 0.05)
    st.divider()
    if st.button("Clear telemetry log"):
        tel.clear()
    st.caption(f"Telemetry records this session: {len(tel.records)}")

# ---------------------------------------------------------------- header
ui.nav(["spaCy", "TF-IDF + LR", "DistilBERT", "DistilBART", "Roman Urdu", "fastText LID"])
ui.hero("Comparative NLP · runs offline on CPU",
        "Understand any text,<br><span class=\"hl\">two models</span> at a time.",
        "Paste text or upload a .txt or .pdf file. You get entities, grammar, sentiment, keywords and "
        "summaries, with a fast classical model and a transformer side by side, timed in milliseconds.")

tabs = st.tabs(["📥 Input", "🔤 POS & NER", "😊 Sentiment", "🔑 Keywords & Summary",
                "📊 Benchmarks", "📤 Export"])

# ---------------------------------------------------------------- 1. input
with tabs[0]:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.container(key="glass_input"):
            ui.step(1, "Add your text", f"max {ingestion.MAX_WORDS:,} words")
            ui.mini("Samples")
            with st.container(key="samples", horizontal=True):
                if st.button("English"):
                    ss["text_area"] = SAMPLE_PATH.read_text(encoding="utf-8")
                for lab, sample in LANG_SAMPLES.items():
                    if st.button(lab):
                        ss["text_area"] = sample
            raw = st.text_area("Paste text", height=250, key="text_area",
                               placeholder="Paste an article, a review, a report ...",
                               label_visibility="collapsed")
            ui.step(2, "Or upload a document")
            up = st.file_uploader("Upload .txt or .pdf", type=["txt", "pdf"], label_visibility="collapsed")
            ui.step(3, "Run the analysis")
            go_btn = st.button("Analyze ▶", type="primary", width="stretch")
    with right:
        with st.container(key="glass_status"):
            if go_btn:
                try:
                    if up is not None:
                        text = ingestion.load_input(filename=up.name, data=up.getvalue())
                    else:
                        text = ingestion.load_input(text=raw)
                    ss["text"] = text
                    ss["results"] = {}
                    try:
                        ss["results"]["language"] = detect_language(text)
                    except language_id.LanguageModelMissing as exc:
                        st.warning(str(exc))
                    st.success(f"Loaded and cleaned {ingestion.word_count(text):,} words. "
                               "Open the other tabs to see the analysis.")
                except ingestion.IngestionError as exc:
                    st.error(str(exc))
            if ss["text"]:
                ui.step("✓", "Cleaned input")
                c = st.columns(3)
                c[0].metric("Words", f"{ingestion.word_count(ss['text']):,}")
                c[1].metric("Characters", f"{len(ss['text']):,}")
                lang_now = ss["results"].get("language", {}).get("code", "en")
                n_sent = (len(summarizer.split_sentences(ss["text"])) if lang_now == "en"
                          else len(language_id.split_segments(ss["text"])))
                c[2].metric("Sentences", n_sent)
                if "language" in ss["results"]:
                    ui.step("🌐", "Detected language", "fastText lid.176 · 176 languages + Roman Urdu")
                    d = ss["results"]["language"]
                    ui.language_card(d, d["mix"], lang_note(d))
                with st.expander("Show cleaned text"):
                    st.write(ss["text"])
            else:
                ui.md('<div style="text-align:center;padding:42px 8px">'
                      '<div class="gauge" style="margin:0 auto 18px;--off:326.7"><svg viewBox="0 0 120 120">'
                      '<circle class="g-track" cx="60" cy="60" r="52"/></svg><div class="g-txt"><b>Aa</b></div></div>'
                      '<h3 style="margin:0 0 6px">Your analysis appears here</h3>'
                      '<p style="color:var(--faint);margin:0">Everything runs on this computer. Text is not stored.</p></div>')

text = ss["text"]
res = ss["results"]


LANG = res.get("language")
NOT_ENGLISH = bool(LANG) and LANG["code"] != "en"


def need_text(english_only: bool = True) -> bool:
    if not text:
        st.info("Add text in the Input tab and press **Analyze** first.")
        return False
    if english_only and NOT_ENGLISH:
        st.warning(f"The input was detected as **{LANG['name']}**. This tab uses English models, "
                   "so the results below will not be meaningful.")
    return True


# ---------------------------------------------------------------- 2. POS & NER
with tabs[1]:
    if need_text():
        nlp = get_spacy()
        if "spacy" not in res:
            out, ms = timed(syntactic_ner.analyze, text, nlp)
            tel.log("POS+NER", "spaCy en_core_web_sm", ms)
            res["spacy"] = out
            res["spacy_ms"] = ms
        out = res["spacy"]
        with st.container(key="glass_ner"):
            ui.step(1, "Named entities", f"{len(out['entities'])} found · {res['spacy_ms']:.0f} ms")
            all_labels = sorted(out["entity_counts"])
            default = [l for l in syntactic_ner.MAIN_ENTITIES if l in all_labels] or all_labels
            chosen = st.multiselect("Entity filter", all_labels, default=default)
            ents = syntactic_ner.filter_entities(out["entities"], chosen)
            ui.md(syntactic_ner.render_entities_html(text, ents))
            if out["entity_counts"]:
                c1, c2 = st.columns([1.3, 1])
                with c1:
                    df_e = pd.DataFrame({"label": list(out["entity_counts"]),
                                         "count": list(out["entity_counts"].values())})
                    fig = px.bar(df_e, x="label", y="count", color="label",
                                 color_discrete_map=syntactic_ner.ENTITY_COLORS, title="Entity distribution")
                    fig.update_layout(showlegend=False, height=320)
                    ui.chart(fig)
                with c2:
                    st.dataframe(pd.DataFrame(ents)[["text", "label"]] if ents else pd.DataFrame(),
                                 width="stretch", hide_index=True, height=320)
        with st.container(key="glass_pos"):
            ui.step(2, "Part-of-speech tags", f"{len(out['tokens']):,} tokens")
            pos_pick = st.multiselect("POS highlight filter", list(syntactic_ner.POS_COLORS),
                                      default=["NOUN", "VERB", "ADJ", "ADV", "PRON", "ADP", "CCONJ"])
            ui.md(syntactic_ner.render_pos_html(out["tokens"][:1500], pos_pick))
            if len(out["tokens"]) > 1500:
                st.caption("The highlight view shows the first 1,500 tokens. The table and chart use all tokens.")
            df_p = pd.DataFrame({"pos": list(out["pos_counts"]), "count": list(out["pos_counts"].values())})
            df_p["category"] = df_p["pos"].map(syntactic_ner.POS_LABELS)
            fig = px.bar(df_p, x="category", y="count", title="POS frequency")
            fig.update_traces(marker_color=ui.ACCENT)
            fig.update_layout(height=320)
            ui.chart(fig)
            df_t = pd.DataFrame(out["tokens"])
            if remove_stop:
                df_t = df_t[~df_t["is_stop"]]
            tok = ingestion.linguistic_preprocess(out["doc"], remove_stopwords=remove_stop)
            ui.mini(f"Token table · {len(tok):,} tokens after filtering")
            st.dataframe(df_t[["token", "lemma", "pos", "pos_label", "tag", "dep", "is_stop"]],
                         width="stretch", hide_index=True, height=300)

# ---------------------------------------------------------------- 3. sentiment
with tabs[2]:
    is_ru = bool(LANG) and LANG["code"] == language_id.ROMAN_URDU
    mode = st.radio("Language", ["English (dual pipeline)", "Roman Urdu"], horizontal=True,
                    index=1 if is_ru else 0, label_visibility="collapsed")
    if mode.startswith("English"):
        if need_text():
            try:
                classical = get_classical_en()
                bert = get_distilbert() if use_transformers else None
                if "sentiment" not in res or (bert and "transformer" not in res["sentiment"]):
                    r = sentiment.compare_english(text, classical, bert)
                    res["sentiment"] = r
                    for k in ("classical", "transformer"):
                        if k in r:
                            tel.log("Sentiment (EN)", r[k]["model"], r[k]["latency_ms"], r[k]["confidence"])
                r = res["sentiment"]
                cols = st.columns(2, gap="large")
                for n, (col, key, title) in enumerate(zip(cols, ("classical", "transformer"),
                                                          ("Classical baseline", "Transformer")), 1):
                    with col, st.container(key=f"glass_sent_{key}"):
                        ui.step(n, title)
                        if key in r:
                            m = r[key]
                            extra = {"Chunks": str(m["chunks"])} if "chunks" in m else None
                            ui.result_card(m["model"], m["label"], m["confidence"], m["probabilities"],
                                           m["latency_ms"], extra)
                        else:
                            st.info("Transformer models are turned off in the sidebar.")
                if "agreement" in r:
                    ui.agreement(r["agreement"])
                st.caption(f"Confidence below {sentiment.NEUTRAL_THRESHOLD:.0%} is reported as Neutral, "
                           "because both English models are binary.")
            except sentiment.ModelNotTrainedError as exc:
                st.error(str(exc))
    else:
        left, right = st.columns([1, 1], gap="large")
        with left, st.container(key="glass_ru_in"):
            ui.step(1, "Roman Urdu text")
            ru_text = st.text_area("Roman Urdu text", value=text if is_ru else SAMPLE_RU, height=150, label_visibility="collapsed")
            if st.button("Classify Roman Urdu", type="primary", width="stretch"):
                try:
                    model = get_roman_urdu()
                    rr, ms = timed(model.predict, ru_text)
                    rr["latency_ms"] = round(ms, 2)
                    rr["model"] = model.name
                    res["roman_urdu"] = rr
                    tel.log("Sentiment (Roman Urdu)", model.name, ms, rr["confidence"])
                except sentiment.ModelNotTrainedError as exc:
                    st.error(str(exc))
            st.caption("Character n-grams (1 to 3) handle spelling variants like acha / achha / accha.")
        with right, st.container(key="glass_ru_out"):
            ui.step(2, "Result")
            if "roman_urdu" in res:
                rr = res["roman_urdu"]
                ui.result_card(rr["model"], rr["label"], rr["confidence"], rr["probabilities"], rr["latency_ms"])
            else:
                st.caption("Press **Classify Roman Urdu**.")

# ---------------------------------------------------------------- 4. keywords & summary
with tabs[3]:
    if need_text():
        with st.container(key="glass_kw"):
            ui.step(1, "Keywords")
            method = st.radio("Method", ["YAKE", "TF-IDF"], horizontal=True, label_visibility="collapsed")
            kw_key = f"kw_{method}_{top_n}"
            if kw_key not in res:
                kws, ms = timed(keywords.extract_keywords, text, method.lower().replace("-", ""), top_n)
                tel.log("Keywords", method, ms)
                res[kw_key] = kws
            kws = res[kw_key]
            res["keywords"] = kws
            if kws:
                dfk = pd.DataFrame(kws)
                fig = px.bar(dfk.iloc[::-1], x="relevance", y="keyword", orientation="h",
                             title=f"Top {len(kws)} keywords ({method}, normalised relevance)")
                fig.update_traces(marker=dict(color=dfk.iloc[::-1]["relevance"],
                                              colorscale=ui.INK_SCALE))
                fig.update_layout(height=max(300, 34 * len(kws)))
                ui.chart(fig)
            else:
                st.write("No keywords found.")

        with st.container(key="glass_sum"):
            ui.step(2, "Summary", f"length ratio {ratio:.2f}")
            smode = st.radio("Summarization mode",
                             ["Extractive (TextRank)", "Abstractive (DistilBART)", "Compare both"],
                             horizontal=True, label_visibility="collapsed")
            summ = res.setdefault("summary", {})
            if smode != "Abstractive (DistilBART)":
                out, ms = timed(summarizer.textrank_summary, text, ratio)
                tel.log("Summary", "TextRank", ms)
                summ["extractive"] = out["summary"]
                summ["extractive_ms"] = round(ms, 2)
            if smode != "Extractive (TextRank)":
                if not use_transformers:
                    st.info("Turn on transformer models in the sidebar to use DistilBART.")
                elif st.button("Generate abstractive summary", type="primary"):
                    bart = get_distilbart()
                    with st.spinner("DistilBART is summarizing on the CPU ..."):
                        out, ms = timed(bart.summarize, text, ratio)
                    tel.log("Summary", "DistilBART", ms)
                    summ["abstractive"] = out["summary"]
                    summ["abstractive_ms"] = round(ms, 2)
            shown = []
            if smode != "Abstractive (DistilBART)":
                shown.append(("Extractive · TextRank", "extractive"))
            if smode != "Extractive (TextRank)":
                shown.append(("Abstractive · DistilBART", "abstractive"))
            cols = st.columns(len(shown), gap="medium")
            for col, (title, key) in zip(cols, shown):
                with col:
                    if summ.get(key):
                        body = (f"<p>{html.escape(summ[key])}</p><div class='kpis'>"
                                f"<span class='kpi'>Latency <b>{summ[key + '_ms']:.1f} ms</b></span>"
                                f"<span class='kpi'>Compression <b>{summarizer.compression_ratio(text, summ[key]):.2f}</b></span></div>")
                    else:
                        body = "<p style='color:var(--faint)'>Press <b>Generate abstractive summary</b>.</p>"
                    ui.block(title, body)

# ---------------------------------------------------------------- 5. benchmarks
with tabs[4]:
    with st.container(key="glass_live"):
        ui.step(1, "Live latency", "this session")
        rows = tel.to_rows()
        if rows:
            df = pd.DataFrame(rows)
            df["run"] = df["task"] + " · " + df["model"]
            fig = px.bar(df.groupby("run", as_index=False)["latency_ms"].mean(), x="latency_ms", y="run",
                         orientation="h", log_x=True, title="Mean latency per model (ms, log scale)")
            fig.update_traces(marker_color=ui.ACCENT)
            ui.chart(fig)
            st.dataframe(df[["task", "model", "latency_ms", "confidence"]], hide_index=True, width="stretch")
        else:
            st.info("Run some analyses to fill the telemetry log.")

    with st.container(key="glass_offline"):
        ui.step(2, "Offline evaluation", "held-out test sets, measured on this CPU")
        if not RESULTS:
            st.info("No results yet. Run the scripts in notebooks/ (see the README).")
        if "sentiment_benchmark" in RESULTS:
            rows = []
            for ds, r in RESULTS["sentiment_benchmark"]["results"].items():
                for m in ("classical", "distilbert"):
                    rows.append({"dataset": ds, "model": m, "accuracy": r[m]["accuracy"],
                                 "macro_F1": r[m]["f1_macro"], "mean_latency_ms": r[m]["latency"]["mean_ms"]})
            dfb = pd.DataFrame(rows)
            ui.mini("English sentiment · classical vs DistilBERT")
            st.dataframe(dfb, hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            with c1:
                ui.chart(px.bar(dfb, x="dataset", y="accuracy", color="model", barmode="group",
                                range_y=[0, 1], title="Accuracy"))
            with c2:
                ui.chart(px.bar(dfb, x="dataset", y="mean_latency_ms", color="model", barmode="group",
                                log_y=True, title="Mean latency (ms, log)"))
        if "roman_urdu" in RESULTS:
            ui.mini("Roman Urdu sentiment · held-out 20% test")
            m = RESULTS["roman_urdu"]["models"]
            c1, c2 = st.columns([1, 1])
            with c1:
                st.dataframe(pd.DataFrame([{"model": k, "accuracy": v["test"]["accuracy"],
                                            "weighted_F1": v["test"]["f1_weighted"],
                                            "macro_F1": v["test"]["f1_macro"]} for k, v in m.items()]),
                             hide_index=True, width="stretch")
            with c2:
                cm = m["char_ngram_1_3"]["test"]["confusion_matrix"]
                fig = px.imshow(cm["matrix"], x=cm["rows_true_cols_pred"], y=cm["rows_true_cols_pred"],
                                text_auto=True, labels=dict(x="Predicted", y="True"),
                                color_continuous_scale=ui.INK_SCALE,
                                title="Confusion matrix (char n-gram model)")
                ui.chart(fig)
        if "summarization" in RESULTS:
            ui.mini("Summarization · CNN/DailyMail validation subset")
            sysr = RESULTS["summarization"]["systems"]
            st.dataframe(pd.DataFrame([{"system": k, "ROUGE-1": v["rouge"]["rouge1"]["f1"],
                                        "ROUGE-2": v["rouge"]["rouge2"]["f1"], "ROUGE-L": v["rouge"]["rougeL"]["f1"],
                                        "compression": v["compression_ratio_mean"],
                                        "mean_latency_ms": v.get("latency", {}).get("mean_ms")}
                                       for k, v in sysr.items()]), hide_index=True, width="stretch")
        if "pos_ner" in RESULTS:
            r = RESULTS["pos_ner"]
            ui.mini("spaCy · POS (UD EWT) and NER (CoNLL-2003)")
            st.dataframe(pd.DataFrame([
                {"task": "POS (UPOS)", "precision": r["pos"]["macro_precision"], "recall": r["pos"]["macro_recall"],
                 "macro_F1": r["pos"]["macro_f1"], "accuracy": r["pos"]["accuracy"]},
                {"task": "NER (4 CoNLL types)", "precision": r["ner"]["macro"]["precision"],
                 "recall": r["ner"]["macro"]["recall"], "macro_F1": r["ner"]["macro"]["f1"], "accuracy": None},
            ]), hide_index=True, width="stretch")
        if "lang_id" in RESULTS:
            r = RESULTS["lang_id"]
            ui.mini(f"Language ID · SIB-200 test, {r['languages_scored']} languages, "
                    f"{r['sentences_scored']:,} sentences")
            st.dataframe(pd.DataFrame([{"system": r["systems"][k], **v} for k, v in r["overall"].items()]),
                         hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame([{"language": language_id.language_name(v["expected"]), "SIB config": k,
                                        "fastText alone": v["accuracy_fasttext"],
                                        "+ Roman Urdu layer": v["accuracy_no_letter_rule"],
                                        "full detector": v["accuracy_full"],
                                        "first 4 words (no rule)": v["accuracy_first_4_words_no_letter_rule"],
                                        "first 4 words (full)": v["accuracy_first_4_words_full"]}
                                       for k, v in r["focus_languages"].items()]),
                         hide_index=True, width="stretch")
            ru = r["roman_urdu_heldout"]
            st.caption(f"Roman Urdu held-out sentences (n={ru['n']:,}): {ru['accuracy_full']:.1%} detected as "
                       f"Roman Urdu. fastText alone calls them: "
                       + ", ".join(f"{language_id.language_name(c)} {n}" for c, n in
                                   list(ru["fasttext_alone_top_predictions"].items())[:4]) + ".")
        if "keywords" in RESULTS:
            ui.mini("Keywords · Inspec test")
            st.dataframe(pd.DataFrame([{"method": k, **v} for k, v in RESULTS["keywords"]["results"].items()]),
                         hide_index=True, width="stretch")

# ---------------------------------------------------------------- 6. export
with tabs[5]:
    if need_text(english_only=False):
        with st.container(key="glass_export"):
            ui.step(1, "Download the report", "includes whatever has been analysed so far")
            sp = res.get("spacy")
            report = exporter.build_report(
                text,
                entities=[{"text": e["text"], "label": e["label"]} for e in sp["entities"]] if sp else None,
                pos_counts=sp["pos_counts"] if sp else None,
                language={k: v for k, v in LANG.items() if k != "mix"} | {
                    "sentence_shares": LANG["mix"]["shares"]} if LANG else None,
                sentiment=res.get("sentiment"),
                roman_urdu=res.get("roman_urdu"),
                keywords=res.get("keywords"),
                summary={k: v for k, v in res.get("summary", {}).items() if not k.endswith("_ms")} or None,
                telemetry=tel.to_rows() or None,
            )
            c = st.columns(3)
            c[0].download_button("⬇ JSON", exporter.to_json(report), "smarttext_report.json",
                                 "application/json", width="stretch")
            c[1].download_button("⬇ CSV", exporter.to_csv(report), "smarttext_report.csv", "text/csv",
                                 width="stretch")
            c[2].download_button("⬇ PDF", exporter.to_pdf(report), "smarttext_report.pdf", "application/pdf",
                                 type="primary", width="stretch")
            with st.expander("Preview JSON"):
                st.json(report)

# ---------------------------------------------------------------- facts + footer (real measured numbers)
facts = []
if "english_classical" in RESULTS:
    facts.append((f"{RESULTS['english_classical']['imdb_test']['accuracy']:.1%}",
                  "IMDB test accuracy, TF-IDF + LR"))
if "sentiment_benchmark" in RESULTS:
    b = RESULTS["sentiment_benchmark"]
    facts.append((f"{b['results']['sst2_validation']['distilbert']['accuracy']:.1%}",
                  "SST-2 accuracy, DistilBERT"))
    facts.append((f"{b['nfr01_500_word_document_10_runs']['classical']['mean_ms']:.1f} ms",
                  "classical sentiment, 500 words on CPU"))
ui.facts(facts)
ui.footer("SmartText AI · spaCy, scikit-learn, YAKE, DistilBERT and DistilBART · 100% open source, PKR 0")
