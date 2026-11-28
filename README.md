# SmartText AI

A comparative NLP and text analytics platform built as a 5th-semester Computer Science group project.
Everything is free and open source and runs on a CPU. It uses no paid APIs.

![SmartText AI home screen](report/screenshots/01_home.jpg)

**Highlights**

* Every task runs a fast classical model and a transformer side by side, with confidence and latency in milliseconds.
* Detects 176 languages plus Roman Urdu. A letter rule lifts Sindhi from 81% to 100% and Pashto from 88% to 99.5% on SIB-200.
* Every number in this README was measured on a laptop CPU on public test sets (see [Results](#results)).

**Team**

| Member | Module area |
|---|---|
| Ali Usama | Input, interface and export |
| Musawir Sadique | Sentiment analysis |
| Muhammad Shahzeb | Syntax, entities and summaries |
| Salar Ahmed | Language detection, keywords and testing |

The full project report is in [`report/SmartText_AI_Project_Report.pdf`](report/SmartText_AI_Project_Report.pdf).

| Sentiment, side by side | Language mix in one text |
|---|---|
| ![Sentiment tab](report/screenshots/04_sentiment.jpg) | ![Language mix](report/screenshots/07_language_mix.jpg) |

| Module | Classical / statistical | Transformer (lazy loaded, cached) |
|---|---|---|
| POS + NER | spaCy `en_core_web_sm` | - |
| English sentiment | TF-IDF (1-2 grams) + Logistic Regression | `distilbert-base-uncased-finetuned-sst-2-english` |
| Roman Urdu sentiment | char n-gram (1,3) TF-IDF + Logistic Regression | - |
| Keywords | YAKE, TF-IDF | - |
| Summarization | TextRank (TF-IDF + PageRank) | `sshleifer/distilbart-cnn-12-6` |
| Language detection | fastText `lid.176` + Roman Urdu char (1-4)-gram LR + Sindhi/Pashto letter rule | - |

## Quick start (Windows, PowerShell)

The trained models are included in `models/`, so no training is needed to run the app.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

Open http://localhost:8501 and press a sample button (English, اردو, سنڌي, Roman Urdu or Mixed), then **Analyze**. The first time the Sentiment or Summary tab uses a transformer, it downloads DistilBERT (~270 MB) or DistilBART (~1.2 GB) from Hugging Face once; after that everything runs offline. Python 3.10 or 3.11 is recommended (3.14 may not have wheels for spaCy or torch yet).

Run the tests:

```powershell
.venv\Scripts\python -m pytest            # 39 fast tests
$env:RUN_SLOW="1"; .venv\Scripts\python -m pytest   # also loads DistilBERT / DistilBART
```

## Layout

```
smarttext-ai/
├── app.py              # Streamlit UI (6 tabs: Input, POS & NER, Sentiment, Keywords & Summary, Benchmarks, Export)
├── ui/                 # "Ink & Highlighter" theme: theme.css, fx.js effects, HTML helpers
├── src/
│   ├── ingestion.py    # .txt/.pdf reading (pdfplumber), regex cleaning, 10,000-word limit
│   ├── syntactic_ner.py# spaCy POS + NER, colour-coded HTML badges, filters
│   ├── sentiment.py    # TF-IDF+LR vs DistilBERT, Roman Urdu classifier
│   ├── summarizer.py   # TextRank vs DistilBART
│   ├── keywords.py     # YAKE / TF-IDF
│   ├── language_id.py  # fastText + Roman Urdu layer + Sindhi/Pashto letter rule, sentence mix
│   ├── telemetry.py    # perf_counter latency + confidence logger
│   └── exporter.py     # JSON / CSV / PDF (fpdf2)
├── models/             # trained models (.joblib) and fastText lid.176.ftz
├── notebooks/          # training + evaluation scripts
├── results/            # JSON metrics and logs written by the scripts (real measured numbers)
├── samples/            # sample input text (.txt and .pdf)
├── report/             # project report (PDF) and screenshots
├── tests/              # pytest
├── requirements.txt
└── .streamlit/config.toml
```

## Train and evaluate

Each script writes a JSON file to `results/`. The datasets download automatically from Hugging Face or UCI.

```powershell
.venv\Scripts\python notebooks\train_english.py            # IMDB -> models/english_tfidf_lr.joblib
.venv\Scripts\python notebooks\train_roman_urdu.py         # UCI Roman Urdu -> models/roman_urdu_char_tfidf_lr.joblib
.venv\Scripts\python notebooks\eval_sentiment_benchmark.py # classical vs DistilBERT (SST-2 val + 1,000 IMDB test)
.venv\Scripts\python notebooks\eval_summarization.py       # ROUGE on 100 CNN/DailyMail validation articles
.venv\Scripts\python notebooks\eval_ner_pos.py             # UD EWT POS + CoNLL-2003 NER
.venv\Scripts\python notebooks\eval_keywords.py            # Inspec P@5 / R@5
curl.exe -L -o models\lid.176.ftz https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz
.venv\Scripts\python notebooks	rain_lang_id.py           # Roman Urdu layer -> models/roman_urdu_lid.joblib
.venv\Scripts\python notebooks\eval_lang_id.py            # SIB-200 language ID (126 languages)
```

## UI

The interface has its own design, "Ink & Highlighter", built around the topic of reading and marking text. It runs on top of Streamlit, so `@st.cache_resource` and the tabbed layout from the spec still apply.

* `ui/theme.css` has the palette and styling: a dark ink-navy page with faint ruled notebook lines and a red margin, highlighter yellow (`#facc15`) for the selected tab, primary buttons and key words, indigo ink (`#818cf8`) as the second colour, the Fraunces serif for headings, Inter for body text and JetBrains Mono for tokens, labels and numbers.
* `ui/fx.js` draws the ink-wash background with large faint quotation marks, a blinking text caret that follows the pointer, a soft highlight on the panel under the cursor, and a trail of Latin and Urdu letters. All motion stops when the system asks for reduced motion.
* `ui/__init__.py` has helpers for the nav bar, the hero (with a highlighter swipe), numbered steps, ring-gauge result cards with probability bars, the language card, the facts row (filled from `results/*.json`) and the Plotly template.
* The base colours are in `.streamlit/config.toml`. The CSS and JS are read again on every rerun, so style edits show up after a page refresh.

## Results

All numbers below were measured on this machine (Intel64 Family 6 Model 142 Stepping 10, GenuineIntel, 8 logical CPUs, no GPU, Python 3.11.0rc2, Windows-10-10.0.26300-SP0) and come from the JSON files in `results/`. Latency is wall-clock time per document (batch size 1) with `time.perf_counter()` after one warm-up call.

### English sentiment: classical model training (IMDB)

* TF-IDF (1-2 grams, 200,000 features) + Logistic Regression. C=8.0 was chosen on a 10% validation split (macro-F1 by C: {'0.5': 0.8916, '1.0': 0.898, '2.0': 0.9036, '4.0': 0.9044, '8.0': 0.9052}). Training took 45.23 s.
* **IMDB test (25,000 reviews):** accuracy 0.906, macro precision 0.906, recall 0.906, F1 0.906. Confusion matrix [rows true Neg/Pos, cols predicted]: [[11318, 1182], [1168, 11332]].
* SST-2 validation (872 sentences, cross-domain): accuracy 0.7878, macro F1 0.7869.

### English sentiment: classical vs DistilBERT (same examples)

| Test set | Model | Accuracy | Macro F1 | Mean latency (ms) | Median | p95 |
|---|---|---|---|---|---|---|
| sst2_validation (avg 19.5 words) | TF-IDF + LR | 0.7878 | 0.7869 | 2.59 | 2.443 | 3.437 |
| sst2_validation (avg 19.5 words) | DistilBERT SST-2 | 0.9106 | 0.9104 | 60.683 | 57.586 | 98.447 |
| imdb_test_random_1000 (avg 229.9 words) | TF-IDF + LR | 0.919 | 0.919 | 3.738 | 3.272 | 6.162 |
| imdb_test_random_1000 (avg 229.9 words) | DistilBERT SST-2 | 0.887 | 0.887 | 522.703 | 358.768 | 1402.624 |

* Agreement between the two models: SST-2 0.7947, IMDB 0.896.
* Model load time: classical 8.342 s, DistilBERT 17.506 s (from the local cache).
* **NFR-01, 500-word document (10 runs):** TF-IDF+LR 4.521 ms, DistilBERT 1095.081 ms. Both are within the limits (1.5 s classical, 4.0 s transformer).
* Caveat: DistilBERT was fine-tuned on SST-2 train, so SST-2 validation is in-domain for it. IMDB is in-domain for the classical model.

### Roman Urdu sentiment (UCI Roman Urdu Data Set)

* 20,229 raw rows. After cleaning: 20,068 (empty sentences removed), then 19,427 after removing duplicates. Class counts: {'Neutral': 8375, 'Positive': 5820, 'Negative': 5232}. Stratified 80/20 split: 15,541 train / 3,886 test (seed 42). C was chosen by 5-fold CV on the training set only.

| Model | best C | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|---|
| char_ngram_1_3 | 2 | 0.6426 | 0.6395 | 0.629 |
| word_ngram_1_2_baseline | 4 | 0.6462 | 0.6462 | 0.6407 |

* Char n-gram model confusion matrix (rows true, cols predicted, order ['Negative', 'Neutral', 'Positive']): [[553, 350, 144], [208, 1244, 223], [148, 316, 700]].
* Per-class F1 (char model): Negative 0.5654, Neutral 0.694, Positive 0.6275.
* Single-sentence latency: mean 2.661 ms.
* Spelling variants, P(Positive): 'acha' 0.9702, 'achha' 0.8413, 'accha' 0.3924, 'bohat acha' 0.9809, 'boht acha' 0.9602.
* Finding: on this dataset the char (1,3) model did **not** beat the word (1,2) baseline (accuracy 0.6426 vs 0.6462, weighted F1 0.6395 vs 0.6462). The app uses the char model because the spec requires it, and it handles unseen spellings better ('achha' scores 0.84 Positive). 'accha' is still classed as Neutral.

### Summarization (abisee/cnn_dailymail 3.0.0 validation, 100 random articles (seed 42))

Articles average 649.0 words and reference highlights 55.4 words. ROUGE F1 uses rouge-score with the Porter stemmer.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | Compression | Mean latency (ms) |
|---|---|---|---|---|---|---|
| lead3 | 0.4069 | 0.1809 | 0.2555 | 0.3682 | 0.1475 | - |
| textrank_3_sentences | 0.3565 | 0.138 | 0.226 | 0.3213 | 0.153 | 30.27 |
| distilbart_cnn_12_6 | 0.4466 | 0.204 | 0.3021 | 0.41 | 0.1341 | 18203.148 |

* DistilBART load time: 37.09 s. Generation used 4 beams, 56-142 tokens and input truncated to 1,024 tokens.
* **NFR-01 is not met by DistilBART on this CPU.** Abstractive summarization of a ~650-word article took 18.2 s on average, against the 4.0 s target. TextRank takes about 12 ms (median).

### POS tagging and NER (spaCy en_core_web_sm 3.8.0)

* **POS, UD English-EWT test (25,094 tokens, gold tokenization):** UPOS accuracy 0.9283, macro precision 0.8548, recall 0.8395, F1 0.8448.
* **NER, CoNLL-2003 test (3,453 sentences, OntoNotes labels mapped to CoNLL):** micro P/R/F1 0.6559/0.545/0.5953, macro F1 0.5923. Per type F1: PER 0.6456, ORG 0.3601, LOC 0.7492, MISC 0.6144.

### Keyword extraction (Inspec test, 496 abstracts with gold keyphrases)

| Method | P@5 | R@5 | F1@5 |
|---|---|---|---|
| yake | 0.2004 | 0.1876 | 0.1778 |
| tfidf | 0.069 | 0.072 | 0.0639 |

Matching is exact after lower-casing and Porter stemming. TF-IDF is fitted on each abstract's own sentences, as in the app, so it has no corpus-level IDF. That explains its low score.

### Language detection (SIB-200 test, 204 sentences per language)

`src/language_id.py`: fastText `lid.176` (176 languages), a Roman Urdu layer (char (1-4)-gram TF-IDF + LR, used when the text is mostly Latin letters) and a letter rule that overrides Arabic-script neighbours when Sindhi-only or Pashto-only letters appear.

| Language | fastText alone | Full detector | First 4 words, no rule | First 4 words, full |
|---|---|---|---|---|
| Sindhi | 0.8137 | 1.0 | 0.4314 | 0.9069 |
| Pashto | 0.8824 | 0.9951 | 0.7206 | 0.8578 |
| Urdu | 0.9804 | 0.9804 | 0.6765 | 0.6765 |
| English | 1.0 | 1.0 | 0.8971 | 0.8971 |
| Persian, Arabic, Hindi, Punjabi (Gurmukhi), Bengali, Uyghur | 1.0 | 1.0 | 0.951 to 1.0 | same |

* All 126 SIB-200 languages lid.176 covers (25,704 sentences): fastText 0.8342, full detector 0.8363; languages at 95% or better: 83 vs 85. The letter rule changed only Sindhi and Pashto. Re-checked on SIB-200 *train* sentences (unused elsewhere): Sindhi 0.8431 to 1.0, Pashto 0.8873 to 0.9971, no other Arabic-script language changed.
* Roman Urdu layer (v3, `results/lang_id_roman_urdu_layer.json`): Roman Urdu F1 0.9774 on 3,879 held-out sentences; English news called Roman Urdu 1.14% (5,000 random CNN/DM test sentences) and 1.24% (647 that name South Asian people/places). v1 without news negatives: 4.04% / 7.11%. A v4 that also dropped capitalised first words measured worse (1.88% / 2.01%) and was reverted.
* Full detector on held-out Roman Urdu: 0.9662 detected as Roman Urdu (fastText alone calls 1,903 of the 3,879 English). Median latency 2.807 ms per sentence.

## Design notes and limitations

* **Neutral class (English).** IMDB and SST-2 are binary datasets, so both English models are binary. The app reports
  *Neutral* when the top-class probability is below 0.60 (`NEUTRAL_THRESHOLD` in `src/sentiment.py`).
  The test-set metrics are binary and do not use this threshold.
* **Roman Urdu data.** The spec names the Kaggle copy of the Roman Urdu dataset. Kaggle needs a login, so the
  same public corpus is downloaded from the UCI ML Repository instead (Roman Urdu Data Set, id 458; Sharf & Rahman, 2018).
  The cleaning steps are listed in `results/roman_urdu.json`: empty rows were dropped, one misspelt label was fixed,
  and duplicate sentences were removed so no sentence appears in both train and test.
* **Long input.** DistilBERT reads 512 tokens, so text is split into 300-word chunks and the probabilities are
  averaged, weighted by length. DistilBART reads 1,024 tokens, so long text is summarized chunk by chunk.
* **NER benchmark mapping.** spaCy predicts OntoNotes labels. These were mapped to the four CoNLL types for scoring,
  so the NER numbers measure transfer, not a model trained on CoNLL.
* Scanned or image-only PDFs are reported to the user, because OCR is out of scope.
* **Language detection.** Roman Hindi is labelled Roman Urdu (the two are written almost the same way). A sentence that opens with a Pakistani place name can still be called Roman Urdu. Analysis other than language detection and Roman Urdu sentiment is English only; the app warns when the input is another language.

## License

Code released under the MIT License (see `LICENSE`). Datasets and pretrained models keep their own licenses (see the References section of the report).
