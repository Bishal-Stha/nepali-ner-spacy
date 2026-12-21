# nepali-ner-spacy

Nepali Named-Entity Recognition (`PER`, `LOC`, `ORG`) built on a validated BIO dataset, a rule/gazetteer baseline, a trained feature-based sequence tagger with BIO-constrained Viterbi decoding, strict span-exact entity evaluation, and a FastAPI HTML highlighter demo.

**Live Demo:** [https://nepali-ner-spacy.vercel.app](https://nepali-ner-spacy.vercel.app) (`GET /`, `GET /health`, `POST /extract`)

## Architecture & Repository Layout

- **Dataset & Guidelines**
  - `data/guidelines.txt` — versioned annotation guidelines (v1.0.0) covering entity definitions, Devanagari boundary rules (municipalities, honorifics, postpositions), nested-name policy, and 10 worked examples.
  - `data/nepali_ner_bio.txt` — 200 self-authored Devanagari sentences (2,213 tokens, 322 entity spans: 64 `PER`, 137 `LOC`, 121 `ORG`) across news, sports, education, tech, travel, and governance.
  - `data/nepali_ner.jsonl` — spaCy-compatible JSONL export with character offsets.
  - `data/split_indices.json` — deterministic domain-stratified 70/15/15 split (`seed=42`: `train=139`, `dev=30`, `test=31`).
  - `data/dataset_card.json` — exact dataset and split statistics.
- **Evaluation & Baseline**
  - `src/metrics.py` — strict span-exact entity-level Precision, Recall, and F1 per type (`PER`, `LOC`, `ORG`) plus micro/macro overall and a mutually exclusive error taxonomy (`boundary_error`, `type_confusion`, `missed_entity`, `spurious_entity`).
  - `src/gazetteer.py` — rule and gazetteer baseline using curated Nepal locations, organization head suffixes, honorific triggers, and common surnames.
- **Models & spaCy Compatibility**
  - `src/tagger.py` — feature-based BIO sequence tagger (`DictVectorizer` + `LogisticRegression`, ±2 context window, Devanagari prefixes/suffixes, word shape, honorific/postposition/gazetteer cues, and BIO-constrained Viterbi decoding).
  - `src/convert_to_spacy.py` — validates JSONL character offsets and exports `DocBin` (`.spacy`) files when `spacy` is installed.
  - `config/spacy_ner.cfg` — ready-to-use spaCy v3 training config template (`lang = "ne"`, `tok2vec` + `ner`).
- **Training, Evaluation & API**
  - `src/train_eval.py` — tunes regularization `C` on `dev` (`C = 1.0` selected via dev micro-F1), compares the gazetteer baseline and trained sequence tagger on the identical held-out `test` split, measures latency (mean/p95 ms), and writes `results/eval_report.json` and `results/eval_report.txt`.
  - `app/main.py` — FastAPI service (`GET /health`, `POST /extract`, inline HTML demo at `GET /`) returning character-offset entity spans and escaped `<mark>` highlight HTML.
- **Tests & CI**
  - `tests/` — pytest suite (`12 passed`) covering BIO transition validation, disjoint splits, tokenizer offset preservation, hand-computed span-exact entity P/R/F1 & error taxonomy, trained-vs-gazetteer comparison, and FastAPI endpoint safety.
  - `.github/workflows/ci.yml` — runs the sole-`README.md` check, dataset validation, JSONL offset check, pytest, and the train/eval benchmark on every push/PR.

## Evaluation Results (Held-Out Test Split, `n=31` sentences, `53` entities)

All metrics below are strict span-exact entity-level scores from `results/eval_report.json` / `results/eval_report.txt` (`python -m src.train_eval`):

| Entity Type | Support | Gazetteer P | Gazetteer R | Gazetteer F1 | Tagger P | Tagger R | Tagger F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PER` | 12 | 1.0000 | 0.6667 | 0.8000 | 1.0000 | 0.6667 | 0.8000 |
| `LOC` | 21 | 0.7500 | 0.8571 | 0.8000 | 0.8182 | 0.8571 | **0.8372** |
| `ORG` | 20 | 0.5385 | 0.3500 | 0.4242 | 0.8000 | 0.6000 | **0.6857** |
| **MICRO** | **53** | **0.7333** | **0.6226** | **0.6735** | **0.8444** | **0.7170** | **0.7755** |
| **MACRO** | — | **0.7628** | **0.6246** | **0.6747** | **0.8727** | **0.7079** | **0.7743** |

- **Micro-F1 gain:** `+0.1020` (`0.6735` → `0.7755`) over the gazetteer baseline, driven primarily by `ORG` (`0.4242` → `0.6857`) and `LOC` (`0.8000` → `0.8372`).
- **Inference latency (per sentence on test):** Gazetteer mean `0.0436 ms` (p95 `0.0524 ms`); Trained tagger mean `0.6838 ms` (p95 `0.7616 ms`).

## Error Taxonomy Breakdown (Test Split)

| System | `boundary_error` | `type_confusion` | `missed_entity` | `spurious_entity` | Invalid BIO Transitions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gazetteer Baseline | 9 | 0 | 11 | 3 | 0 |
| Trained Sequence Tagger | 7 | 0 | 8 | 0 | 0 |

Key error patterns observed in `results/eval_report.txt`:
- Multi-word `ORG` names containing location prefixes remain the primary challenge (e.g., `पोखरा राइनोज` (`ORG`) partially predicted as `पोखरा` (`LOC`), `अन्तर्राष्ट्रिय क्रिकेट परिषद्` (`ORG`) truncated to `अन्तर्राष्ट्रिय`, `महेन्द्र रत्न बहुमुखी क्याम्पस` (`ORG`) truncated to `बहुमुखी क्याम्पस`).
- Unseen out-of-vocabulary entities without strong contextual triggers are missed (e.g., `मर्स्याङ्दी` (`LOC`), `प्रकाश दाहाल` (`PER`)).
- The trained tagger eliminates all spurious predictions (`3` → `0`) and reduces both boundary errors (`9` → `7`) and missed entities (`11` → `8`).

## Example Highlighted Prediction (Unseen Nepali Text)

Input:
> डा. प्रवीण अधिकारी ले विराटनगर स्थित कोशी अस्पताल बाट काठमाडौं महानगरपालिका को स्वास्थ्य अभियान बारे जानकारी दिए ।

Trained tagger predictions (`src/train_eval.py`):
- `प्रवीण अधिकारी` [`PER`] `(4:18)`
- `विराटनगर` [`LOC`] `(22:30)`
- `कोशी अस्पताल` [`ORG`] `(37:49)`
- `काठमाडौं` [`LOC`] `(54:62)`

FastAPI `POST /extract` renders escaped `<mark>` spans with entity-type badges:
```html
डा. <mark class="ent ent-PER" data-label="PER">प्रवीण अधिकारी<span class="ent-tag">PER</span></mark> ले <mark class="ent ent-LOC" data-label="LOC">विराटनगर<span class="ent-tag">LOC</span></mark> स्थित <mark class="ent ent-ORG" data-label="ORG">कोशी अस्पताल<span class="ent-tag">ORG</span></mark> बाट <mark class="ent ent-LOC" data-label="LOC">काठमाडौं<span class="ent-tag">LOC</span></mark> महानगरपालिका को स्वास्थ्य अभियान बारे जानकारी दिए ।
```

## Quickstart

```bash
# 1. Validate BIO dataset and spaCy JSONL character offsets
python -m src.dataset
python -m src.convert_to_spacy --check-only

# 2. Run train/eval benchmark (writes results/eval_report.json and results/eval_report.txt)
python -m src.train_eval

# 3. Run test suite
pytest -v --cov=src --cov=app

# 4. Launch FastAPI demo
uvicorn app.main:app --reload
```

## Scope, Limitations & Honest Disclosure

- **Compact self-authored dataset:** All 200 sentences (322 entities) were self-authored for this project rather than drawn from a large-scale annotated corpus, so absolute F1 scores reflect performance on a compact, clean Devanagari benchmark (`test=31` sentences, `53` entities).
- **Local feature-based tagger + spaCy-ready pipeline:** Because `spacy` is not required for lightweight local execution/CI, the benchmarked model is a `scikit-learn` feature-based BIO tagger (`DictVectorizer` + `LogisticRegression` + BIO-constrained Viterbi decoder). `src/convert_to_spacy.py` (`DocBin` exporter) and `config/spacy_ner.cfg` (`lang = "ne"`, `tok2vec` + `ner`) are included and ready for spaCy v3 training when `spacy` is installed.
- **Devanagari script only (Roman Nepali limitation):** Tokenization, character n-grams, and gazetteer rules target Devanagari script; Romanized Nepali (e.g., `"Kathmandu ma"`, `"Prabin Adhikari"`) is not supported and returns empty or degraded spans without erroring.
