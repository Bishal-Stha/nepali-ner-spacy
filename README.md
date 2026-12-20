# nepali-ner-spacy

Nepali Named-Entity Recognition (`PER`, `LOC`, `ORG`) built on a validated BIO dataset, a rule/gazetteer baseline, a trained feature-based sequence tagger, span-exact entity evaluation, and a FastAPI HTML highlighter demo.

## Dataset

- `data/guidelines.txt` — versioned annotation guidelines (v1.0.0) covering entity definitions, Devanagari boundary rules (municipalities, honorifics, postpositions), nested-name policy, and 10 worked examples.
- `data/nepali_ner_bio.txt` — 200 self-authored Devanagari sentences (2,213 tokens, 322 entity spans: 64 `PER`, 137 `LOC`, 121 `ORG`) across news, sports, education, tech, travel, and governance.
- `data/nepali_ner.jsonl` — spaCy-compatible JSONL export with character offsets.
- `data/split_indices.json` — deterministic domain-stratified 70/15/15 split (`seed=42`).
- `data/dataset_card.json` — exact dataset and split statistics.

## Evaluation & Baseline

- `src/metrics.py` — strict span-exact entity-level Precision, Recall, and F1 per type (`PER`, `LOC`, `ORG`) plus micro/macro overall and a mutually exclusive error taxonomy (`boundary_error`, `type_confusion`, `missed_entity`, `spurious_entity`).
- `src/gazetteer.py` — rule and gazetteer baseline using curated Nepal locations, organization head suffixes, honorific triggers, and common surnames.

## Models & spaCy Compatibility

- `src/tagger.py` — feature-based BIO sequence tagger (`DictVectorizer` + `LogisticRegression`, ±2 context window, Devanagari prefixes/suffixes, word shape, honorific/postposition/gazetteer cues, and BIO-constrained Viterbi decoding).
- `src/convert_to_spacy.py` — validates JSONL character offsets and exports `DocBin` (`.spacy`) files when `spacy` is installed.
- `config/spacy_ner.cfg` — ready-to-use spaCy v3 training config template (`lang = "ne"`, `tok2vec` + `ner`).

## Training, Evaluation & API

- `src/train_eval.py` — compares the gazetteer baseline and trained sequence tagger on the identical held-out test split, measures latency (mean/p95 ms), and writes `results/eval_report.json` and `results/eval_report.txt`.
- `app/main.py` — FastAPI service (`GET /health`, `POST /extract`, inline HTML demo at `GET /`) returning character-offset entity spans and escaped `<mark>` highlight HTML.

## Tests & CI

- `tests/` — pytest suite covering BIO transition validation, disjoint splits, tokenizer offset preservation, hand-computed span-exact entity P/R/F1 & error taxonomy, trained-vs-gazetteer comparison, and FastAPI endpoint safety.
- `.github/workflows/ci.yml` — runs the sole-`README.md` check, dataset validation, JSONL offset check, pytest, and the train/eval benchmark on every push/PR.

> Status: pytest suite and CI workflow complete.
