# nepali-ner-spacy

Nepali Named-Entity Recognition (`PER`, `LOC`, `ORG`) built on a validated BIO dataset, a rule/gazetteer baseline, a trained feature-based sequence tagger, span-exact entity evaluation, and a FastAPI HTML highlighter demo.

## Dataset

- `data/guidelines.txt` — versioned annotation guidelines (v1.0.0) covering entity definitions, Devanagari boundary rules (municipalities, honorifics, postpositions), nested-name policy, and 10 worked examples.
- `data/nepali_ner_bio.txt` — 200 self-authored Devanagari sentences (2,213 tokens, 322 entity spans: 64 `PER`, 137 `LOC`, 121 `ORG`) across news, sports, education, tech, travel, and governance.
- `data/nepali_ner.jsonl` — spaCy-compatible JSONL export with character offsets.
- `data/split_indices.json` — deterministic domain-stratified 70/15/15 split (`seed=42`).
- `data/dataset_card.json` — exact dataset and split statistics.

> Status: dataset, guidelines, and BIO validator complete.
