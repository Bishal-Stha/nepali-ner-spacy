"""Tests for BIO dataset parsing, validation, tokenization, and splits."""

from __future__ import annotations

import json
from pathlib import Path

from src.dataset import (
    read_bio,
    sentence_to_spacy_record,
    tokenize_with_offsets,
    validate_bio_tags,
    validate_dataset,
    validate_splits,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_validator_catches_bad_o_to_i_loc_transition() -> None:
    errors = validate_bio_tags(["O", "I-LOC", "O"], sentence_idx=0)
    assert errors, "Expected validator to reject O -> I-LOC"
    assert any("O -> I-LOC" in e for e in errors)


def test_validator_catches_type_mismatch_and_bos_i_tag() -> None:
    assert validate_bio_tags(["I-PER", "O"])
    mismatch = validate_bio_tags(["B-PER", "I-ORG", "O"])
    assert any("B-PER -> I-ORG" in e for e in mismatch)


def test_real_dataset_passes_validation_and_disjoint_splits() -> None:
    sentences = read_bio(REPO_ROOT / "data" / "nepali_ner_bio.txt")
    assert len(sentences) >= 180
    assert validate_dataset(sentences) == []

    split_data = json.loads((REPO_ROOT / "data" / "split_indices.json").read_text(encoding="utf-8"))
    assert validate_splits(split_data, len(sentences)) == []


def test_spacy_record_offsets_match_exact_substrings() -> None:
    sentences = read_bio(REPO_ROOT / "data" / "nepali_ner_bio.txt")
    for sent in sentences:
        rec = sentence_to_spacy_record(sent)
        text = rec["text"]
        for start, end, label in rec["entities"]:
            assert 0 <= start < end <= len(text)
            assert label in {"PER", "LOC", "ORG"}
            assert text[start:end].strip() == text[start:end]


def test_tokenize_detaches_attached_postposition_preserving_offsets() -> None:
    text = "काठमाडौंमा नेपाल राष्ट्र बैंकको बैठक।"
    toks = tokenize_with_offsets(text, split_postpositions=True)
    pieces = [t for t, _, _ in toks]
    assert "काठमाडौं" in pieces
    assert "मा" in pieces
    assert "बैंक" in pieces
    assert "को" in pieces
    for tok, start, end in toks:
        assert text[start:end] == tok
