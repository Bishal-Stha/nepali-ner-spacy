"""Tests for span-exact entity metrics, error taxonomy, and tagger vs gazetteer."""

from __future__ import annotations

from pathlib import Path

from src.dataset import extract_spans, load_splits, validate_bio_tags
from src.gazetteer import GazetteerTagger
from src.metrics import evaluate_spans
from src.tagger import NepaliSequenceTagger

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_extract_spans_and_hand_computed_prf() -> None:
    # Sentence 0: gold=[PER(0:2), LOC(3:4)], pred=[PER(0:2), ORG(3:4)]
    #   PER: TP=1, FP=0, FN=0 -> P=1, R=1, F1=1
    #   LOC: TP=0, FP=0, FN=1 -> P=0, R=0, F1=0
    #   ORG: TP=0, FP=1, FN=0 -> P=0, R=0, F1=0
    #   type_confusion=1
    # Sentence 1: gold=[ORG(0:2)], pred=[ORG(0:1), PER(3:4)]
    #   ORG: TP=0, FP=1, FN=1 (boundary_error=1)
    #   PER: FP=1 (spurious_entity=1)
    gold = [
        ["B-PER", "I-PER", "O", "B-LOC", "O"],
        ["B-ORG", "I-ORG", "O", "O", "O"],
    ]
    pred = [
        ["B-PER", "I-PER", "O", "B-ORG", "O"],
        ["B-ORG", "O", "O", "B-PER", "O"],
    ]

    assert [(s.label, s.start, s.end) for s in extract_spans(gold[0])] == [
        ("PER", 0, 2),
        ("LOC", 3, 4),
    ]

    res = evaluate_spans(gold, pred)
    # PER: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    assert res["per_type"]["PER"]["tp"] == 1
    assert res["per_type"]["PER"]["fp"] == 1
    assert res["per_type"]["PER"]["precision"] == 0.5
    assert res["per_type"]["PER"]["recall"] == 1.0
    assert res["per_type"]["PER"]["f1"] == round(2 / 3, 4)

    # LOC: TP=0, FP=0, FN=1
    assert res["per_type"]["LOC"]["f1"] == 0.0
    # ORG: TP=0, FP=2, FN=1
    assert res["per_type"]["ORG"]["fp"] == 2
    assert res["per_type"]["ORG"]["fn"] == 1

    # Micro: TP=1, FP=3, FN=2 -> P=0.25, R=1/3, F1=2/7
    assert res["micro"]["tp"] == 1
    assert res["micro"]["fp"] == 3
    assert res["micro"]["fn"] == 2
    assert res["micro"]["precision"] == 0.25
    assert res["micro"]["recall"] == round(1 / 3, 4)
    assert res["micro"]["f1"] == round(2 / 7, 4)

    assert res["errors"]["type_confusion"] == 1
    assert res["errors"]["boundary_error"] == 1
    assert res["errors"]["missed_entity"] == 0
    assert res["errors"]["spurious_entity"] == 1


def test_trained_tagger_beats_gazetteer_and_outputs_valid_bio() -> None:
    train, _, test = load_splits(
        REPO_ROOT / "data" / "nepali_ner_bio.txt",
        REPO_ROOT / "data" / "split_indices.json",
    )
    gold = [s.tags for s in test]
    toks = [s.tokens for s in test]

    gaz_preds = GazetteerTagger().predict_batch(toks)
    gaz_res = evaluate_spans(gold, gaz_preds, toks)

    tagger = NepaliSequenceTagger(c=3.0).fit(train)
    tag_preds = tagger.predict_batch(toks)
    tag_res = evaluate_spans(gold, tag_preds, toks)

    for idx, seq in enumerate(tag_preds):
        assert validate_bio_tags(seq, sentence_idx=idx) == []

    assert tag_res["micro"]["f1"] > gaz_res["micro"]["f1"], (
        f"Expected trained F1 ({tag_res['micro']['f1']}) > gazetteer F1 ({gaz_res['micro']['f1']})"
    )
