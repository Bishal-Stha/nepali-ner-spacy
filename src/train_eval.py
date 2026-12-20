"""Train and evaluate gazetteer baseline vs. feature-based BIO sequence tagger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from src.dataset import (
    ENTITY_TYPES,
    Sentence,
    load_splits,
    validate_bio_tags,
    validate_dataset,
)
from src.gazetteer import GazetteerTagger
from src.metrics import evaluate_spans
from src.tagger import NepaliSequenceTagger

UNSEEN_DEMO_TEXT = (
    "डा. प्रवीण अधिकारी ले विराटनगर स्थित कोशी अस्पताल बाट "
    "काठमाडौं महानगरपालिका को स्वास्थ्य अभियान बारे जानकारी दिए ।"
)


def _measure_latency_ms(predict_fn, sentences: Sequence[Sentence], repeats: int = 5) -> Dict[str, float]:
    """Measure per-sentence inference latency in milliseconds (mean, p95)."""
    # Warmup
    for sent in sentences[:3]:
        predict_fn(sent.tokens)

    samples: List[float] = []
    for _ in range(repeats):
        for sent in sentences:
            t0 = time.perf_counter()
            predict_fn(sent.tokens)
            samples.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(samples, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "runs": len(samples),
    }


def _check_all_bio_valid(pred_seqs: Sequence[Sequence[str]], name: str) -> int:
    invalid_count = 0
    for idx, seq in enumerate(pred_seqs):
        errs = validate_bio_tags(seq, sentence_idx=idx)
        if errs:
            invalid_count += len(errs)
    if invalid_count:
        print(f"WARNING: {name} produced {invalid_count} invalid BIO transitions")
    return invalid_count


def _format_report_txt(report: Dict) -> str:
    lines: List[str] = []
    lines.append("Nepali NER Evaluation Report (strict span-exact entity-level)")
    lines.append("=" * 68)
    lines.append(
        f"Split sizes: train={report['splits']['train']}  "
        f"dev={report['splits']['dev']}  test={report['splits']['test']}"
    )
    lines.append(
        f"Selected regularization C (via dev micro-F1): {report['trained_tagger']['selected_c']}"
    )
    lines.append("")

    for key, title in (
        ("gazetteer", "Gazetteer Baseline (test)"),
        ("trained_tagger", "Trained Sequence Tagger (test)"),
    ):
        block = report[key]
        m = block["test_metrics"]
        lines.append(title)
        lines.append("-" * 68)
        lines.append(f"{'Type':<8} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        for label in ENTITY_TYPES:
            row = m["per_type"][label]
            lines.append(
                f"{label:<8} {row['precision']:>10.4f} {row['recall']:>10.4f} "
                f"{row['f1']:>10.4f} {row['support']:>10d}"
            )
        lines.append(
            f"{'MICRO':<8} {m['micro']['precision']:>10.4f} {m['micro']['recall']:>10.4f} "
            f"{m['micro']['f1']:>10.4f} {m['micro']['support']:>10d}"
        )
        lines.append(
            f"{'MACRO':<8} {m['macro']['precision']:>10.4f} {m['macro']['recall']:>10.4f} "
            f"{m['macro']['f1']:>10.4f} {'-':>10}"
        )
        lines.append(
            f"Errors: {m['errors']} | Invalid BIO transitions: {block['invalid_bio_transitions']}"
        )
        lines.append(
            f"Latency: mean={block['latency']['mean_ms']:.4f} ms, "
            f"p95={block['latency']['p95_ms']:.4f} ms"
        )
        if m["error_examples"]:
            lines.append("Sample errors:")
            for ex in m["error_examples"][:6]:
                lines.append(f"  - [{ex['error']}] sent={ex['sentence_idx']} gold={ex['gold']} pred={ex['pred']}")
        lines.append("")

    lines.append("Unseen Demo Prediction (trained tagger)")
    lines.append("-" * 68)
    lines.append(f"Text: {report['unseen_demo']['text']}")
    for ent in report["unseen_demo"]["entities"]:
        lines.append(f"  - {ent['text']} [{ent['label']}] ({ent['start']}:{ent['end']})")
    lines.append("")
    return "\n".join(lines)


def run_train_eval(repo_root: Path | None = None, save_model: bool = True) -> Dict:
    root = repo_root or Path(__file__).resolve().parent.parent
    bio_path = root / "data" / "nepali_ner_bio.txt"
    split_path = root / "data" / "split_indices.json"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    train, dev, test = load_splits(bio_path, split_path)
    all_errors = validate_dataset(train + dev + test)
    if all_errors:
        raise ValueError("Dataset validation failed: " + "; ".join(all_errors))

    gold_dev = [s.tags for s in dev]
    gold_test = [s.tags for s in test]
    toks_dev = [s.tokens for s in dev]
    toks_test = [s.tokens for s in test]

    # 1. Gazetteer baseline
    gaz = GazetteerTagger()
    gaz_dev_preds = gaz.predict_batch(toks_dev)
    gaz_test_preds = gaz.predict_batch(toks_test)
    gaz_dev_metrics = evaluate_spans(gold_dev, gaz_dev_preds, toks_dev)
    gaz_test_metrics = evaluate_spans(gold_test, gaz_test_preds, toks_test)
    gaz_latency = _measure_latency_ms(gaz.predict, test)
    gaz_invalid = _check_all_bio_valid(gaz_test_preds, "gazetteer")

    # 2. Feature-based sequence tagger (select C on dev micro-F1)
    best_c = 3.0
    best_dev_f1 = -1.0
    best_model: NepaliSequenceTagger | None = None
    dev_tuning: List[Dict] = []

    for c_val in (1.0, 3.0, 6.0):
        cand = NepaliSequenceTagger(c=c_val)
        cand.fit(train)
        cand_dev_preds = cand.predict_batch(toks_dev)
        cand_dev_metrics = evaluate_spans(gold_dev, cand_dev_preds, toks_dev)
        f1 = cand_dev_metrics["micro"]["f1"]
        dev_tuning.append({"c": c_val, "dev_micro_f1": f1, "dev_macro_f1": cand_dev_metrics["macro"]["f1"]})
        if f1 > best_dev_f1:
            best_dev_f1 = f1
            best_c = c_val
            best_model = cand

    assert best_model is not None
    tag_dev_preds = best_model.predict_batch(toks_dev)
    tag_test_preds = best_model.predict_batch(toks_test)
    tag_dev_metrics = evaluate_spans(gold_dev, tag_dev_preds, toks_dev)
    tag_test_metrics = evaluate_spans(gold_test, tag_test_preds, toks_test)
    tag_latency = _measure_latency_ms(best_model.predict, test)
    tag_invalid = _check_all_bio_valid(tag_test_preds, "trained_tagger")

    _, demo_tags, demo_ents = best_model.predict_text(UNSEEN_DEMO_TEXT)

    if save_model:
        best_model.save(root / "models" / "nepali_tagger.pkl")

    report = {
        "splits": {"train": len(train), "dev": len(dev), "test": len(test)},
        "gazetteer": {
            "dev_micro_f1": gaz_dev_metrics["micro"]["f1"],
            "test_metrics": gaz_test_metrics,
            "latency": gaz_latency,
            "invalid_bio_transitions": gaz_invalid,
        },
        "trained_tagger": {
            "model": "DictVectorizer + LogisticRegression + BIO-constrained Viterbi",
            "selected_c": best_c,
            "dev_tuning": dev_tuning,
            "dev_micro_f1": tag_dev_metrics["micro"]["f1"],
            "test_metrics": tag_test_metrics,
            "latency": tag_latency,
            "invalid_bio_transitions": tag_invalid,
        },
        "delta_micro_f1": round(
            tag_test_metrics["micro"]["f1"] - gaz_test_metrics["micro"]["f1"], 4
        ),
        "unseen_demo": {
            "text": UNSEEN_DEMO_TEXT,
            "tags": demo_tags,
            "entities": demo_ents,
        },
    }

    (results_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    txt = _format_report_txt(report)
    (results_dir / "eval_report.txt").write_text(txt, encoding="utf-8")
    return report


def main() -> None:
    report = run_train_eval()
    txt = _format_report_txt(report)
    print(txt)


if __name__ == "__main__":
    main()
