"""Strict span-exact entity-level NER metrics and error taxonomy."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

from src.dataset import ENTITY_TYPES, EntitySpan, extract_spans


def _safe_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def _span_iou(a: EntitySpan, b: EntitySpan) -> float:
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    if inter == 0:
        return 0.0
    union = (a.end - a.start) + (b.end - b.start) - inter
    return inter / union if union > 0 else 0.0


def evaluate_spans(
    gold_seqs: Sequence[Sequence[str]],
    pred_seqs: Sequence[Sequence[str]],
    tokens_seqs: Sequence[Sequence[str]] | None = None,
    entity_types: Sequence[str] = ENTITY_TYPES,
    max_examples: int = 15,
) -> Dict:
    """Compute strict span-exact entity-level P/R/F1 and mutually exclusive error taxonomy."""
    if len(gold_seqs) != len(pred_seqs):
        raise ValueError(f"Sequence count mismatch: {len(gold_seqs)} vs {len(pred_seqs)}")

    tp_by_type: Counter[str] = Counter()
    fp_by_type: Counter[str] = Counter()
    fn_by_type: Counter[str] = Counter()

    error_counts: Counter[str] = Counter()
    error_examples: List[Dict] = []

    for sent_idx, (gold_tags, pred_tags) in enumerate(zip(gold_seqs, pred_seqs)):
        if len(gold_tags) != len(pred_tags):
            raise ValueError(
                f"Sentence {sent_idx} length mismatch: {len(gold_tags)} vs {len(pred_tags)}"
            )
        gold_spans = extract_spans(gold_tags)
        pred_spans = extract_spans(pred_tags)
        toks = list(tokens_seqs[sent_idx]) if tokens_seqs is not None else None

        def _text(span: EntitySpan) -> str:
            return " ".join(toks[span.start : span.end]) if toks is not None else f"[{span.start}:{span.end}]"

        gold_set = set(gold_spans)
        pred_set = set(pred_spans)

        exact_matches = gold_set & pred_set
        for sp in exact_matches:
            tp_by_type[sp.label] += 1

        unmatched_gold = sorted(gold_set - exact_matches, key=lambda s: (s.start, s.end, s.label))
        unmatched_pred = sorted(pred_set - exact_matches, key=lambda s: (s.start, s.end, s.label))

        for sp in unmatched_gold:
            fn_by_type[sp.label] += 1
        for sp in unmatched_pred:
            fp_by_type[sp.label] += 1

        used_g = set()
        used_p = set()

        # Pass 1: exact boundary, wrong label -> type_confusion
        for gi, g in enumerate(unmatched_gold):
            for pi, p in enumerate(unmatched_pred):
                if pi in used_p:
                    continue
                if g.start == p.start and g.end == p.end and g.label != p.label:
                    used_g.add(gi)
                    used_p.add(pi)
                    error_counts["type_confusion"] += 1
                    if len(error_examples) < max_examples:
                        error_examples.append(
                            {
                                "error": "type_confusion",
                                "sentence_idx": sent_idx,
                                "gold": {"text": _text(g), "label": g.label},
                                "pred": {"text": _text(p), "label": p.label},
                            }
                        )
                    break

        # Pass 2: overlapping spans (different boundaries) -> boundary_error
        overlap_candidates: List[Tuple[float, int, int]] = []
        for gi, g in enumerate(unmatched_gold):
            if gi in used_g:
                continue
            for pi, p in enumerate(unmatched_pred):
                if pi in used_p:
                    continue
                iou = _span_iou(g, p)
                if iou > 0:
                    overlap_candidates.append((iou, gi, pi))

        overlap_candidates.sort(key=lambda item: item[0], reverse=True)
        for _iou, gi, pi in overlap_candidates:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            g = unmatched_gold[gi]
            p = unmatched_pred[pi]
            error_counts["boundary_error"] += 1
            if len(error_examples) < max_examples:
                error_examples.append(
                    {
                        "error": "boundary_error",
                        "sentence_idx": sent_idx,
                        "gold": {"text": _text(g), "label": g.label},
                        "pred": {"text": _text(p), "label": p.label},
                    }
                )

        # Pass 3: remaining unmatched gold -> missed_entity (FN)
        for gi, g in enumerate(unmatched_gold):
            if gi in used_g:
                continue
            error_counts["missed_entity"] += 1
            if len(error_examples) < max_examples:
                error_examples.append(
                    {
                        "error": "missed_entity",
                        "sentence_idx": sent_idx,
                        "gold": {"text": _text(g), "label": g.label},
                        "pred": None,
                    }
                )

        # Pass 4: remaining unmatched pred -> spurious_entity (FP)
        for pi, p in enumerate(unmatched_pred):
            if pi in used_p:
                continue
            error_counts["spurious_entity"] += 1
            if len(error_examples) < max_examples:
                error_examples.append(
                    {
                        "error": "spurious_entity",
                        "sentence_idx": sent_idx,
                        "gold": None,
                        "pred": {"text": _text(p), "label": p.label},
                    }
                )

    per_type: Dict[str, Dict[str, float]] = {}
    for label in entity_types:
        per_type[label] = _safe_prf(tp_by_type[label], fp_by_type[label], fn_by_type[label])

    total_tp = sum(tp_by_type[l] for l in entity_types)
    total_fp = sum(fp_by_type[l] for l in entity_types)
    total_fn = sum(fn_by_type[l] for l in entity_types)
    micro = _safe_prf(total_tp, total_fp, total_fn)

    macro_p = sum(per_type[l]["precision"] for l in entity_types) / len(entity_types)
    macro_r = sum(per_type[l]["recall"] for l in entity_types) / len(entity_types)
    macro_f1 = sum(per_type[l]["f1"] for l in entity_types) / len(entity_types)
    macro = {
        "precision": round(macro_p, 4),
        "recall": round(macro_r, 4),
        "f1": round(macro_f1, 4),
    }

    return {
        "per_type": per_type,
        "micro": micro,
        "macro": macro,
        "errors": {
            "boundary_error": int(error_counts["boundary_error"]),
            "type_confusion": int(error_counts["type_confusion"]),
            "missed_entity": int(error_counts["missed_entity"]),
            "spurious_entity": int(error_counts["spurious_entity"]),
        },
        "error_examples": error_examples,
    }
