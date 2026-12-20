"""Convert validated Nepali NER JSONL splits into spaCy DocBin (.spacy) format.

Works without spaCy installed for offset verification; exports .spacy binary
files automatically when `spacy` is available in the environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple


def load_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def verify_record_offsets(records: List[dict]) -> List[str]:
    """Verify every entity offset tuple is in-bounds, ordered, and non-overlapping."""
    errors: List[str] = []
    for idx, rec in enumerate(records):
        text = rec["text"]
        ents = sorted(rec["entities"], key=lambda e: (e[0], e[1]))
        prev_end = -1
        for start, end, label in ents:
            if not (0 <= start < end <= len(text)):
                errors.append(f"record[{idx}]: out-of-bounds span ({start}, {end}, {label})")
            elif start < prev_end:
                errors.append(f"record[{idx}]: overlapping span ({start}, {end}, {label})")
            prev_end = max(prev_end, end)
    return errors


def export_docbin(records: List[dict], out_path: Path) -> Tuple[int, int]:
    """Write a spaCy DocBin file from JSONL records (requires spacy)."""
    import spacy  # type: ignore
    from spacy.tokens import DocBin  # type: ignore

    nlp = spacy.blank("ne")
    doc_bin = DocBin()
    kept = 0
    skipped = 0

    for rec in records:
        doc = nlp.make_doc(rec["text"])
        spans = []
        for start, end, label in rec["entities"]:
            span = doc.char_span(start, end, label=label, alignment_mode="strict")
            if span is None:
                skipped += 1
            else:
                spans.append(span)
                kept += 1
        doc.ents = spans
        doc_bin.add(doc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc_bin.to_disk(out_path)
    return kept, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Nepali NER JSONL to spaCy DocBin.")
    parser.add_argument("--jsonl", type=Path, default=Path("data/nepali_ner.jsonl"))
    parser.add_argument("--splits", type=Path, default=Path("data/split_indices.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/spacy"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    records = load_jsonl(args.jsonl)
    errors = verify_record_offsets(records)
    if errors:
        raise SystemExit("Offset verification FAILED:\n" + "\n".join(errors))
    print(f"Verified character offsets for {len(records)} JSONL records.")

    if args.check_only:
        return

    try:
        import spacy  # noqa: F401
    except ImportError:
        print(
            "spaCy is not installed in this environment. "
            "Install spacy and re-run to write train.spacy / dev.spacy / test.spacy, "
            "then run: python -m spacy train config/spacy_ner.cfg --output ./models/spacy"
        )
        return

    split_data = json.loads(args.splits.read_text(encoding="utf-8"))
    for split_name in ("train", "dev", "test"):
        subset = [records[i] for i in split_data[split_name]]
        out_path = args.out_dir / f"{split_name}.spacy"
        kept, skipped = export_docbin(subset, out_path)
        print(f"Wrote {out_path}: {len(subset)} docs, {kept} entities aligned, {skipped} skipped.")


if __name__ == "__main__":
    main()
