"""BIO dataset parser, validator, Nepali tokenizer, and split/export utilities."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

ENTITY_TYPES: Tuple[str, ...] = ("PER", "LOC", "ORG")
VALID_LABELS: Tuple[str, ...] = (
    "O",
    "B-PER",
    "I-PER",
    "B-LOC",
    "I-LOC",
    "B-ORG",
    "I-ORG",
)
VALID_LABEL_SET = set(VALID_LABELS)

# Common Nepali abbreviations where a trailing dot should remain attached.
ABBREVIATIONS = {"डा.", "प्रो.", "प्रा.", "प्रा.डा.", "ई.", "ने.", "वि.सं.", "नं.", "श्री."}

# Unambiguous multi-char postpositions we may safely detach during inference tokenization.
MULTI_CHAR_POSTPOSITIONS = (
    "द्वारा",
    "अनुसार",
    "देखि",
    "सम्म",
    "बाट",
    "लाई",
    "सँग",
    "भित्र",
    "बाहिर",
    "माथि",
    "नजिक",
)

# Short postpositions detached only when the stem looks like a content word and is not protected.
SHORT_POSTPOSITIONS = ("मा", "ले", "को", "का", "की")

PROTECTED_WORDS = {
    "आमा",
    "मामा",
    "जम्मा",
    "सिनेमा",
    "शर्मा",
    "लामा",
    "सीमा",
    "भीमा",
    "नेमा",
    "रामा",
    "बोमा",
    "कर्मा",
    "धर्मा",
    "ड्रामा",
    "गरिमा",
    "महिमा",
    "प्रथामा",
    "भर्खर",
    "कहिले",
    "अहिले",
    "कसले",
    "उसले",
    "यसले",
    "मैले",
    "तिमीले",
    "हामीले",
    "तपाईंले",
    "सबैले",
    "जसले",
    "पहिले",
    "कम्तीमा",
    "बढीमा",
    "प्रायः",
    "जिल्लामा",
    "को",
    "केही",
    "भनेको",
    "भएको",
    "गरेको",
    "दिएको",
    "लिएको",
    "रहेको",
    "आएको",
    "गएको",
    "थियो",
    "जस्को",
    "उनको",
    "हाम्रो",
    "मेरो",
    "तेरो",
    "राम्रो",
    "ठूलो",
    "सानो",
    "नयाँ",
    "धेरै",
    "बाले",
    "वाले",
    "थाले",
    "हाले",
    "काले",
    "अर्को",
    "एउटा",
    "त्यसको",
    "यसको",
    "उसको",
    "यस्को",
    "काका",
    "आँखा",
    "इलाका",
    "पालिका",
    "सिका",
    "नौका",
    "रेखा",
    "चोका",
    "कीर्ति",
    "जानकी",
    "लक्ष्मी",
    "बाँकी",
    "नेपाली",
    "अमेरिकी",
    "भारतीय",
}


@dataclass(frozen=True)
class Sentence:
    """Single tokenized, BIO-tagged Nepali sentence."""

    tokens: List[str]
    tags: List[str]
    domain: str = "general"

    @property
    def text(self) -> str:
        """Render sentence text with clean spacing before punctuation."""
        no_space_before = {"।", ",", ".", "?", "!", ":", ";", ")", "]"}
        no_space_after = {"(", "["}
        parts: List[str] = []
        for idx, tok in enumerate(self.tokens):
            if idx == 0:
                parts.append(tok)
            elif tok in no_space_before or self.tokens[idx - 1] in no_space_after:
                parts.append(tok)
            else:
                parts.append(" " + tok)
        return "".join(parts)


@dataclass(frozen=True)
class EntitySpan:
    """Token-indexed entity span `[start, end)` (end exclusive)."""

    label: str
    start: int
    end: int


def is_devanagari(text: str) -> bool:
    """Return True if text contains at least one Devanagari character."""
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _split_attached_postposition(token: str, start: int) -> List[Tuple[str, int, int]]:
    """Detach an unambiguous trailing Nepali postposition while preserving offsets."""
    if not is_devanagari(token) or token in PROTECTED_WORDS or token in ABBREVIATIONS:
        return [(token, start, start + len(token))]

    for suf in MULTI_CHAR_POSTPOSITIONS:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            stem = token[: -len(suf)]
            if stem not in PROTECTED_WORDS:
                mid = start + len(stem)
                return [(stem, start, mid), (suf, mid, start + len(token))]

    for suf in SHORT_POSTPOSITIONS:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            # Skip common Nepali participial/verb endings like भएको/गरेको/रहेको/आएको
            stem = token[: -len(suf)]
            if suf in ("को", "का", "की") and stem.endswith(("ए", "ने", "रहे", "आए", "गए", "भए")):
                continue
            if suf == "ले" and stem.endswith(("हि", "स", "क", "ब", "थ")):
                # Avoid splitting words like पहिले, कहिले, अहिले, जसले, कसले
                if token.endswith(("हिले", "सले", "मैले", "मीले")):
                    continue
            if suf == "मा" and (
                token in PROTECTED_WORDS or stem.endswith(("शर्", "ला", "सी", "भी", "गरि", "महि"))
            ):
                continue
            mid = start + len(stem)
            return [(stem, start, mid), (suf, mid, start + len(token))]

    return [(token, start, start + len(token))]


def tokenize_with_offsets(text: str, split_postpositions: bool = True) -> List[Tuple[str, int, int]]:
    """Tokenize Nepali/mixed text returning `(token, char_start, char_end)` tuples."""
    if not text or not text.strip():
        return []

    raw_pattern = re.compile(
        r"प्रा\.डा\.|वि\.सं\.|डा\.|प्रो\.|प्रा\.|श्री\.|ई\.|ने\.|नं\."
        r"|[\u0900-\u097f]+(?:-[\u0900-\u097f]+)*"
        r"|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*"
        r"|[^\s]"
    )
    tokens: List[Tuple[str, int, int]] = []
    for match in raw_pattern.finditer(text):
        tok = match.group(0)
        s, e = match.start(), match.end()
        if split_postpositions:
            tokens.extend(_split_attached_postposition(tok, s))
        else:
            tokens.append((tok, s, e))
    return tokens


def extract_spans(tags: Sequence[str]) -> List[EntitySpan]:
    """Extract entity spans from a BIO tag sequence."""
    spans: List[EntitySpan] = []
    cur_label: str | None = None
    cur_start: int | None = None

    for idx, tag in enumerate(tags):
        if tag == "O":
            if cur_label is not None and cur_start is not None:
                spans.append(EntitySpan(label=cur_label, start=cur_start, end=idx))
                cur_label = None
                cur_start = None
        elif tag.startswith("B-"):
            if cur_label is not None and cur_start is not None:
                spans.append(EntitySpan(label=cur_label, start=cur_start, end=idx))
            cur_label = tag[2:]
            cur_start = idx
        elif tag.startswith("I-"):
            label = tag[2:]
            if cur_label == label and cur_start is not None:
                continue
            # Defensive recovery if an invalid I- tag appears outside a matching span
            if cur_label is not None and cur_start is not None:
                spans.append(EntitySpan(label=cur_label, start=cur_start, end=idx))
            cur_label = label
            cur_start = idx
        else:
            raise ValueError(f"Unknown BIO tag: {tag!r} at token index {idx}")

    if cur_label is not None and cur_start is not None:
        spans.append(EntitySpan(label=cur_label, start=cur_start, end=len(tags)))

    return spans


def validate_bio_tags(tags: Sequence[str], sentence_idx: int = 0) -> List[str]:
    """Return a list of validation errors for a single BIO tag sequence."""
    errors: List[str] = []
    if not tags:
        return [f"sentence[{sentence_idx}]: empty tag sequence"]

    prev_tag = "O"
    for tok_idx, tag in enumerate(tags):
        if tag not in VALID_LABEL_SET:
            errors.append(
                f"sentence[{sentence_idx}] token[{tok_idx}]: invalid label {tag!r}"
            )
            prev_tag = "O"
            continue

        if tag.startswith("I-"):
            ent_type = tag[2:]
            if prev_tag == "O":
                errors.append(
                    f"sentence[{sentence_idx}] token[{tok_idx}]: invalid transition O -> {tag}"
                )
            elif prev_tag.startswith(("B-", "I-")) and prev_tag[2:] != ent_type:
                errors.append(
                    f"sentence[{sentence_idx}] token[{tok_idx}]: invalid transition {prev_tag} -> {tag}"
                )
        prev_tag = tag
    return errors


def validate_dataset(sentences: Sequence[Sentence]) -> List[str]:
    """Validate all sentences for empty items, token/tag mismatch, BIO validity, and overlaps."""
    errors: List[str] = []
    if not sentences:
        return ["dataset is empty"]

    for idx, sent in enumerate(sentences):
        if not sent.tokens:
            errors.append(f"sentence[{idx}]: empty tokens")
            continue
        if len(sent.tokens) != len(sent.tags):
            errors.append(
                f"sentence[{idx}]: token/tag length mismatch ({len(sent.tokens)} vs {len(sent.tags)})"
            )
            continue
        errors.extend(validate_bio_tags(sent.tags, sentence_idx=idx))
        for tok_idx, tok in enumerate(sent.tokens):
            if not tok or not tok.strip():
                errors.append(f"sentence[{idx}] token[{tok_idx}]: blank token")

        # Verify spans are strictly non-overlapping and ordered
        spans = extract_spans(sent.tags)
        for a, b in zip(spans, spans[1:]):
            if a.end > b.start:
                errors.append(f"sentence[{idx}]: overlapping spans {a} and {b}")
    return errors


def read_bio(path: str | Path) -> List[Sentence]:
    """Read CoNLL-style BIO file (tab or space separated, `# domain=...` comments allowed)."""
    sentences: List[Sentence] = []
    tokens: List[str] = []
    tags: List[str] = []
    domain = "general"

    def flush() -> None:
        nonlocal tokens, tags, domain
        if tokens:
            sentences.append(Sentence(tokens=tokens, tags=tags, domain=domain))
            tokens = []
            tags = []
            domain = "general"

    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                flush()
                continue
            if line.startswith("#"):
                m = re.search(r"domain=([a-zA-Z0-9_-]+)", line)
                if m:
                    domain = m.group(1)
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"{path}:{line_no}: expected 'TOKEN TAG', got {raw!r}")
            tokens.append(parts[0])
            tags.append(parts[-1])
        flush()
    return sentences


def write_bio(sentences: Sequence[Sentence], path: str | Path) -> None:
    """Write sentences to a CoNLL-style BIO text file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for idx, sent in enumerate(sentences):
            if idx > 0:
                fh.write("\n")
            fh.write(f"# id={idx:03d} domain={sent.domain}\n")
            for tok, tag in zip(sent.tokens, sent.tags):
                fh.write(f"{tok}\t{tag}\n")


def sentence_to_spacy_record(sent: Sentence) -> dict:
    """Convert a Sentence to a spaCy-compatible JSONL record with exact character offsets."""
    # Reconstruct text while recording each token's exact char offsets
    no_space_before = {"।", ",", ".", "?", "!", ":", ";", ")", "]"}
    no_space_after = {"(", "["}
    chunks: List[str] = []
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for idx, tok in enumerate(sent.tokens):
        if idx > 0 and tok not in no_space_before and sent.tokens[idx - 1] not in no_space_after:
            chunks.append(" ")
            cursor += 1
        start = cursor
        chunks.append(tok)
        cursor += len(tok)
        offsets.append((start, cursor))

    text = "".join(chunks)
    entities = []
    for span in extract_spans(sent.tags):
        char_start = offsets[span.start][0]
        char_end = offsets[span.end - 1][1]
        entities.append([char_start, char_end, span.label])

    return {
        "text": text,
        "tokens": list(sent.tokens),
        "tags": list(sent.tags),
        "entities": entities,
        "domain": sent.domain,
    }


def write_jsonl(sentences: Sequence[Sentence], path: str | Path) -> None:
    """Write sentences in spaCy-compatible JSONL format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for sent in sentences:
            fh.write(json.dumps(sentence_to_spacy_record(sent), ensure_ascii=False) + "\n")


def compute_dataset_stats(sentences: Sequence[Sentence]) -> dict:
    """Compute exact sentence, token, domain, and entity-span counts."""
    token_count = sum(len(s.tokens) for s in sentences)
    ent_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    for sent in sentences:
        domain_counts[sent.domain] += 1
        tag_counts.update(sent.tags)
        for span in extract_spans(sent.tags):
            ent_counts[span.label] += 1

    return {
        "sentences": len(sentences),
        "tokens": token_count,
        "entities_total": sum(ent_counts.values()),
        "entities_by_type": {label: ent_counts.get(label, 0) for label in ENTITY_TYPES},
        "domains": dict(sorted(domain_counts.items())),
        "tag_counts": {tag: tag_counts.get(tag, 0) for tag in VALID_LABELS},
    }


def make_splits(
    sentences: Sequence[Sentence],
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """Create a deterministic, domain-stratified 70/15/15 train/dev/test index split."""
    if not (0 < train_ratio < 1 and 0 < dev_ratio < 1 and train_ratio + dev_ratio < 1):
        raise ValueError("Invalid split ratios")

    rng = random.Random(seed)
    by_domain: dict[str, List[int]] = {}
    for idx, sent in enumerate(sentences):
        by_domain.setdefault(sent.domain, []).append(idx)

    train_idx: List[int] = []
    dev_idx: List[int] = []
    test_idx: List[int] = []

    for domain in sorted(by_domain):
        indices = list(by_domain[domain])
        rng.shuffle(indices)
        n = len(indices)
        n_train = round(n * train_ratio)
        n_dev = round(n * dev_ratio)
        train_idx.extend(indices[:n_train])
        dev_idx.extend(indices[n_train : n_train + n_dev])
        test_idx.extend(indices[n_train + n_dev :])

    return {
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "dev": dev_ratio,
            "test": round(1.0 - train_ratio - dev_ratio, 4),
        },
        "train": sorted(train_idx),
        "dev": sorted(dev_idx),
        "test": sorted(test_idx),
    }


def load_splits(
    bio_path: str | Path, split_path: str | Path
) -> Tuple[List[Sentence], List[Sentence], List[Sentence]]:
    """Load BIO sentences and apply saved train/dev/test split indices."""
    sentences = read_bio(bio_path)
    split_data = json.loads(Path(split_path).read_text(encoding="utf-8"))
    train = [sentences[i] for i in split_data["train"]]
    dev = [sentences[i] for i in split_data["dev"]]
    test = [sentences[i] for i in split_data["test"]]
    return train, dev, test


def validate_splits(split_data: dict, total_sentences: int) -> List[str]:
    """Ensure splits are disjoint, in-range, and cover the full dataset."""
    train = set(split_data["train"])
    dev = set(split_data["dev"])
    test = set(split_data["test"])
    errors: List[str] = []
    if train & dev:
        errors.append(f"train/dev overlap: {sorted(train & dev)}")
    if train & test:
        errors.append(f"train/test overlap: {sorted(train & test)}")
    if dev & test:
        errors.append(f"dev/test overlap: {sorted(dev & test)}")
    union = train | dev | test
    expected = set(range(total_sentences))
    if union != expected:
        missing = sorted(expected - union)
        extra = sorted(union - expected)
        errors.append(f"split coverage mismatch: missing={missing}, extra={extra}")
    return errors


def build_dataset_card(
    sentences: Sequence[Sentence], split_data: dict, guidelines_version: str = "1.0.0"
) -> dict:
    """Build structured dataset metadata card."""
    split_stats = {}
    for name in ("train", "dev", "test"):
        subset = [sentences[i] for i in split_data[name]]
        split_stats[name] = compute_dataset_stats(subset)

    return {
        "name": "nepali-ner-bio",
        "version": guidelines_version,
        "language": "ne",
        "script": "Devanagari",
        "scheme": "BIO",
        "entity_types": list(ENTITY_TYPES),
        "annotation_guidelines": "data/guidelines.txt",
        "privacy": "Self-authored public-style sentences only; no private personal data.",
        "seed": split_data["seed"],
        "overall": compute_dataset_stats(sentences),
        "splits": split_stats,
    }


def _main() -> None:
    root = Path(__file__).resolve().parent.parent
    bio_path = root / "data" / "nepali_ner_bio.txt"
    jsonl_path = root / "data" / "nepali_ner.jsonl"
    split_path = root / "data" / "split_indices.json"
    card_path = root / "data" / "dataset_card.json"

    sentences = read_bio(bio_path)
    errors = validate_dataset(sentences)
    if errors:
        raise SystemExit("Dataset validation FAILED:\n" + "\n".join(errors))

    if split_path.exists():
        split_data = json.loads(split_path.read_text(encoding="utf-8"))
        split_errors = validate_splits(split_data, len(sentences))
        if split_errors:
            split_data = make_splits(sentences, seed=42)
            split_path.write_text(json.dumps(split_data, indent=2), encoding="utf-8")
    else:
        split_data = make_splits(sentences, seed=42)
        split_path.write_text(json.dumps(split_data, indent=2), encoding="utf-8")

    split_errors = validate_splits(split_data, len(sentences))
    if split_errors:
        raise SystemExit("Split validation FAILED:\n" + "\n".join(split_errors))

    write_jsonl(sentences, jsonl_path)
    card = build_dataset_card(sentences, split_data)
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Validated {card['overall']['sentences']} sentences, "
          f"{card['overall']['tokens']} tokens, "
          f"{card['overall']['entities_total']} entities: "
          f"{card['overall']['entities_by_type']}")


if __name__ == "__main__":
    _main()
