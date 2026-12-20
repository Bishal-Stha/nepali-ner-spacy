"""Feature-based BIO sequence tagger with Devanagari features and BIO-valid Viterbi decoding."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from src.dataset import (
    VALID_LABELS,
    Sentence,
    extract_spans,
    is_devanagari,
    tokenize_with_offsets,
)
from src.gazetteer import (
    COMMON_SURNAMES,
    HONORIFIC_TRIGGERS,
    LOC_HEAD_SUFFIXES,
    LOC_SINGLE_TOKENS,
    ORG_HEAD_SUFFIXES,
    ORG_SINGLE_TOKENS,
    POSTPOSITIONS,
    GazetteerTagger,
)

# Common Devanagari verb-ending cues indicating clause predicates (usually O).
VERB_ENDINGS = (
    "गर्यो",
    "गरे",
    "गरिन्",
    "गर्छिन्",
    "गर्छन्",
    "गर्छ",
    "भयो",
    "भए",
    "भइन्",
    "हुन्",
    "छ",
    "छन्",
    "थियो",
    "थिए",
    "दियो",
    "दिए",
    "दिइन्",
    "लियो",
    "लिए",
    "गयो",
    "गए",
    "आयो",
    "आए",
    "पुग्यो",
    "पुगे",
    "जित्यो",
    "जितिन्",
    "जिते",
    "बनायो",
    "बनाए",
    "खोल्यो",
    "खोले",
    "रोकियो",
    "उड्यो",
)

PUNCT_TOKENS = {"।", ",", ".", "?", "!", ":", ";", "(", ")", "[", "]", '"', "'"}


def _word_shape(token: str) -> str:
    """Compact script-aware word shape."""
    chars: List[str] = []
    for ch in token:
        if "\u0900" <= ch <= "\u097f":
            chars.append("D")
        elif ch.isdigit() or ("\u0966" <= ch <= "\u096f"):
            chars.append("9")
        elif ch.isupper():
            chars.append("X")
        elif ch.islower():
            chars.append("x")
        else:
            chars.append(ch)
    # Collapse runs of length > 3
    collapsed: List[str] = []
    for ch in chars:
        if len(collapsed) >= 2 and collapsed[-1] == ch and collapsed[-2] == ch:
            continue
        collapsed.append(ch)
    return "".join(collapsed[:8])


def extract_token_features(
    tokens: Sequence[str],
    idx: int,
    gazetteer_tags: Sequence[str] | None = None,
) -> Dict[str, object]:
    """Extract rich Devanagari orthographic, lexical, gazetteer, and ±2 context features."""
    n = len(tokens)
    tok = tokens[idx]

    feats: Dict[str, object] = {
        "bias": 1.0,
        "w": tok,
        "w_len": min(len(tok), 15),
        "shape": _word_shape(tok),
        "is_dev": is_devanagari(tok),
        "is_punct": tok in PUNCT_TOKENS,
        "is_post": tok in POSTPOSITIONS,
        "is_hon": tok in HONORIFIC_TRIGGERS,
        "is_verb": tok in VERB_ENDINGS or tok.endswith(("्यो", "िन्", "छन्", "गर्छ", "हुँदै")),
        "has_dot": "." in tok,
        "is_loc_gaz": tok in LOC_SINGLE_TOKENS,
        "is_loc_head": tok in LOC_HEAD_SUFFIXES,
        "is_org_gaz": tok in ORG_SINGLE_TOKENS,
        "is_org_head": tok in ORG_HEAD_SUFFIXES,
        "is_surname": tok in COMMON_SURNAMES,
        "pos_rel": "BOS" if idx == 0 else ("EOS" if idx == n - 1 else "MID"),
        "pref2": tok[:2],
        "pref3": tok[:3],
        "suf2": tok[-2:],
        "suf3": tok[-3:],
    }

    if len(tok) >= 4:
        feats["pref4"] = tok[:4]
        feats["suf4"] = tok[-4:]

    if gazetteer_tags is not None:
        feats["gaz_tag"] = gazetteer_tags[idx]

    for offset in (-2, -1, 1, 2):
        pos = idx + offset
        key = f"w[{offset:+d}]"
        if pos < 0:
            feats[key] = "<BOS>"
        elif pos >= n:
            feats[key] = "<EOS>"
        else:
            ntok = tokens[pos]
            feats[key] = ntok
            feats[f"is_hon[{offset:+d}]"] = ntok in HONORIFIC_TRIGGERS
            feats[f"is_post[{offset:+d}]"] = ntok in POSTPOSITIONS
            feats[f"is_punct[{offset:+d}]"] = ntok in PUNCT_TOKENS
            feats[f"is_org_head[{offset:+d}]"] = ntok in ORG_HEAD_SUFFIXES
            feats[f"is_loc_head[{offset:+d}]"] = ntok in LOC_HEAD_SUFFIXES
            feats[f"is_loc_gaz[{offset:+d}]"] = ntok in LOC_SINGLE_TOKENS
            feats[f"is_surname[{offset:+d}]"] = ntok in COMMON_SURNAMES
            if gazetteer_tags is not None:
                feats[f"gaz[{offset:+d}]"] = gazetteer_tags[pos]

    # Helpful bigram cues
    prev_tok = tokens[idx - 1] if idx > 0 else "<BOS>"
    next_tok = tokens[idx + 1] if idx + 1 < n else "<EOS>"
    feats["prev_cur"] = f"{prev_tok}|{tok}"
    feats["cur_next"] = f"{tok}|{next_tok}"

    return feats


def _is_valid_transition(prev_tag: str, cur_tag: str) -> bool:
    if cur_tag.startswith("I-"):
        ent_type = cur_tag[2:]
        return prev_tag in (f"B-{ent_type}", f"I-{ent_type}")
    return True


class NepaliSequenceTagger:
    """Feature-based LogisticRegression BIO tagger with BIO-constrained Viterbi decoding."""

    def __init__(self, c: float = 3.0, max_iter: int = 800, transition_bonus: float = 0.05) -> None:
        self.c = c
        self.max_iter = max_iter
        self.transition_bonus = transition_bonus
        self.vectorizer = DictVectorizer(sparse=True)
        self.clf = LogisticRegression(
            C=c,
            max_iter=max_iter,
            solver="lbfgs",
            random_state=42,
        )
        self.gazetteer = GazetteerTagger()
        self.classes_: List[str] = list(VALID_LABELS)
        self._fitted = False
        self._log_trans: np.ndarray | None = None

    def _featurize_sentence(self, tokens: Sequence[str]) -> List[Dict[str, object]]:
        gaz_tags = self.gazetteer.predict(tokens)
        return [extract_token_features(tokens, i, gaz_tags) for i in range(len(tokens))]

    def _estimate_transitions(self, sentences: Sequence[Sentence], classes: List[str]) -> np.ndarray:
        """Compute smoothed log-transition probabilities with hard BIO validity mask."""
        k = len(classes)
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        counts = np.full((k, k), 0.5, dtype=np.float64)

        for sent in sentences:
            for prev_t, cur_t in zip(sent.tags, sent.tags[1:]):
                counts[cls_to_idx[prev_t], cls_to_idx[cur_t]] += 1.0

        log_trans = np.full((k, k), -1e9, dtype=np.float64)
        for pi, prev_t in enumerate(classes):
            valid_indices = [
                ci for ci, cur_t in enumerate(classes) if _is_valid_transition(prev_t, cur_t)
            ]
            total = counts[pi, valid_indices].sum()
            for ci in valid_indices:
                log_trans[pi, ci] = np.log(counts[pi, ci] / total)
        return log_trans

    def fit(self, sentences: Sequence[Sentence]) -> "NepaliSequenceTagger":
        feat_rows: List[Dict[str, object]] = []
        y: List[str] = []
        for sent in sentences:
            feat_rows.extend(self._featurize_sentence(sent.tokens))
            y.extend(sent.tags)

        X = self.vectorizer.fit_transform(feat_rows)
        self.clf.fit(X, y)
        self.classes_ = list(self.clf.classes_)
        self._log_trans = self._estimate_transitions(sentences, self.classes_)
        self._fitted = True
        return self

    def _viterbi_decode(self, log_probs: np.ndarray) -> List[str]:
        """Find the highest-scoring BIO-valid tag sequence."""
        n, k = log_probs.shape
        classes = self.classes_
        log_trans = self._log_trans
        assert log_trans is not None

        dp = np.full((n, k), -1e9, dtype=np.float64)
        back = np.zeros((n, k), dtype=np.int32)

        # Valid sentence-start tags (cannot start with I-*)
        for ci, tag in enumerate(classes):
            if not tag.startswith("I-"):
                dp[0, ci] = log_probs[0, ci]

        for t in range(1, n):
            scores = dp[t - 1, :, None] + self.transition_bonus * log_trans
            best_prev = np.argmax(scores, axis=0)
            dp[t] = scores[best_prev, np.arange(k)] + log_probs[t]
            back[t] = best_prev

        last = int(np.argmax(dp[n - 1]))
        path = [last]
        for t in range(n - 1, 0, -1):
            last = int(back[t, last])
            path.append(last)
        path.reverse()
        return [classes[i] for i in path]

    def predict(self, tokens: Sequence[str]) -> List[str]:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        if not tokens:
            return []
        feats = self._featurize_sentence(tokens)
        X = self.vectorizer.transform(feats)
        probs = self.clf.predict_proba(X)
        log_probs = np.log(np.clip(probs, 1e-12, 1.0))
        return self._viterbi_decode(log_probs)

    def predict_batch(self, sentences: Sequence[Sequence[str]]) -> List[List[str]]:
        return [self.predict(toks) for toks in sentences]

    def predict_text(self, text: str) -> Tuple[List[Tuple[str, int, int]], List[str], List[Dict]]:
        """Tokenize raw text, predict BIO tags, and return character-offset entity dicts."""
        tok_offsets = tokenize_with_offsets(text, split_postpositions=True)
        if not tok_offsets:
            return [], [], []
        tokens = [t for t, _, _ in tok_offsets]
        tags = self.predict(tokens)
        entities: List[Dict] = []
        for sp in extract_spans(tags):
            char_start = tok_offsets[sp.start][1]
            char_end = tok_offsets[sp.end - 1][2]
            entities.append(
                {
                    "text": text[char_start:char_end],
                    "label": sp.label,
                    "start": char_start,
                    "end": char_end,
                }
            )
        return tok_offsets, tags, entities

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: str | Path) -> "NepaliSequenceTagger":
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
