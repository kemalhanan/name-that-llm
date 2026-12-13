"""Prefit 4-view 236k-row LinearSVC member (``document-svc-07nov``), adapted from
``lightningv08/ntl-olmo2-native24-final-inference-assets`` and ``ntl660_readout.py``.

Self-contained module (stdlib, numpy, scipy, sklearn only) copied into the submission notebook by
``kaggle_notebook.py``. Scores 4,000 test passages in <10 s on CPU using the prefit char/word/
shape/small TF-IDF vocabularies, IDF weights, and LinearSVC readout weights (``readout.npz``).
"""

import json
from pathlib import Path
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

DOCSVC_FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "while",
        "although",
        "because",
        "as",
        "so",
        "than",
        "that",
        "which",
        "who",
        "whom",
        "whose",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "theirs",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "i",
        "me",
        "my",
        "mine",
        "in",
        "on",
        "at",
        "to",
        "from",
        "with",
        "without",
        "for",
        "of",
        "by",
        "over",
        "under",
        "between",
        "through",
        "into",
        "about",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "not",
        "no",
        "nor",
        "all",
        "any",
        "some",
        "each",
        "every",
        "both",
        "either",
        "neither",
        "other",
        "another",
        "such",
        "only",
        "also",
        "just",
        "very",
        "too",
        "more",
        "most",
        "less",
        "least",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "what",
        "whether",
        "then",
        "now",
        "still",
        "yet",
        "even",
        "much",
        "many",
        "few",
        "little",
    ]
)


def _docsvc_shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def _docsvc_small_view(text: str) -> str:
    return " ".join(
        t.lower() if t.lower() in DOCSVC_FUNCTION_WORDS or not t.isalnum() else "CONTENT"
        for t in re.findall(r"\w+|[^\w\s]", text)
    )


def _docsvc_prepare(texts: list[str], view: str) -> list[str]:
    if view == "shape":
        return [_docsvc_shape_view(t) for t in texts]
    if view in ("small", "function"):
        return [_docsvc_small_view(t) for t in texts]
    return texts


def _docsvc_vectorizer(view: str, lo: int, hi: int, vocab_list: list[str], idf: np.ndarray):
    vocab = {tok: i for i, tok in enumerate(vocab_list)}
    if view in ("char", "shape"):
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(lo, hi),
            lowercase=False,
            sublinear_tf=True,
            vocabulary=vocab,
            dtype=np.float32,
        )
    elif view in ("small", "function"):
        vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            ngram_range=(lo, hi),
            lowercase=False,
            sublinear_tf=True,
            vocabulary=vocab,
            dtype=np.float32,
        )
    else:
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(lo, hi),
            lowercase=True,
            sublinear_tf=True,
            vocabulary=vocab,
            dtype=np.float32,
        )
    vec.idf_ = np.asarray(idf, dtype=np.float64)
    return vec


def score_docsvc(asset_dir: str | Path, texts, classes) -> np.ndarray:
    """Compute ``(len(texts), len(classes))`` raw LinearSVC decision scores from ``asset_dir``."""
    root = Path(asset_dir)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    labels = list(meta["labels"])
    order = [labels.index(c) for c in list(classes)]
    raw_texts = [str(t) if t is not None else "" for t in texts]
    blocks = []
    for view, lo, hi, _max_f, weight in meta["views"]:
        vocab = json.loads((root / f"{view}-vocabulary.json").read_text(encoding="utf-8"))
        idf = np.load(root / f"{view}-idf.npy")
        vec = _docsvc_vectorizer(view, int(lo), int(hi), vocab, idf)
        blocks.append(vec.transform(_docsvc_prepare(raw_texts, view)) * float(weight))
    X = hstack(blocks, format="csr")
    with np.load(root / "readout.npz", allow_pickle=False) as z:
        coef = z["coef"]
        intercept = z["intercept"]
    scores = np.asarray(X @ coef.T, dtype=np.float64) + np.asarray(intercept, dtype=np.float64)
    return scores[:, order]
