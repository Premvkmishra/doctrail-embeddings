"""Modular BM25 sparse retriever with fast inverted-index scoring."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Sequence

import numpy as np


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer matching eval_lib._tok."""
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25 index matching eval_lib.BM25 parameters and scoring exactly."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        if not texts:
            raise ValueError("Cannot build BM25Index on an empty corpus.")
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)

        tokenized_docs = [tokenize(t) for t in texts]
        doc_lengths = np.array([len(d) for d in tokenized_docs], dtype=np.float64)
        self.avg_doc_len = float(doc_lengths.mean()) if self.n_docs else 1.0
        if self.avg_doc_len == 0.0:
            self.avg_doc_len = 1.0

        # Build document frequencies and per-term postings
        term_doc_tfs: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for term, tf in counts.items():
                term_doc_tfs[term].append((doc_idx, tf))

        self.idf: dict[str, float] = {}
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.doc_term_scores: list[dict[str, float]] = [{} for _ in range(self.n_docs)]

        norm_factors = 1.0 - b + b * (doc_lengths / self.avg_doc_len)

        for term, doc_tf_list in term_doc_tfs.items():
            df = len(doc_tf_list)
            idf_val = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self.idf[term] = idf_val

            indices = np.array([item[0] for item in doc_tf_list], dtype=np.int32)
            tfs = np.array([item[1] for item in doc_tf_list], dtype=np.float64)
            weights = idf_val * tfs * (k1 + 1.0) / (tfs + k1 * norm_factors[indices])
            self.postings[term] = (indices, weights)

            for doc_idx, weight in zip(indices.tolist(), weights.tolist()):
                self.doc_term_scores[doc_idx][term] = weight

    def score_all(self, query: str) -> np.ndarray:
        """Compute BM25 scores for all corpus documents."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        seen: set[str] = set()
        for term in tokenize(query):
            if term in seen:
                continue
            seen.add(term)
            posting = self.postings.get(term)
            if posting is None:
                continue
            indices, weights = posting
            scores[indices] += weights
        return scores

    def explain_terms(self, query: str, doc_idx: int, limit: int = 8) -> list[tuple[str, float]]:
        """Return matched query tokens sorted by BM25 contribution for a document."""
        doc_terms = self.doc_term_scores[doc_idx]
        matched: list[tuple[str, float]] = []
        seen: set[str] = set()
        for term in tokenize(query):
            if term in seen:
                continue
            seen.add(term)
            val = doc_terms.get(term)
            if val:
                matched.append((term, val))
        matched.sort(key=lambda x: (-x[1], x[0]))
        return matched[:limit]
