"""Modular dense semantic retriever backed by the fine-tuned BGE-small checkpoint."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class DenseIndex:
    """In-memory dense vector index using normalized SentenceTransformer embeddings."""

    def __init__(
        self,
        model_path: str | Path,
        doc_texts: Sequence[str],
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        max_seq_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
        model: Optional[SentenceTransformer] = None,
    ) -> None:
        if not doc_texts:
            raise ValueError("Cannot build DenseIndex on an empty corpus.")

        self.model_path = str(model_path)
        self.query_prefix = query_prefix
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size

        if device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device
        self.device = resolved_device

        if model is not None:
            self.model = model
        else:
            self.model = SentenceTransformer(self.model_path, device=self.device)
        self.model.max_seq_length = self.max_seq_length
        self.model.eval()

        with torch.inference_mode():
            embeddings = self.model.encode(
                list(doc_texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        self.doc_embeddings = np.asarray(embeddings, dtype=np.float32)

    def rebuild(self, doc_texts: Sequence[str]) -> None:
        """Re-encode a new corpus without reloading the transformer checkpoint."""
        if not doc_texts:
            raise ValueError("Cannot rebuild DenseIndex on an empty corpus.")
        with torch.inference_mode():
            embeddings = self.model.encode(
                list(doc_texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        self.doc_embeddings = np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query with the BGE retrieval instruction prefix."""
        prefixed = f"{self.query_prefix}{query.strip()}"
        with torch.inference_mode():
            vec = self.model.encode(
                [prefixed],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return np.asarray(vec[0], dtype=np.float32)

    def score_all(self, query: str) -> np.ndarray:
        """Return cosine similarity scores against all corpus documents."""
        q_vec = self.encode_query(query)
        return (self.doc_embeddings @ q_vec).astype(np.float64)
