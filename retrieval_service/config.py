"""Configuration for the hybrid Jira-Confluence retrieval service."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_MODEL_ID = "Premvkmishraa/doctrail-embeddings"


def resolve_default_model_path(project_root: Path) -> str | Path:
    """Use the local fine-tuned checkpoint if present, else fall back to Hugging Face."""
    local_ckpt = project_root / "models" / "bge-small-jira-confluence"
    return local_ckpt if local_ckpt.is_dir() else DEFAULT_HF_MODEL_ID


@dataclass(frozen=True)
class RetrievalConfig:
    """Immutable configuration matching the validated best hybrid RRF experiment."""

    project_root: Path = DEFAULT_PROJECT_ROOT
    corpus_path: Path = DEFAULT_PROJECT_ROOT / "jira-confluence-embedding-dataset" / "data" / "source_documents.jsonl"
    model_path: str | Path = resolve_default_model_path(DEFAULT_PROJECT_ROOT)

    # Dense encoder settings
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    max_seq_length: int = 512
    encode_batch_size: int = 32
    device: Optional[str] = None  # None -> auto-detect CUDA if available, else CPU

    # BM25 parameters (matching eval_lib.BM25)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # Hybrid RRF parameters (validated best configuration)
    rrf_k: int = 20
    bm25_weight: float = 1.0
    dense_weight: float = 0.6
    bm25_positive_only: bool = True

    # Jira-key exact detection and boosting
    enable_jira_key_boost: bool = True
    jira_issue_key_boost: float = 0.15
    jira_key_mention_boost: float = 0.12

    # Serving defaults
    default_top_k: int = 10
    max_top_k: int = 100

    @classmethod
    def from_env(cls, project_root: Optional[Path] = None) -> "RetrievalConfig":
        """Create configuration with optional environment-variable overrides."""
        root = Path(project_root) if project_root else DEFAULT_PROJECT_ROOT
        corpus_env = os.getenv("RETRIEVAL_CORPUS_PATH")
        model_env = os.getenv("RETRIEVAL_MODEL_PATH")
        device_env = os.getenv("RETRIEVAL_DEVICE") or None
        boost_env = os.getenv("RETRIEVAL_ENABLE_JIRA_KEY_BOOST")

        return cls(
            project_root=root,
            corpus_path=Path(corpus_env) if corpus_env else root / "jira-confluence-embedding-dataset" / "data" / "source_documents.jsonl",
            model_path=model_env if model_env else resolve_default_model_path(root),
            device=device_env,
            enable_jira_key_boost=(boost_env.lower() != "false") if boost_env is not None else True,
        )
