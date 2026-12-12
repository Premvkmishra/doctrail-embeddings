"""Modular Hybrid RRF retrieval pipeline combining BM25, fine-tuned BGE-small, and Jira-key boosting."""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from .config import RetrievalConfig
from .corpus import CorpusLoader, InMemoryCorpusLoader, JsonlCorpusLoader
from .dense import DenseIndex
from .jira_key import JiraKeyDetector
from .models import (
    DocumentRecord,
    RetrievalExplanation,
    SearchResponse,
    SearchResultItem,
    SourceType,
)
from .sparse import BM25Index


class HybridRetrievalPipeline:
    """End-to-end modular retrieval pipeline with swappable corpus sources."""

    def __init__(
        self,
        config: Optional[RetrievalConfig] = None,
        corpus_loader: Optional[CorpusLoader] = None,
        dense_index: Optional[DenseIndex] = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.corpus_loader: CorpusLoader = corpus_loader or JsonlCorpusLoader(self.config.corpus_path)

        self.documents: list[DocumentRecord] = self.corpus_loader.load()
        if not self.documents:
            raise ValueError(f"Corpus loaded from {self.corpus_loader.source_name} is empty.")

        self._doc_by_id: dict[str, DocumentRecord] = {d.document_id: d for d in self.documents}
        self._doc_texts: list[str] = [d.embedding_text for d in self.documents]

        self.bm25_index = BM25Index(
            self._doc_texts,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
        )
        if dense_index is not None:
            self.dense_index = dense_index
        else:
            self.dense_index = DenseIndex(
                model_path=self.config.model_path,
                doc_texts=self._doc_texts,
                query_prefix=self.config.query_prefix,
                max_seq_length=self.config.max_seq_length,
                batch_size=self.config.encode_batch_size,
                device=self.config.device,
            )
        self.jira_key_detector = JiraKeyDetector(
            self.documents,
            issue_key_boost=self.config.jira_issue_key_boost,
            mention_boost=self.config.jira_key_mention_boost,
        )

        self.jira_count = sum(1 for d in self.documents if d.source_type == "jira")
        self.confluence_count = sum(1 for d in self.documents if d.source_type == "confluence")

    def reload_corpus(self, corpus_loader: CorpusLoader) -> None:
        """Swap in a new Jira/Confluence corpus without reloading the BGE model weights."""
        self.corpus_loader = corpus_loader
        self.documents = self.corpus_loader.load()
        if not self.documents:
            raise ValueError(f"Corpus loaded from {self.corpus_loader.source_name} is empty.")

        self._doc_by_id = {d.document_id: d for d in self.documents}
        self._doc_texts = [d.embedding_text for d in self.documents]

        self.bm25_index = BM25Index(
            self._doc_texts,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
        )
        self.dense_index.rebuild(self._doc_texts)
        self.jira_key_detector = JiraKeyDetector(
            self.documents,
            issue_key_boost=self.config.jira_issue_key_boost,
            mention_boost=self.config.jira_key_mention_boost,
        )
        self.jira_count = sum(1 for d in self.documents if d.source_type == "jira")
        self.confluence_count = sum(1 for d in self.documents if d.source_type == "confluence")

    def reload_from_documents(self, documents: list[DocumentRecord] | list[dict[str, Any]], name: str = "custom") -> None:
        """Convenience wrapper to replace the indexed corpus from in-memory records."""
        self.reload_corpus(InMemoryCorpusLoader(documents, name=name))

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        """Return a normalized document record by document_id."""
        return self._doc_by_id.get(document_id)

    def _compute_scores(
        self,
        query: str,
        enable_jira_key_boost: bool,
    ) -> dict[str, Any]:
        """Compute dense, BM25, RRF, and Jira-key boost vectors across the corpus."""
        n_docs = len(self.documents)
        bm25_scores = self.bm25_index.score_all(query)
        dense_scores = self.dense_index.score_all(query)

        dense_order = np.argsort(-dense_scores, kind="stable")
        dense_ranks = np.empty(n_docs, dtype=np.int64)
        dense_ranks[dense_order] = np.arange(1, n_docs + 1, dtype=np.int64)

        bm25_order = np.argsort(-bm25_scores, kind="stable")
        bm25_ranks = np.empty(n_docs, dtype=np.int64)
        bm25_ranks[bm25_order] = np.arange(1, n_docs + 1, dtype=np.int64)

        k = self.config.rrf_k
        dense_rrf = self.config.dense_weight / (k + dense_ranks.astype(np.float64))
        if self.config.bm25_positive_only:
            bm25_contributed = bm25_scores > 0.0
            bm25_rrf = np.where(
                bm25_contributed,
                self.config.bm25_weight / (k + bm25_ranks.astype(np.float64)),
                0.0,
            )
        else:
            bm25_contributed = np.ones(n_docs, dtype=bool)
            bm25_rrf = self.config.bm25_weight / (k + bm25_ranks.astype(np.float64))

        base_rrf = dense_rrf + bm25_rrf

        detected_keys = self.jira_key_detector.detect_query_keys(query)
        boosts = np.zeros(n_docs, dtype=np.float64)
        match_meta: dict[int, tuple[Optional[str], list[str]]] = {}

        boost_applied = bool(enable_jira_key_boost and detected_keys)
        if boost_applied:
            key_set = set(detected_keys)
            for idx in range(n_docs):
                boost, match_type, matched_keys = self.jira_key_detector.score_document(idx, key_set)
                if boost > 0.0:
                    boosts[idx] = boost
                    match_meta[idx] = (match_type, matched_keys)

        final_scores = base_rrf + boosts
        return {
            "bm25_scores": bm25_scores,
            "dense_scores": dense_scores,
            "bm25_ranks": bm25_ranks,
            "dense_ranks": dense_ranks,
            "bm25_contributed": bm25_contributed,
            "bm25_rrf": bm25_rrf,
            "dense_rrf": dense_rrf,
            "base_rrf": base_rrf,
            "boosts": boosts,
            "final_scores": final_scores,
            "detected_keys": detected_keys,
            "boost_applied": boost_applied,
            "match_meta": match_meta,
        }

    def _build_explanation(
        self,
        doc: DocumentRecord,
        doc_idx: int,
        query: str,
        scores_bundle: dict[str, Any],
    ) -> RetrievalExplanation:
        """Construct a transparent, grounded explanation for a retrieved document."""
        bm25_score = float(scores_bundle["bm25_scores"][doc_idx])
        semantic_score = float(scores_bundle["dense_scores"][doc_idx])
        bm25_rank = int(scores_bundle["bm25_ranks"][doc_idx])
        dense_rank = int(scores_bundle["dense_ranks"][doc_idx])
        bm25_contributed = bool(scores_bundle["bm25_contributed"][doc_idx])
        bm25_rrf = float(scores_bundle["bm25_rrf"][doc_idx])
        dense_rrf = float(scores_bundle["dense_rrf"][doc_idx])
        jira_boost = float(scores_bundle["boosts"][doc_idx])

        match_type, matched_keys = scores_bundle["match_meta"].get(doc_idx, (None, []))
        matched_terms_pairs = self.bm25_index.explain_terms(query, doc_idx, limit=6)
        matched_terms = [t for t, _ in matched_terms_pairs]

        reasons: list[str] = []
        if match_type == "issue_key":
            reasons.append(
                f"Exact Jira issue key match ({', '.join(matched_keys)}) boosted score by +{jira_boost:.4f}."
            )
        elif match_type == "text_mention":
            reasons.append(
                f"Exact reference to Jira key ({', '.join(matched_keys)}) in {doc.source_type} content boosted score by +{jira_boost:.4f}."
            )

        if bm25_contributed:
            term_preview = ", ".join(matched_terms) if matched_terms else "query tokens"
            reasons.append(
                f"BM25 lexical match (score={bm25_score:.3f}, rank #{bm25_rank}, RRF +{bm25_rrf:.4f}) on: {term_preview}."
            )
        else:
            reasons.append(
                "No direct BM25 keyword overlap (score=0.000); surfaced by dense semantic similarity."
            )

        reasons.append(
            f"Fine-tuned BGE semantic similarity={semantic_score:.4f} (rank #{dense_rank}, RRF +{dense_rrf:.4f})."
        )

        if doc.source_type == "confluence" and match_type == "text_mention":
            reasons.append(
                f"Cross-document Confluence guide linked to Jira issue {', '.join(matched_keys)}."
            )
        elif doc.source_type == "jira" and doc.issue_key and not match_type and scores_bundle["detected_keys"]:
            reasons.append(
                f"Jira ticket {doc.issue_key} retrieved by combined lexical/semantic relevance."
            )

        summary = " ".join(reasons)
        return RetrievalExplanation(
            summary=summary,
            reasons=reasons,
            matched_jira_keys=matched_keys,
            jira_key_match_type=match_type,  # type: ignore[arg-type]
            matched_terms=matched_terms,
            bm25_rank=bm25_rank,
            bm25_contributed=bm25_contributed,
            bm25_rrf_contribution=round(bm25_rrf, 6),
            semantic_rank=dense_rank,
            dense_rrf_contribution=round(dense_rrf, 6),
            jira_key_boost=round(jira_boost, 6),
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        source_type: Optional[SourceType] = None,
        enable_jira_key_boost: Optional[bool] = None,
    ) -> SearchResponse:
        """Execute hybrid retrieval and return ranked top-k results with explanations."""
        stripped = query.strip()
        if not stripped:
            raise ValueError("Query must not be empty.")

        k_out = top_k if top_k is not None else self.config.default_top_k
        k_out = max(1, min(k_out, self.config.max_top_k))
        use_boost = (
            self.config.enable_jira_key_boost
            if enable_jira_key_boost is None
            else enable_jira_key_boost
        )

        t0 = time.perf_counter()
        bundle = self._compute_scores(stripped, enable_jira_key_boost=use_boost)

        if source_type is not None:
            candidate_indices = np.array(
                [i for i, d in enumerate(self.documents) if d.source_type == source_type],
                dtype=np.int64,
            )
        else:
            candidate_indices = np.arange(len(self.documents), dtype=np.int64)

        if len(candidate_indices) == 0:
            top_indices = np.array([], dtype=np.int64)
        else:
            cand_scores = bundle["final_scores"][candidate_indices]
            local_order = np.argsort(-cand_scores, kind="stable")[:k_out]
            top_indices = candidate_indices[local_order]

        results: list[SearchResultItem] = []
        for rank_idx, doc_idx_np in enumerate(top_indices, start=1):
            doc_idx = int(doc_idx_np)
            doc = self.documents[doc_idx]
            explanation = self._build_explanation(doc, doc_idx, stripped, bundle)
            results.append(
                SearchResultItem(
                    document_id=doc.document_id,
                    issue_key=doc.issue_key,
                    title=doc.title,
                    source_type=doc.source_type,
                    semantic_score=round(float(bundle["dense_scores"][doc_idx]), 6),
                    bm25_score=round(float(bundle["bm25_scores"][doc_idx]), 6),
                    rrf_score=round(float(bundle["base_rrf"][doc_idx]), 6),
                    jira_key_boost=round(float(bundle["boosts"][doc_idx]), 6),
                    final_score=round(float(bundle["final_scores"][doc_idx]), 6),
                    rank=rank_idx,
                    explanation=explanation.summary,
                    explanation_details=explanation,
                    metadata=doc.metadata,
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResponse(
            query=stripped,
            top_k=k_out,
            total_candidates=int(len(candidate_indices)),
            detected_jira_keys=bundle["detected_keys"],
            jira_key_boost_applied=bundle["boost_applied"],
            latency_ms=round(latency_ms, 3),
            config={
                "rrf_k": self.config.rrf_k,
                "bm25_weight": self.config.bm25_weight,
                "dense_weight": self.config.dense_weight,
                "bm25_positive_only": self.config.bm25_positive_only,
                "enable_jira_key_boost": use_boost,
                "jira_issue_key_boost": self.config.jira_issue_key_boost,
                "jira_key_mention_boost": self.config.jira_key_mention_boost,
            },
            results=results,
        )
