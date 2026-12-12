"""FastAPI retrieval service for hybrid Jira and Confluence search."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query

from .config import RetrievalConfig
from .corpus import CorpusLoader
from .fusion import HybridRetrievalPipeline
from .models import (
    DocumentRecord,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SourceType,
)


def create_app(
    config: Optional[RetrievalConfig] = None,
    corpus_loader: Optional[CorpusLoader] = None,
    pipeline: Optional[HybridRetrievalPipeline] = None,
) -> FastAPI:
    """Create and configure the FastAPI retrieval application."""
    cfg = config or RetrievalConfig.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.started_at = time.monotonic()
        if pipeline is not None:
            application.state.pipeline = pipeline
        else:
            application.state.pipeline = HybridRetrievalPipeline(
                config=cfg,
                corpus_loader=corpus_loader,
            )
        yield

    application = FastAPI(
        title="Jira-Confluence Hybrid Retrieval Service",
        description=(
            "Production-oriented hybrid retrieval prototype combining fine-tuned "
            "BAAI/bge-small-en-v1.5 dense embeddings, BM25 sparse retrieval, "
            "Reciprocal Rank Fusion (k=20, w_bm25=1.0, w_dense=0.6), and exact Jira-key boosting."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    def _get_pipeline() -> HybridRetrievalPipeline:
        active: Optional[HybridRetrievalPipeline] = getattr(application.state, "pipeline", None)
        if active is None:
            raise HTTPException(status_code=503, detail="Retrieval pipeline is still initializing.")
        return active

    @application.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @application.get("/health/ready", response_model=HealthResponse)
    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active: Optional[HybridRetrievalPipeline] = getattr(application.state, "pipeline", None)
        started_at: float = getattr(application.state, "started_at", time.monotonic())
        uptime = max(0.0, time.monotonic() - started_at)
        if active is None:
            return HealthResponse(
                status="initializing",
                ready=False,
                corpus_size=0,
                jira_documents=0,
                confluence_documents=0,
                model_path=str(cfg.model_path),
                device=cfg.device or "auto",
                rrf_k=cfg.rrf_k,
                bm25_weight=cfg.bm25_weight,
                dense_weight=cfg.dense_weight,
                enable_jira_key_boost=cfg.enable_jira_key_boost,
                uptime_seconds=round(uptime, 3),
            )
        return HealthResponse(
            status="ok",
            ready=True,
            corpus_size=len(active.documents),
            jira_documents=active.jira_count,
            confluence_documents=active.confluence_count,
            model_path=str(active.config.model_path),
            device=active.dense_index.device,
            rrf_k=active.config.rrf_k,
            bm25_weight=active.config.bm25_weight,
            dense_weight=active.config.dense_weight,
            enable_jira_key_boost=active.config.enable_jira_key_boost,
            uptime_seconds=round(uptime, 3),
        )

    @application.post("/search", response_model=SearchResponse)
    def search_post(request: SearchRequest) -> SearchResponse:
        active = _get_pipeline()
        return active.search(
            query=request.query,
            top_k=request.top_k,
            source_type=request.source_type,
            enable_jira_key_boost=request.enable_jira_key_boost,
        )

    @application.get("/search", response_model=SearchResponse)
    def search_get(
        q: str = Query(..., min_length=1, description="User search query"),
        top_k: int = Query(default=10, ge=1, le=100),
        source_type: Optional[SourceType] = Query(default=None),
        enable_jira_key_boost: Optional[bool] = Query(default=None),
    ) -> SearchResponse:
        if not q.strip():
            raise HTTPException(status_code=422, detail="Query parameter 'q' must not be blank.")
        active = _get_pipeline()
        return active.search(
            query=q,
            top_k=top_k,
            source_type=source_type,
            enable_jira_key_boost=enable_jira_key_boost,
        )

    @application.get("/documents/{document_id}", response_model=DocumentRecord)
    def get_document(document_id: str) -> DocumentRecord:
        active = _get_pipeline()
        doc = active.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        return doc

    @application.get("/stats")
    def stats() -> dict[str, Any]:
        active = _get_pipeline()
        return {
            "corpus_source": active.corpus_loader.source_name,
            "corpus_size": len(active.documents),
            "jira_documents": active.jira_count,
            "confluence_documents": active.confluence_count,
            "known_jira_keys": len(active.jira_key_detector.known_keys),
            "embedding_shape": list(active.dense_index.doc_embeddings.shape),
            "device": active.dense_index.device,
            "model_path": str(active.config.model_path),
            "rrf_k": active.config.rrf_k,
            "bm25_weight": active.config.bm25_weight,
            "dense_weight": active.config.dense_weight,
            "bm25_positive_only": active.config.bm25_positive_only,
            "enable_jira_key_boost": active.config.enable_jira_key_boost,
        }

    return application


app = create_app()
