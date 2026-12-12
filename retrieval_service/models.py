"""Pydantic schemas for documents, search requests, results, explanations, and health checks."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


SourceType = Literal["jira", "confluence"]


class DocumentRecord(BaseModel):
    """Normalized representation of a Jira ticket or Confluence section."""

    document_id: str
    source_type: SourceType
    issue_key: Optional[str] = None
    title: str
    embedding_text: str
    project_key: Optional[str] = None
    space_key: Optional[str] = None
    status: Optional[str] = None
    domain_category: Optional[str] = None
    related_issue_ids: list[str] = Field(default_factory=list)
    mentioned_jira_keys: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalExplanation(BaseModel):
    """Structured explanation of why a document was retrieved and ranked."""

    summary: str
    reasons: list[str]
    matched_jira_keys: list[str] = Field(default_factory=list)
    jira_key_match_type: Optional[Literal["issue_key", "text_mention"]] = None
    matched_terms: list[str] = Field(default_factory=list)
    bm25_rank: int
    bm25_contributed: bool
    bm25_rrf_contribution: float
    semantic_rank: int
    dense_rrf_contribution: float
    jira_key_boost: float


class SearchResultItem(BaseModel):
    """Single retrieved result returned by the search endpoint."""

    document_id: str
    issue_key: Optional[str] = None
    title: str
    source_type: SourceType
    semantic_score: float
    bm25_score: float
    rrf_score: float
    jira_key_boost: float = 0.0
    final_score: float
    rank: int
    explanation: str
    explanation_details: RetrievalExplanation
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    """POST /search request payload."""

    query: str = Field(..., min_length=1, description="User search query")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results to return")
    source_type: Optional[SourceType] = Field(
        default=None, description="Optional filter: 'jira' or 'confluence'"
    )
    enable_jira_key_boost: Optional[bool] = Field(
        default=None,
        description="Override exact Jira-key detection and boosting (defaults to service config)",
    )

    @field_validator("query")
    @classmethod
    def validate_non_whitespace_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace only.")
        return stripped


class SearchResponse(BaseModel):
    """Response payload for /search."""

    query: str
    top_k: int
    total_candidates: int
    detected_jira_keys: list[str] = Field(default_factory=list)
    jira_key_boost_applied: bool
    latency_ms: float
    config: dict[str, Any]
    results: list[SearchResultItem]


class HealthResponse(BaseModel):
    """Service health and readiness payload."""

    status: Literal["ok", "degraded", "initializing"]
    ready: bool
    corpus_size: int
    jira_documents: int
    confluence_documents: int
    model_path: str
    device: str
    rrf_k: int
    bm25_weight: float
    dense_weight: float
    enable_jira_key_boost: bool
    uptime_seconds: float
