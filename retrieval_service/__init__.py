"""Production-oriented Jira & Confluence hybrid retrieval prototype."""

from .app import app, create_app
from .config import RetrievalConfig
from .corpus import CorpusLoader, InMemoryCorpusLoader, JsonlCorpusLoader, normalize_raw_document
from .dense import DenseIndex
from .fusion import HybridRetrievalPipeline
from .jira_key import JiraKeyDetector
from .models import DocumentRecord, HealthResponse, SearchRequest, SearchResponse, SearchResultItem
from .sparse import BM25Index

__all__ = [
    "BM25Index",
    "CorpusLoader",
    "DenseIndex",
    "DocumentRecord",
    "HealthResponse",
    "HybridRetrievalPipeline",
    "InMemoryCorpusLoader",
    "JiraKeyDetector",
    "JsonlCorpusLoader",
    "RetrievalConfig",
    "SearchRequest",
    "SearchResponse",
    "SearchResultItem",
    "app",
    "create_app",
    "normalize_raw_document",
]
