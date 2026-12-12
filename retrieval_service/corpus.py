"""Modular corpus loading and normalization for Jira and Confluence documents."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable, Sequence

from .jira_key import extract_strict_jira_keys
from .models import DocumentRecord, SourceType


def _extract_title(raw: dict[str, Any], source_type: SourceType) -> str:
    """Derive a clean human-readable title for Jira or Confluence records."""
    if source_type == "jira":
        return str(
            raw.get("summary")
            or raw.get("title")
            or raw.get("issue_key")
            or raw["document_id"]
        ).strip()

    page_title = (raw.get("page_title") or raw.get("title") or "").strip()
    section_heading = (raw.get("section_heading") or "").strip()
    if page_title and section_heading:
        return f"{page_title} > {section_heading}"
    return page_title or section_heading or str(raw["document_id"])


def _build_embedding_text(raw: dict[str, Any], source_type: SourceType, title: str) -> str:
    """Use precomputed embedding_text if present, or synthesize one from raw fields.

    Synthesizing when absent ensures real Jira/Confluence API exports work seamlessly
    without needing dataset-specific preprocessing.
    """
    existing = raw.get("embedding_text")
    if isinstance(existing, str) and existing.strip():
        return existing

    if source_type == "jira":
        parts: list[str] = []
        header_bits = [
            str(raw[k])
            for k in ("issue_key", "issue_type", "status", "priority")
            if raw.get(k)
        ]
        if header_bits:
            parts.append(" | ".join(header_bits))
        parts.append(f"Summary: {title}")
        if raw.get("description"):
            parts.append(f"Description: {raw['description']}")
        if raw.get("components"):
            comps = ", ".join(str(c) for c in raw["components"])
            parts.append(f"Components: {comps}")
        if raw.get("environment"):
            parts.append(f"Environment: {raw['environment']}")
        if raw.get("root_cause"):
            parts.append(f"Root cause: {raw['root_cause']}")
        if raw.get("resolution") or raw.get("resolution_notes"):
            res = ". ".join(
                str(x) for x in (raw.get("resolution"), raw.get("resolution_notes")) if x
            )
            parts.append(f"Resolution: {res}")
        if raw.get("comments"):
            comment_strs = []
            for c in raw["comments"]:
                if isinstance(c, dict):
                    author = c.get("author", "user")
                    body = c.get("body", "")
                    if body:
                        comment_strs.append(f"{author}: {body}")
                elif isinstance(c, str) and c.strip():
                    comment_strs.append(c.strip())
            if comment_strs:
                parts.append("Comments: " + " / ".join(comment_strs))
        return "\n".join(parts)

    section_content = raw.get("section_content") or raw.get("content") or raw.get("body") or ""
    if section_content:
        return f"{title}\n{section_content}"
    return title


def normalize_raw_document(raw: dict[str, Any]) -> DocumentRecord:
    """Normalize a raw JSON object (synthetic dataset or real Jira/Confluence export)."""
    raw_type = str(raw.get("document_type") or raw.get("source_type") or "").lower().strip()
    if raw_type not in ("jira", "confluence"):
        if raw.get("issue_key") or raw.get("project_key"):
            raw_type = "jira"
        elif raw.get("page_id") or raw.get("space_key") or raw.get("page_title"):
            raw_type = "confluence"
        else:
            raise ValueError(f"Cannot infer source_type for document {raw.get('document_id')}")
    source_type: SourceType = raw_type  # type: ignore[assignment]

    document_id = str(raw["document_id"])
    issue_key = raw.get("issue_key")
    if isinstance(issue_key, str):
        issue_key = issue_key.strip() or None

    title = _extract_title(raw, source_type)
    embedding_text = _build_embedding_text(raw, source_type, title)

    mentioned_keys = extract_strict_jira_keys(embedding_text)
    if issue_key and issue_key not in mentioned_keys:
        mentioned_keys = [issue_key] + mentioned_keys

    # Collect lightweight metadata useful for explanations and filtering
    metadata_keys = (
        "project_key",
        "space_key",
        "page_id",
        "page_title",
        "section_heading",
        "parent_page_title",
        "issue_type",
        "priority",
        "status",
        "resolution",
        "components",
        "labels",
        "tags",
        "environment",
        "last_updated",
        "created",
        "document_status",
        "domain_category",
    )
    metadata = {k: raw[k] for k in metadata_keys if k in raw and raw[k] is not None}

    return DocumentRecord(
        document_id=document_id,
        source_type=source_type,
        issue_key=issue_key,
        title=title,
        embedding_text=embedding_text,
        project_key=raw.get("project_key"),
        space_key=raw.get("space_key"),
        status=raw.get("status") or raw.get("document_status"),
        domain_category=raw.get("domain_category"),
        related_issue_ids=list(raw.get("related_issue_ids") or []),
        mentioned_jira_keys=mentioned_keys,
        metadata=metadata,
    )


class CorpusLoader(ABC):
    """Abstract interface for loading documents from any Jira/Confluence source."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable identifier for this corpus source."""

    @abstractmethod
    def load(self) -> list[DocumentRecord]:
        """Load and normalize all documents in the corpus."""


class JsonlCorpusLoader(CorpusLoader):
    """Loads Jira and Confluence documents from a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def source_name(self) -> str:
        return f"jsonl:{self.path}"

    def load(self) -> list[DocumentRecord]:
        if not self.path.exists():
            raise FileNotFoundError(f"Corpus file not found: {self.path}")
        records: list[DocumentRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                records.append(normalize_raw_document(raw))
        return records


class InMemoryCorpusLoader(CorpusLoader):
    """Adapter for programmatic or live API-fetched Jira/Confluence documents."""

    def __init__(
        self,
        documents: Sequence[DocumentRecord | dict[str, Any]],
        name: str = "in-memory",
    ) -> None:
        self._name = name
        self._documents: list[DocumentRecord] = [
            d if isinstance(d, DocumentRecord) else normalize_raw_document(d)
            for d in documents
        ]

    @property
    def source_name(self) -> str:
        return self._name

    def load(self) -> list[DocumentRecord]:
        return list(self._documents)


def load_documents_from_iterable(items: Iterable[DocumentRecord | dict[str, Any]]) -> list[DocumentRecord]:
    """Convenience helper to normalize an iterable of raw or normalized docs."""
    return [
        d if isinstance(d, DocumentRecord) else normalize_raw_document(d)
        for d in items
    ]
