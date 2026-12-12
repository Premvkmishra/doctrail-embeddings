"""Exact Jira issue-key detection and boosting utilities."""
from __future__ import annotations

import re
from typing import Iterable, Optional

from .models import DocumentRecord

# Standard uppercase Jira issue key pattern, e.g. TST-5685, REL-1148, API-9019.
STRICT_JIRA_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]+-\d+)\b")
# Case-insensitive candidate pattern, only accepted if normalized upper key exists in corpus.
RELAXED_JIRA_KEY_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]+-\d+)\b")


def extract_strict_jira_keys(text: str) -> list[str]:
    """Return unique uppercase Jira keys in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in STRICT_JIRA_KEY_RE.findall(text):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


class JiraKeyDetector:
    """Detects Jira issue keys in queries and computes per-document exact-match boosts."""

    def __init__(
        self,
        documents: Iterable[DocumentRecord],
        issue_key_boost: float = 0.15,
        mention_boost: float = 0.12,
    ) -> None:
        self.issue_key_boost = issue_key_boost
        self.mention_boost = mention_boost

        self._doc_issue_keys: list[Optional[str]] = []
        self._doc_mentioned_keys: list[frozenset[str]] = []
        known: set[str] = set()

        for doc in documents:
            ik = doc.issue_key.upper() if doc.issue_key else None
            mentioned = frozenset(k.upper() for k in doc.mentioned_jira_keys)
            if ik:
                known.add(ik)
            known.update(mentioned)
            self._doc_issue_keys.append(ik)
            self._doc_mentioned_keys.append(mentioned)

        self.known_keys: frozenset[str] = frozenset(known)

    def detect_query_keys(self, query: str) -> list[str]:
        """Detect Jira keys in a query without false positives on tokens like 'qa-02'.

        Uppercase keys matching `[A-Z][A-Z0-9]+-\\d+` are always detected.
        Lowercase/mixed-case keys are detected only when their uppercase form exists
        in the indexed corpus keys.
        """
        seen: set[str] = set()
        ordered: list[str] = []

        for key in STRICT_JIRA_KEY_RE.findall(query):
            if key not in seen:
                seen.add(key)
                ordered.append(key)

        for candidate in RELAXED_JIRA_KEY_RE.findall(query):
            upper = candidate.upper()
            if upper in self.known_keys and upper not in seen:
                seen.add(upper)
                ordered.append(upper)

        return ordered

    def score_document(
        self, doc_idx: int, query_keys: set[str]
    ) -> tuple[float, Optional[str], list[str]]:
        """Return (boost, match_type, matched_keys) for a document index."""
        if not query_keys:
            return 0.0, None, []

        issue_key = self._doc_issue_keys[doc_idx]
        if issue_key and issue_key in query_keys:
            return self.issue_key_boost, "issue_key", [issue_key]

        mentioned = self._doc_mentioned_keys[doc_idx]
        overlap = sorted(mentioned & query_keys)
        if overlap:
            return self.mention_boost, "text_mention", overlap

        return 0.0, None, []
