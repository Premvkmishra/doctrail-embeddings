"""Comprehensive tests for the production-oriented hybrid retrieval prototype."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import eval_lib as E  # noqa: E402
from retrieval_service import (  # noqa: E402
    BM25Index,
    HybridRetrievalPipeline,
    InMemoryCorpusLoader,
    RetrievalConfig,
    create_app,
)


DATA_FILE = Path(E.default_data_dir(str(PROJECT_ROOT))) / "source_documents.jsonl"


@pytest.fixture(scope="module")
def pipeline() -> HybridRetrievalPipeline:
    if not DATA_FILE.is_file():
        pytest.skip("Local dataset not present (excluded from GitHub release; see README.md).")
    cfg = RetrievalConfig(project_root=PROJECT_ROOT)
    return HybridRetrievalPipeline(config=cfg)


@pytest.fixture(scope="module")
def client(pipeline: HybridRetrievalPipeline) -> TestClient:
    app = create_app(config=pipeline.config, pipeline=pipeline)
    with TestClient(app) as tc:
        yield tc


def test_health_and_stats_endpoints(client: TestClient) -> None:
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive"}

    for path in ("/health", "/health/ready"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ready"] is True
        assert body["corpus_size"] == 675
        assert body["jira_documents"] == 395
        assert body["confluence_documents"] == 280
        assert body["rrf_k"] == 20
        assert body["bm25_weight"] == 1.0
        assert body["dense_weight"] == 0.6

    stats = client.get("/stats")
    assert stats.status_code == 200
    sbody = stats.json()
    assert sbody["corpus_size"] == 675
    assert sbody["embedding_shape"] == [675, 384]


def test_search_schema_and_top10_fields(client: TestClient) -> None:
    resp = client.post("/search", json={"query": "Redis connection pool timeout", "top_k": 10})
    assert resp.status_code == 200
    data = resp.json()

    assert data["top_k"] == 10
    assert len(data["results"]) == 10
    assert data["latency_ms"] >= 0.0

    expected_ranks = list(range(1, 11))
    assert [r["rank"] for r in data["results"]] == expected_ranks

    for item in data["results"]:
        assert item["document_id"]
        assert item["title"]
        assert item["source_type"] in ("jira", "confluence")
        if item["source_type"] == "jira":
            assert item["issue_key"] is not None
        else:
            assert item["issue_key"] is None
        assert isinstance(item["semantic_score"], float)
        assert isinstance(item["bm25_score"], float)
        assert isinstance(item["rrf_score"], float)
        assert isinstance(item["final_score"], float)
        assert isinstance(item["explanation"], str) and len(item["explanation"]) > 20
        details = item["explanation_details"]
        assert details["semantic_rank"] >= 1
        assert details["bm25_rank"] >= 1
        assert len(details["reasons"]) >= 2

    # GET /search parity
    get_resp = client.get("/search", params={"q": "Redis connection pool timeout", "top_k": 10})
    assert get_resp.status_code == 200
    assert [r["document_id"] for r in get_resp.json()["results"]] == [
        r["document_id"] for r in data["results"]
    ]


def test_exact_jira_key_detection_and_boosting(client: TestClient) -> None:
    # Exact key TST-5685
    resp = client.post("/search", json={"query": "TST-5685", "top_k": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_jira_keys"] == ["TST-5685"]
    assert data["jira_key_boost_applied"] is True

    top_docs = data["results"]
    assert top_docs[0]["document_id"] == "JIRA_000268"
    assert top_docs[0]["issue_key"] == "TST-5685"
    assert top_docs[0]["jira_key_boost"] > 0.0
    assert "TST-5685" in top_docs[0]["explanation"]
    assert any(r["document_id"] == "CONFLUENCE_000158" for r in top_docs[:2])

    # Lowercase Jira key should still match corpus keys
    resp_lower = client.post("/search", json={"query": "root cause of tst-5685", "top_k": 5})
    assert resp_lower.status_code == 200
    d_lower = resp_lower.json()
    assert d_lower["detected_jira_keys"] == ["TST-5685"]
    assert d_lower["results"][0]["document_id"] == "JIRA_000268"

    # Non-key environment identifier like 'qa-02' must NOT trigger Jira-key detection
    resp_env = client.post(
        "/search",
        json={"query": "redis connection pool timeout on qa-02 (build 4.19.1)", "top_k": 5},
    )
    assert resp_env.status_code == 200
    assert resp_env.json()["detected_jira_keys"] == []
    assert resp_env.json()["jira_key_boost_applied"] is False

    # Another Jira-key root-cause query
    resp_ord = client.post("/search", json={"query": "what was the root cause of ORD-2762?", "top_k": 5})
    assert resp_ord.status_code == 200
    assert resp_ord.json()["results"][0]["issue_key"] == "ORD-2762"


def test_informal_queries(client: TestClient) -> None:
    cases = [
        ("app closes immediately, new installs work orders-service", {"JIRA_000207", "CONFLUENCE_000167", "JIRA_000047"}),
        ("runner gets slower and then dies e2e-runner", {"JIRA_000268", "CONFLUENCE_000158"}),
        ("data looks stale right after an update inventory-api", {"JIRA_000392", "CONFLUENCE_000184", "CONFLUENCE_000211"}),
        ("double charge dev-cluster", {"JIRA_000102", "CONFLUENCE_000221", "JIRA_000186"}),
    ]
    for query, expected_ids in cases:
        resp = client.post("/search", json={"query": query, "top_k": 10})
        assert resp.status_code == 200
        top5_ids = {r["document_id"] for r in resp.json()["results"][:5]}
        assert top5_ids & expected_ids, f"Expected one of {expected_ids} in top-5 for '{query}', got {top5_ids}"


def test_typo_heavy_queries(client: TestClient) -> None:
    cases = [
        # Dataset typo query QTE_000121
        ("custmoers say they got billed two times for one order on qa-02", {"JIRA_000015", "CONFLUENCE_000187", "JIRA_000290"}),
        # Heavy typos on Redis pool timeout
        ("reddis conection pool exhaused timout", {"CONFLUENCE_000006", "JIRA_000327"}),
        # Heavy typos on file descriptor leak
        ("fiel descriptr leek in test runnr e2e", {"JIRA_000268", "CONFLUENCE_000158"}),
        # Heavy typos on SSO redirect URI
        ("authentcation redriect uri SSO faild", {"CONFLUENCE_000229"}),
    ]
    for query, expected_ids in cases:
        resp = client.post("/search", json={"query": query, "top_k": 10})
        assert resp.status_code == 200
        top10_ids = {r["document_id"] for r in resp.json()["results"]}
        assert top10_ids & expected_ids, f"Expected one of {expected_ids} in top-10 for '{query}', got {top10_ids}"


def test_cross_document_retrieval(client: TestClient) -> None:
    # Jira-key cross-document query: expects both Confluence page and Jira ticket in top-2
    resp1 = client.post(
        "/search",
        json={"query": "find the Confluence page that documents the resolution of TST-5685", "top_k": 10},
    )
    assert resp1.status_code == 200
    top2_ids = {r["document_id"] for r in resp1.json()["results"][:2]}
    assert top2_ids == {"CONFLUENCE_000158", "JIRA_000268"}

    # Source-type filter for Confluence specifically returns the Confluence doc at rank 1
    resp1_conf = client.post(
        "/search",
        json={
            "query": "find the Confluence page that documents the resolution of TST-5685",
            "top_k": 5,
            "source_type": "confluence",
        },
    )
    assert resp1_conf.status_code == 200
    assert resp1_conf.json()["results"][0]["document_id"] == "CONFLUENCE_000158"
    assert all(r["source_type"] == "confluence" for r in resp1_conf.json()["results"])

    # Non-key cross-document query
    resp2 = client.post(
        "/search",
        json={"query": "which Jira ticket is behind the Release Planning Process section for payouts-team", "top_k": 10},
    )
    assert resp2.status_code == 200
    top5_ids = {r["document_id"] for r in resp2.json()["results"][:5]}
    assert "JIRA_000315" in top5_ids
    assert "CONFLUENCE_000278" in top5_ids


def test_bm25_exact_parity_with_eval_lib() -> None:
    if not DATA_FILE.is_file():
        pytest.skip("Local dataset not present (excluded from GitHub release; see README.md).")
    docs, tests = E.load_benchmark(E.default_data_dir(str(PROJECT_ROOT)))
    texts = [d["embedding_text"] for d in docs]
    ref = E.BM25(texts, k1=1.5, b=0.75)
    fast = BM25Index(texts, k1=1.5, b=0.75)

    for t in tests[:25]:
        np.testing.assert_allclose(fast.score_all(t["query"]), ref.scores(t["query"]), atol=1e-10)


def test_preserves_saved_hybrid_rrf_evaluation_results(pipeline: HybridRetrievalPipeline) -> None:
    saved_path = PROJECT_ROOT / "results" / "hybrid_rrf_test.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    expected = saved["metrics"]["overall"]

    _, tests = E.load_benchmark(E.default_data_dir(str(PROJECT_ROOT)))
    pq = {}
    for t in tests:
        res = pipeline.search(t["query"], top_k=10, enable_jira_key_boost=False)
        ranked_ids = [r.document_id for r in res.results]
        rels = {x["document_id"]: x["relevance"] for x in t["relevant_documents"]}
        pq[t["query_id"]] = E.per_query_metrics(ranked_ids, rels)

    overall = E.aggregate(pq, tests)["overall"]
    assert overall["recall@1"] == pytest.approx(expected["recall@1"], abs=1e-6)
    assert overall["recall@5"] == pytest.approx(expected["recall@5"], abs=1e-6)
    assert overall["recall@10"] == pytest.approx(expected["recall@10"], abs=1e-6)
    assert overall["mrr@10"] == pytest.approx(expected["mrr@10"], abs=1e-6)
    assert overall["ndcg@10"] == pytest.approx(expected["ndcg@10"], abs=1e-6)


def test_modular_corpus_swap_with_raw_jira_confluence_records(pipeline: HybridRetrievalPipeline) -> None:
    """Verify the pipeline can swap in raw Jira/Confluence exports without embedding_text."""
    custom_docs = [
        {
            "document_id": "CUSTOM_JIRA_1",
            "document_type": "jira",
            "issue_key": "AUTH-404",
            "project_key": "AUTH",
            "summary": "OAuth callback fails with invalid state token on mobile web",
            "description": "Users redirected from SSO receive 400 invalid_state when cookies have SameSite=Strict.",
            "root_cause": "SameSite=Strict dropped session state cookie on cross-site IdP POST redirect.",
            "resolution": "Fixed",
            "resolution_notes": "Switched OAuth state cookie to SameSite=Lax.",
            "status": "Resolved",
        },
        {
            "document_id": "CUSTOM_CONF_1",
            "document_type": "confluence",
            "page_id": "9001",
            "space_key": "SEC",
            "page_title": "SSO Troubleshooting Guide",
            "section_heading": "OAuth state mismatch errors",
            "section_content": "If OAuth callback fails with invalid_state, verify SameSite=Lax on state cookies. Related issues: AUTH-404.",
        },
    ]

    # Reuse the already-loaded DenseIndex model to avoid reloading weights
    custom_pipeline = HybridRetrievalPipeline(
        config=pipeline.config,
        corpus_loader=InMemoryCorpusLoader(custom_docs, name="mock-prod-export"),
        dense_index=pipeline.dense_index,
    )
    # Note: DenseIndex was mutated in-place above; restore original 675-doc index right after!
    try:
        custom_pipeline.dense_index.rebuild([d.embedding_text for d in custom_pipeline.documents])
        res = custom_pipeline.search("AUTH-404 oauth state cookie", top_k=2)
        assert len(res.results) == 2
        assert res.results[0].document_id == "CUSTOM_JIRA_1"
        assert res.results[0].issue_key == "AUTH-404"
        assert res.results[1].document_id == "CUSTOM_CONF_1"
        assert res.results[1].source_type == "confluence"
    finally:
        # Restore original 675-doc embeddings on the shared dense_index
        pipeline.dense_index.rebuild([d.embedding_text for d in pipeline.documents])
