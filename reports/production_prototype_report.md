# Production-Oriented Hybrid Retrieval Prototype Report

## 1. Overview

This prototype wraps the validated hybrid retrieval pipeline into a modular **FastAPI** service over the existing 675-document Jira & Confluence corpus (395 Jira issues, 280 Confluence sections) using the existing fine-tuned `BAAI/bge-small-en-v1.5` checkpoint (`models/bge-small-jira-confluence`), without retraining or modifying any dataset or checkpoint files.

### Retrieval Configuration
- **Dense encoder**: `models/bge-small-jira-confluence` (384-d normalized embeddings, `max_seq_length=512`, BGE query prefix `"Represent this sentence for searching relevant passages: "`)
- **Sparse retriever**: `BM25Index` (`k1=1.5`, `b=0.75`, `[a-z0-9]+` lowercase tokenization, fast precomputed inverted index)
- **Fusion**: Reciprocal Rank Fusion (`rrf_k=20`, `bm25_weight=1.0`, `dense_weight=0.6`, `bm25_positive_only=True`)
- **Exact Jira-key detection & boosting**: Detects issue keys matching `\b[A-Z][A-Z0-9]+-\d+\b` (plus case-insensitive lookup against indexed corpus keys so lowercase `tst-5685` matches while environment tags like `qa-02` do not false-positive):
  - Exact `issue_key` match: `+0.15` boost
  - Exact key mention in document content / cross-document references: `+0.12` boost

---

## 2. Modular Architecture

All prototype code lives under `retrieval_service/`:

| Module | Responsibility |
|---|---|
| `retrieval_service/config.py` | `RetrievalConfig` dataclass and `from_env()` overrides |
| `retrieval_service/models.py` | Pydantic v2 schemas (`DocumentRecord`, `SearchRequest`, `SearchResponse`, `SearchResultItem`, `RetrievalExplanation`, `HealthResponse`) |
| `retrieval_service/corpus.py` | `CorpusLoader` ABC, `JsonlCorpusLoader`, `InMemoryCorpusLoader`, and `normalize_raw_document()` (supports both dataset JSONL and raw Jira/Confluence API exports without prebuilt `embedding_text`) |
| `retrieval_service/sparse.py` | `BM25Index` inverted-index sparse retriever with exact `eval_lib.BM25` numerical parity and per-term contribution breakdown |
| `retrieval_service/dense.py` | `DenseIndex` wrapping `SentenceTransformer`, GPU/CPU inference mode, and `.rebuild()` for hot corpus swaps |
| `retrieval_service/jira_key.py` | `JiraKeyDetector` for false-positive-safe Jira-key extraction and boost scoring |
| `retrieval_service/fusion.py` | `HybridRetrievalPipeline` combining sparse, dense, RRF, Jira-key boosting, `source_type` filtering, and explanation generation |
| `retrieval_service/app.py` | FastAPI application (`create_app` factory + `app` ASGI entrypoint with lifespan startup) |

### Replacing the Corpus with Real Jira & Confluence Data
To swap in live Jira and Confluence exports later without touching retrieval or API logic:
1. Implement a `CorpusLoader` subclass (e.g. `JiraConfluenceApiLoader`) returning `list[DocumentRecord]` via `normalize_raw_document(raw_record)`.
2. Inject it into `create_app(corpus_loader=...)` or call `pipeline.reload_corpus(loader)` at runtime (which rebuilds BM25, dense embeddings, and Jira-key index without reloading model weights).

---

## 3. FastAPI Endpoints & Result Contract

- `GET /health/live` — Liveness probe (`{"status": "alive"}`)
- `GET /health` and `GET /health/ready` — Readiness probe with corpus counts, device, model path, RRF weights, and uptime
- `POST /search` / `GET /search` — Returns top `k` (default `10`) results with:
  - `document_id`
  - `issue_key` (Jira issue key if applicable, `null` for Confluence)
  - `title`
  - `source_type` (`"jira"` or `"confluence"`)
  - `semantic_score` (cosine similarity from fine-tuned BGE-small)
  - `bm25_score`
  - `rrf_score` (base fused RRF score)
  - `jira_key_boost` and `final_score`
  - `rank` (1-based final ranking)
  - `explanation` (human-readable explanation) + `explanation_details` (structured reasons, matched terms, matched Jira keys, BM25/dense ranks, and per-signal RRF contributions)
- `GET /documents/{document_id}` — Fetch normalized document record and metadata
- `GET /stats` — Index, embedding matrix shape, and configuration summary

---

## 4. Actual Measured Evaluation Results (348 Test Queries, 675 Documents)

All original dataset SHA-256 checksums (`corpus_sha256`, `validation_pairs_sha256`, `test_queries_sha256`) and saved `results/hybrid_rrf_test.json` were verified unmodified.

### A. Overall Held-Out Test Set (`n=348`)

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Saved Experiment (`results/hybrid_rrf_test.json`) | 0.7730 | 0.9397 | 0.9770 | 0.8402 | 0.7258 |
| Prototype (`enable_jira_key_boost=False`) | 0.7730 | 0.9397 | 0.9770 | 0.8402 | 0.7258 |
| **Prototype (`enable_jira_key_boost=True`, default)** | **0.8247** | **0.9511** | **0.9770** | **0.8755** | **0.7425** |

- With Jira-key boosting disabled, the service reproduces the exact experiment metrics (`< 1e-6` difference across all metrics).
- With Jira-key boosting enabled, overall Recall@1 improves by **+5.17 pp** and MRR@10 by **+3.53 pp**.

### B. Key Targeted Subsets (Measured on `test_queries.jsonl`)

| Subset | Config | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| Jira-Key Queries (`n=27`) | Boost Off | 0.2593 | 0.8519 | 1.0000 | 0.5078 | 0.5490 |
| Jira-Key Queries (`n=27`) | **Boost On** | **0.9259** | **1.0000** | **1.0000** | **0.9630** | **0.7648** |
| Cross-Document (`n=57`) | Boost Off | 0.7193 | 0.9649 | 1.0000 | 0.8228 | 0.7547 |
| Cross-Document (`n=57`) | **Boost On** | **0.9123** | **0.9825** | **1.0000** | **0.9414** | **0.7925** |
| Informal Queries (`n=24`) | Boost On | 0.8750 | 0.9583 | 1.0000 | 0.9167 | 0.8094 |

---

## 5. Actual Measured Latency & Memory Benchmarks

Measured directly on this environment (**Linux x86_64, 2 vCPUs, 12,975 MB RAM, NVIDIA Tesla T4 14.56 GB VRAM**, checkpoint `model.safetensors` size `128 MB`) via `scripts/benchmark_prototype.py` (raw JSON: `results/prototype_benchmark.json`).

### Startup Time (Measured)
- Corpus load (675 docs from JSONL): **66.93 ms**
- BM25 inverted index build: **133.70 ms**
- Full pipeline startup on GPU (model load + 675-doc encode + BM25 + Jira-key index): **5,195.28 ms** (~5.20 s)
- Dense model load + 675-doc encode on CPU (2 vCPUs): **160,078.65 ms** (~160.1 s)

### Memory Usage (Measured)
- Process RSS before loading corpus/model (with PyTorch/SentenceTransformers imported): **1,003.48 MB**
- Process RSS after corpus load: **1,006.26 MB** (+2.78 MB)
- Process RSS after BM25 index build: **1,024.93 MB** (+18.67 MB)
- Process RSS after full GPU pipeline startup: **1,469.48 MB** (+466.00 MB over baseline)
- Live `uvicorn` server process RSS: **1,460.15 MB**
- Corpus float32 embedding matrix `(675, 384)`: **0.989 MB**
- GPU VRAM (Tesla T4): **135.39 MB** allocated (`616.00 MB` reserved, `427.84 MB` peak during batch-32 encoding)

### Query Latency (Measured, Warm, `top_k=10`)

| Benchmark Mode | Queries | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Throughput (QPS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| In-process (Tesla T4 GPU) | 348 | 13.84 | 12.39 | 19.54 | 23.61 | 31.16 | 72.28 |
| FastAPI `TestClient` (GPU) | 100 | 16.36 | 16.02 | 18.62 | 23.60 | 24.48 | 61.14 |
| Live `uvicorn` HTTP via `httpx` (GPU) | 100 | 14.75 | 13.68 | 16.79 | 22.07 | 79.05 | 67.79 |
| In-process (CPU, 2 vCPUs) | 100 | 51.39 | 49.04 | 75.89 | 86.77 | 99.87 | 19.46 |

---

## 6. Estimated Scaling Projections (Estimates — Not Measured)

> **Important**: The figures below are **engineering estimates** extrapolated from our measured 675-document footprint, not benchmark measurements on a larger corpus.

- **Dense embedding matrix memory** (`float32`, 384-d):
  - 675 docs (measured): `0.989 MB` (~1.50 KB/doc)
  - 10,000 docs (estimated): ~`14.6 MB`
  - 100,000 docs (estimated): ~`146.5 MB`
- **CPU cold-start indexing time** (if re-encoding from scratch on 2 vCPUs without caching):
  - 675 docs (measured): ~`160 s`
  - 10,000 docs (estimated): ~`39 min` on 2 vCPUs (vs ~`1 min` on Tesla T4 GPU).
  - **Recommendation for real data**: Persist/cache document embeddings on disk (keyed by document hash + model checkpoint) and run incremental updates on Jira/Confluence webhooks rather than full re-encoding on service boot.
- **Query-time scoring**:
  - Single-query BGE encoding (`~12–14 ms` GPU / `~49 ms` CPU) dominates per-request latency at 675 docs; exact matrix dot-product + BM25 inverted-index lookup contributes `< 2 ms`.
  - Above ~50k–100k documents, brute-force numpy dot-product and full-corpus `argsort` would benefit from an ANN index (FAISS / Qdrant / pgvector) and an external inverted index (OpenSearch / Elasticsearch / Tantivy).

---

## 7. Verification Summary

Pytest suite (`tests/test_retrieval_service.py`): **9/9 tests passed**, covering:
- Health, readiness, stats, and document endpoints
- Top-10 response contract and grounded explanations
- Exact Jira-key detection (`TST-5685`, lowercase `tst-5685`, `ORD-2762`, non-false-positive `qa-02`)
- Informal queries, typo-heavy queries, and cross-document retrieval
- Exact numerical parity with `eval_lib.BM25` and `results/hybrid_rrf_test.json`
- Modular corpus swapping with raw Jira/Confluence records
