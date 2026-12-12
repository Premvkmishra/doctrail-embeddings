# DocTrail: Domain-Adapted Embeddings & Hybrid Retrieval for Jira and Confluence

**DocTrail** is a domain-adapted sentence embedding model and hybrid retrieval service built for semantic and exact-key search across **Jira tickets**, **engineering discussions**, and **Confluence documentation**.

- **Hugging Face Model:** [`Premvkmishraa/doctrail-embeddings`](https://huggingface.co/Premvkmishraa/doctrail-embeddings) (384-d, fine-tuned from `BAAI/bge-small-en-v1.5`)
- **GitHub Repository:** [`Premvkmishra/doctrail-embeddings`](https://github.com/Premvkmishra/doctrail-embeddings)

> **Model Weights & Dataset Policy:** Model weights are hosted on Hugging Face (`Premvkmishraa/doctrail-embeddings`), not in this Git repository. The synthetic training/evaluation dataset archive is also excluded because no standalone dataset redistribution license was verified; see [Dataset Structure & Reproduction](#dataset-structure--reproduction) for schemas and usage with your own Jira/Confluence exports.

---

## Why DocTrail Was Built

Generic open-domain embedding models struggle on internal engineering search across Jira and Confluence for three main reasons:

1. **Informal symptom-to-RCA gap:** Engineers search with terse or noisy symptom queries (e.g., *"app closes immediately, new installs work orders-service"*, typos, or environment tags), whereas answers live in structured Jira root-cause fields and Confluence postmortems.
2. **Cross-document workflows:** Answering a single question often requires bridging a Jira issue and its linked Confluence runbook or Architecture Decision Record (ADR).
3. **Exact identifier failure in dense encoders:** Pure bi-encoder embeddings perform poorly on exact alphanumeric ticket IDs such as `TST-5685` or `ORD-2762` (both baseline `BAAI/bge-small-en-v1.5` and fine-tuned dense-only DocTrail score near zero on exact Jira-key queries).

DocTrail addresses this in two layers:
1. **Domain-adapted dense retrieval:** Fine-tuning `BAAI/bge-small-en-v1.5` with core-diverse contrastive batches and false-negative masking.
2. **Modular hybrid retrieval service (`retrieval_service/`):** Combining DocTrail dense similarity, BM25 sparse scoring, Reciprocal Rank Fusion (RRF), and false-positive-safe Jira-key boosting behind a FastAPI service.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> D["DenseIndex<br/>(DocTrail + BGE Query Prefix)<br/>384-d Cosine Similarity"]
    Q --> S["BM25Index<br/>(k1=1.5, b=0.75, [a-z0-9]+)"]
    Q --> K["JiraKeyDetector<br/>(Strict [A-Z][A-Z0-9]+-\\d+ +<br/>Corpus-Validated Lowercase)"]

    C["CorpusLoader<br/>(JsonlCorpusLoader / InMemoryCorpusLoader)"] --> N["normalize_raw_document()"]
    N --> D
    N --> S
    N --> K

    D --> RRF["Reciprocal Rank Fusion<br/>(rrf_k=20, w_bm25=1.0, w_dense=0.6,<br/>bm25_positive_only=True)"]
    S --> RRF
    RRF --> B["Additive Jira-Key Boost<br/>(issue_key +0.15, text_mention +0.12)"]
    K --> B
    B --> API["FastAPI Service &<br/>Structured Explanations"]
```

---

## Repository Structure

```text
doctrail-embeddings/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── notebooks/
│   └── jira_confluence_embedding_finetuning.ipynb
├── retrieval_service/
│   ├── __init__.py
│   ├── config.py          # RetrievalConfig + HF fallback (Premvkmishraa/doctrail-embeddings)
│   ├── corpus.py          # CorpusLoader ABC, JsonlCorpusLoader, InMemoryCorpusLoader, normalization
│   ├── sparse.py          # BM25Index inverted index + per-term score explanations
│   ├── dense.py           # DenseIndex (SentenceTransformer wrapper, L2-normalized 384-d)
│   ├── jira_key.py        # JiraKeyDetector (strict + corpus-validated relaxed key matching)
│   ├── fusion.py          # HybridRetrievalPipeline (RRF + Jira-key boosting + explanations)
│   ├── models.py          # Pydantic v2 request/response/explanation schemas
│   └── app.py             # FastAPI application (/health, /search, /documents/{id}, /stats)
├── scripts/
│   ├── validate_dataset.py
│   ├── generate_statistics.py
│   ├── load_training_data.py
│   ├── train_finetune.py
│   ├── evaluate_baseline.py
│   ├── evaluate_finetuned.py
│   ├── evaluate_hybrid_rrf.py
│   ├── analyze_errors.py
│   ├── benchmark_prototype.py
│   ├── eval_lib.py
│   └── make_report.py
├── tests/
│   └── test_retrieval_service.py
├── results/
│   ├── baseline_bge-small-en-v1.5*.json
│   ├── baseline_bm25.json
│   ├── baseline_tfidf.json
│   ├── finetuned_bge-small-jira-confluence.json
│   ├── comparison_bge-small-jira-confluence.json
│   ├── hybrid_rrf_*.json
│   ├── prototype_benchmark.json
│   ├── error_analysis_details.json
│   ├── error_analysis_report.md
│   └── hybrid_rrf_report.md
└── reports/
    └── production_prototype_report.md
```

---

## How DocTrail Was Fine-Tuned

- **Base Model:** `BAAI/bge-small-en-v1.5` (384-d, BERT-small, CLS pooling + L2 normalization, `max_seq_length=512`)
- **Query Prefix:** `"Represent this sentence for searching relevant passages: "` (prepended to queries during both training and evaluation; passages are encoded without prefix)
- **Objective:** In-batch-negatives contrastive loss (equivalent to `MultipleNegativesRankingLoss`, cosine scale `20.0`) implemented in [`scripts/train_finetune.py`](scripts/train_finetune.py)
- **Core-Diverse Batching & False-Negative Masking:** [`scripts/load_training_data.py`](scripts/load_training_data.py) builds batches with at most one row per scenario core (`batch_size=32`) and masks `alt_positive_ids` in the contrastive denominator so valid alternative documents are never penalized as negatives
- **Training Configuration:** `1` epoch (`96` optimizer steps), `AdamW` (`lr=2e-5`, `weight_decay=0.01`, linear warmup `9` steps + linear decay, FP16 AMP on Tesla T4), `seed=42`, hard negatives disabled (`hard_negatives=False`), checkpoint selected by validation `(nDCG@10, MRR@10, Recall@5)`

---

## Hybrid Retrieval Components

### 1. Dense Retrieval (`retrieval_service/dense.py`)
`DenseIndex` loads DocTrail (`Premvkmishraa/doctrail-embeddings` by default when no local checkpoint exists under `models/bge-small-jira-confluence`), encodes corpus passages with `normalize_embeddings=True`, and encodes incoming queries with `query_prefix="Represent this sentence for searching relevant passages: "`.

### 2. BM25 Retrieval (`retrieval_service/sparse.py`)
`BM25Index` builds an in-memory inverted index using lowercase `[a-z0-9]+` tokenization with `k1=1.5` and `b=0.75`, preserving exact numerical parity with `eval_lib.BM25` while also computing per-term contributions for explanations.

### 3. Reciprocal Rank Fusion (`retrieval_service/fusion.py`)
`HybridRetrievalPipeline` computes 1-based dense and BM25 ranks across the corpus and fuses them using parameters selected solely on `validation_pairs.jsonl`:
- `rrf_k = 20`
- `bm25_weight = 1.0`
- `dense_weight = 0.6`
- `bm25_positive_only = True` (documents with `bm25_score == 0` receive zero BM25 RRF contribution)

### 4. Jira-Key-Aware Ranking (`retrieval_service/jira_key.py`)
`JiraKeyDetector` identifies issue keys matching `\b([A-Z][A-Z0-9]+-\d+)\b` (plus lowercase candidates only when their uppercase form exists in the indexed corpus, avoiding false positives on environment tags like `qa-02`), and applies additive boosts:
- `jira_issue_key_boost = 0.15` when the document's `issue_key` matches a detected query key
- `jira_key_mention_boost = 0.12` when a detected key appears in document content / cross-document references

---

## Evaluation Results

> **Important:** Model-only metrics and full retrieval-system metrics are reported separately below. All benchmarks were measured on the **348-query synthetic held-out test set** over the **675-document corpus** (395 Jira tickets + 280 Confluence sections).

### 1. Model-Only Evaluation (Dense Bi-Encoder Only)

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Original BGE-small (`BAAI/bge-small-en-v1.5`) | 57.50% | 82.20% | 86.50% | 0.669 | 0.613 |
| **DocTrail (`Premvkmishraa/doctrail-embeddings`)** | **69.30%** | **85.60%** | **88.50%** | **0.761** | **0.658** |

Cluster bootstrap over the 9 held-out scenario cores (95% CI):
- **Recall@5:** `+3.45 pp` (`[+0.58, +6.52]`)
- **MRR@10:** `+9.16 pp` (`[+4.45, +13.17]`)
- **nDCG@10:** `+4.51 pp` (`[+1.03, +7.58]`)

### 2. Primary Held-Out Hybrid Retrieval Evaluation (BM25 + DocTrail + RRF)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 (sparse only) | 71.00% | 90.20% | 94.00% | 0.790 | 0.685 |
| **BM25 + DocTrail + RRF** (`k=20`, `w_bm25=1.0`, `w_dense=0.6`) | **77.30%** | **94.00%** | **97.70%** | **0.840** | **0.726** |

*(Exact values in `results/hybrid_rrf_test.json`: Recall@1 `0.7730`, Recall@5 `0.9397`, Recall@10 `0.9770`, MRR@10 `0.8402`, nDCG@10 `0.7258`.)*

### 3. Prototype with Jira-Key Boosting

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| **Hybrid RRF + Jira-Key Boosting** (`+0.15` / `+0.12`) | **82.47%** | **95.11%** | **97.70%** | **0.875** | **0.743** |

> **Methodology Disclosure:** The Jira-key boost values (`0.15` for `issue_key` and `0.12` for `text_mention`) were selected using `validation_pairs.jsonl` only. However, the test set had already been inspected during prior error analysis and feature design (`results/error_analysis_report.md`). Therefore, the **82.47%** Recall@1 result is **not** a strictly blind evaluation:
> - **77.30%** Recall@1 (`BM25 + DocTrail + RRF`) is the **primary held-out hybrid retrieval result**.
> - **82.47%** Recall@1 is the **subsequent prototype result** with validation-selected Jira-key boosting, informed by prior test-set error analysis.

### 4. Measured Prototype Latency & Memory (`results/prototype_benchmark.json`)

Measured on 675 documents (Linux x86_64, 2 vCPUs, NVIDIA Tesla T4 15 GB VRAM):
- **Startup (GPU):** `5.20 s` (corpus load `66.9 ms`, BM25 build `133.7 ms`, model load + 675-doc encode)
- **Mean / p95 Query Latency (GPU, `top_k=10`):** `13.84 ms` / `19.54 ms` in-process (`72.3 QPS`); `14.75 ms` / `16.79 ms` over live `uvicorn` HTTP (`67.8 QPS`)
- **Mean / p95 Query Latency (CPU, 2 vCPUs):** `51.39 ms` / `75.89 ms` (`19.5 QPS`)
- **Detailed reports:** [`results/hybrid_rrf_report.md`](results/hybrid_rrf_report.md), [`results/error_analysis_report.md`](results/error_analysis_report.md), [`reports/production_prototype_report.md`](reports/production_prototype_report.md)

---

## Installation and Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/Premvkmishra/doctrail-embeddings.git
cd doctrail-embeddings
pip install -r requirements.txt
```

### 2. Using DocTrail weights from Hugging Face

`RetrievalConfig` automatically loads [`Premvkmishraa/doctrail-embeddings`](https://huggingface.co/Premvkmishraa/doctrail-embeddings) from Hugging Face if `models/bge-small-jira-confluence` is not present locally.

To download the model locally ahead of time (optional):

```bash
hf download Premvkmishraa/doctrail-embeddings --local-dir models/bge-small-jira-confluence
```

Or use DocTrail directly with `sentence-transformers`:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Premvkmishraa/doctrail-embeddings")
query = (
    "Represent this sentence for searching relevant passages: "
    "Payment API returns a 500 error"
)
embedding = model.encode(query, normalize_embeddings=True)
print(embedding.shape)  # (384,)
```

---

## FastAPI Retrieval Service Usage

### Option A: Run with a JSONL corpus (`RETRIEVAL_CORPUS_PATH`)

Point `RETRIEVAL_CORPUS_PATH` to a JSONL file of Jira/Confluence records (either pre-formatted with `embedding_text` or raw Jira/Confluence fields normalized automatically by `normalize_raw_document()`):

```bash
export RETRIEVAL_CORPUS_PATH=/path/to/source_documents.jsonl
# Optional: override model path (defaults to local models/bge-small-jira-confluence or Premvkmishraa/doctrail-embeddings)
# export RETRIEVAL_MODEL_PATH=Premvkmishraa/doctrail-embeddings

uvicorn retrieval_service.app:app --host 0.0.0.0 --port 8000
```

### Option B: Embed in Python with `InMemoryCorpusLoader`

```python
from retrieval_service import (
    HybridRetrievalPipeline,
    InMemoryCorpusLoader,
    RetrievalConfig,
    create_app,
)

docs = [
    {
        "document_id": "JIRA_1",
        "document_type": "jira",
        "issue_key": "PAY-500",
        "summary": "Payment API returns 500 on webhook retry",
        "description": "Duplicate webhook delivery caused a unique constraint error.",
        "root_cause": "Missing idempotency check in webhook handler.",
        "resolution": "Fixed",
        "status": "Resolved",
    },
    {
        "document_id": "CONF_1",
        "document_type": "confluence",
        "page_id": "101",
        "space_key": "ENG",
        "page_title": "Payments Webhook Runbook",
        "section_heading": "Idempotency and Retries",
        "section_content": "Ensure webhook consumers deduplicate by event ID. Related issues: PAY-500.",
    },
]

cfg = RetrievalConfig(model_path="Premvkmishraa/doctrail-embeddings")
pipeline = HybridRetrievalPipeline(config=cfg, corpus_loader=InMemoryCorpusLoader(docs))
app = create_app(config=cfg, pipeline=pipeline)

resp = pipeline.search("PAY-500 payment webhook 500 error", top_k=2)
for item in resp.results:
    print(item.rank, item.document_id, item.final_score, item.explanation)
```

### Endpoints

- `GET /health/live` — Liveness probe
- `GET /health` & `GET /health/ready` — Readiness probe (corpus counts, device, model path, RRF config, uptime)
- `POST /search` & `GET /search?q=...` — Hybrid search supporting `top_k`, `source_type` (`"jira"` or `"confluence"`), and `enable_jira_key_boost`
- `GET /documents/{document_id}` — Fetch normalized `DocumentRecord`
- `GET /stats` — Corpus counts, known Jira keys, embedding matrix shape, and active configuration

Example `curl` request:

```bash
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Redis connection pool timeout", "top_k": 5}' | jq .
```

---

## Dataset Structure & Reproduction

Raw dataset files (`jira-confluence-embedding-dataset.zip` and `jira-confluence-embedding-dataset/`) are **not included** in this repository because redistribution rights for the archive were not verified with an explicit dataset license.

To run the training, evaluation, or full-corpus tests locally, place the dataset files under `jira-confluence-embedding-dataset/data/` (or `data/`):

- `source_documents.jsonl` — 675 documents (`document_id`, `document_type`, `embedding_text`, plus Jira/Confluence fields)
- `train_pairs.jsonl` — 3,000 `(query, positive)` pairs across 39 train scenario cores (with `alt_positive_ids`)
- `hard_negatives.jsonl` — 1,839 explicit near-miss negatives from train-split documents
- `validation_pairs.jsonl` — 260 validation queries across 8 disjoint scenario cores
- `test_queries.jsonl` — 348 held-out test queries with graded `0–3` relevance judgments across 9 disjoint scenario cores

### Pipeline Commands (when dataset is present locally)

```bash
python3 scripts/validate_dataset.py
python3 scripts/load_training_data.py --dry-run
python3 scripts/evaluate_baseline.py
python3 scripts/train_finetune.py --epochs 1 --batch-size 32 --lr 2e-5 --max-seq-length 512 --seed 42 --eval-steps 30 --out models/bge-small-jira-confluence
python3 scripts/evaluate_finetuned.py --model models/bge-small-jira-confluence --baseline results/baseline_bge-small-en-v1.5.json
python3 scripts/evaluate_hybrid_rrf.py --finetuned-model models/bge-small-jira-confluence
python3 scripts/analyze_errors.py --finetuned-model models/bge-small-jira-confluence
python3 scripts/benchmark_prototype.py
pytest -v tests/test_retrieval_service.py
```

---

## Limitations & Future Improvements

- **Synthetic evaluation scope:** All reported metrics come from a 348-query synthetic, template-assembled dataset with only **9 held-out scenario cores** (39 training cores). Results do **not** establish performance on real enterprise Jira/Confluence workspaces.
- **Dense-only regressions on narrow subsets:** Fine-tuned dense-only DocTrail showed nDCG@10 regressions on `category:vocabulary_variation` (`n=23`, `-7.9 pp`) and `confluence_retrieval` (`n=29`, `-5.7 pp`) compared to base `BAAI/bge-small-en-v1.5`, which hybrid BM25 + RRF recovers at the system level.
- **In-memory index scaling:** `HybridRetrievalPipeline` currently loads corpus documents and float32 embeddings in memory (`~1.5 KB/doc`). Above ~50k–100k documents, persisting cached document embeddings and migrating to an ANN index (e.g., FAISS / Qdrant / pgvector) plus an external BM25 engine (OpenSearch / Tantivy) is recommended.
- **Future improvements:** Evaluate on human-labeled enterprise Jira/Confluence queries, explore cross-encoder reranking (`bge-reranker-base`) on top-20 hybrid candidates, and add incremental webhook-based indexing.

---

## License & Attribution

- **Project & DocTrail Model License:** [Apache License 2.0](LICENSE)
- **Base Model Attribution:** [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) ([FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)), licensed under the **MIT License** (`Copyright (c) 2022 staoxiao`).
