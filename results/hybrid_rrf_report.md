# Hybrid Retrieval Experiment Report: BM25 + Fine-Tuned `BAAI/bge-small-en-v1.5` (RRF)

## 1. Validation Tuning (260 Queries, 675 Documents)

- **Baseline BGE**: R@1 `0.504`, R@5 `0.788`, R@10 `0.842`, MRR@10 `0.622`, nDCG@10 `0.565`
- **Fine-tuned BGE**: R@1 `0.665`, R@5 `0.873`, R@10 `0.900`, MRR@10 `0.750`, nDCG@10 `0.680`
- **BM25**: R@1 `0.742`, R@5 `0.915`, R@10 `0.950`, MRR@10 `0.817`, nDCG@10 `0.757`

### Validation RRF Sweep

| k | w_bm25 | w_dense | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1.0 | 1.0 | 0.781 | 0.935 | 0.973 | 0.848 | 0.768 |
| 20 | 0.8 | 1.0 | 0.773 | 0.912 | 0.962 | 0.841 | 0.758 |
| 20 | 1.0 | 0.8 | 0.785 | 0.942 | 0.973 | 0.852 | 0.778 |
| 20 | 0.6 | 1.0 | 0.777 | 0.900 | 0.942 | 0.837 | 0.749 |
| 20 | 1.0 | 0.6 **(selected)** | 0.788 | 0.942 | 0.969 | 0.856 | 0.783 |
| 40 | 1.0 | 1.0 | 0.781 | 0.938 | 0.973 | 0.846 | 0.764 |
| 40 | 0.8 | 1.0 | 0.769 | 0.915 | 0.958 | 0.837 | 0.755 |
| 40 | 1.0 | 0.8 | 0.781 | 0.938 | 0.973 | 0.847 | 0.775 |
| 40 | 0.6 | 1.0 | 0.773 | 0.912 | 0.946 | 0.837 | 0.752 |
| 40 | 1.0 | 0.6 | 0.785 | 0.938 | 0.973 | 0.852 | 0.777 |
| 60 | 1.0 | 1.0 | 0.785 | 0.923 | 0.965 | 0.846 | 0.763 |
| 60 | 0.8 | 1.0 | 0.769 | 0.919 | 0.958 | 0.837 | 0.755 |
| 60 | 1.0 | 0.8 | 0.781 | 0.938 | 0.969 | 0.847 | 0.772 |
| 60 | 0.6 | 1.0 | 0.777 | 0.908 | 0.946 | 0.838 | 0.752 |
| 60 | 1.0 | 0.6 | 0.781 | 0.938 | 0.969 | 0.850 | 0.776 |

**Selected configuration (validation-only)**: `k=20`, `w_bm25=1.0`, `w_dense=0.6`, `bm25_positive_only=True`

## 2. Held-Out Test Set Evaluation (348 Queries, 675 Documents)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE-small | 0.575 | 0.822 | 0.865 | 0.669 | 0.613 |
| Fine-tuned BGE-small | 0.693 | 0.856 | 0.885 | 0.761 | 0.658 |
| BM25 | 0.710 | 0.902 | 0.940 | 0.790 | 0.685 |
| Hybrid RRF (k=20, w=1.0/0.6) | 0.773 | 0.940 | 0.977 | 0.840 | 0.726 |

### Cluster Bootstrap (9 Held-Out Scenario Cores, 95% CI in pp)

- **Hybrid RRF vs Fine-tuned BGE**: R@1 `+8.05` `[+1.45, +14.61]` | R@5 `+8.33` `[+5.23, +11.40]` | MRR@10 `+7.92` `[+2.90, +12.69]` | nDCG@10 `+6.82` `[+3.61, +10.07]`
- **Hybrid RRF vs BM25**: R@1 `+6.32` `[+3.68, +9.20]` | R@5 `+3.74` `[+0.86, +7.29]` | MRR@10 `+5.03` `[+2.70, +7.73]` | nDCG@10 `+4.12` `[+2.29, +6.37]`

## 3. Jira-Key & Confluence Cross-Document Retrieval Analysis

### Jira-Key Queries (`[A-Z]+-\d+` in query) (n=27)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.074 | 0.074 | 0.074 | 0.074 | 0.037 |
| Fine-tuned BGE | 0.000 | 0.000 | 0.185 | 0.021 | 0.046 |
| BM25 | 0.481 | 1.000 | 1.000 | 0.704 | 0.671 |
| Hybrid RRF | 0.259 | 0.852 | 1.000 | 0.508 | 0.549 |

### Non-Key Queries (n=321)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.617 | 0.885 | 0.931 | 0.720 | 0.661 |
| Fine-tuned BGE | 0.751 | 0.928 | 0.944 | 0.823 | 0.709 |
| BM25 | 0.729 | 0.894 | 0.935 | 0.797 | 0.686 |
| Hybrid RRF | 0.816 | 0.947 | 0.975 | 0.868 | 0.741 |

### Jira Retrieval (`jira_retrieval`) (n=262)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.584 | 0.847 | 0.893 | 0.686 | 0.628 |
| Fine-tuned BGE | 0.710 | 0.889 | 0.908 | 0.783 | 0.676 |
| BM25 | 0.721 | 0.893 | 0.931 | 0.791 | 0.681 |
| Hybrid RRF | 0.775 | 0.927 | 0.969 | 0.837 | 0.719 |

### Confluence Retrieval (`confluence_retrieval`) (n=29)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.759 | 0.897 | 1.000 | 0.837 | 0.772 |
| Fine-tuned BGE | 0.724 | 0.966 | 1.000 | 0.826 | 0.715 |
| BM25 | 0.793 | 0.931 | 0.966 | 0.849 | 0.693 |
| Hybrid RRF | 0.862 | 1.000 | 1.000 | 0.906 | 0.731 |

### Cross-Document Retrieval (`cross_document_retrieval`) (n=57)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.439 | 0.667 | 0.667 | 0.507 | 0.459 |
| Fine-tuned BGE | 0.596 | 0.649 | 0.719 | 0.628 | 0.543 |
| BM25 | 0.614 | 0.930 | 0.965 | 0.753 | 0.695 |
| Hybrid RRF | 0.719 | 0.965 | 1.000 | 0.823 | 0.755 |

### Confluence Cross-Document Queries (`category:cross_document` w/ Confluence grade>=2) (n=34)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.294 | 0.441 | 0.441 | 0.338 | 0.253 |
| Fine-tuned BGE | 0.353 | 0.441 | 0.559 | 0.405 | 0.349 |
| BM25 | 0.471 | 0.912 | 0.941 | 0.662 | 0.671 |
| Hybrid RRF | 0.559 | 0.971 | 1.000 | 0.729 | 0.710 |

### Confluence Cross-Document Queries Containing a Jira Key (n=18)

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Baseline BGE | 0.056 | 0.056 | 0.056 | 0.056 | 0.019 |
| Fine-tuned BGE | 0.000 | 0.000 | 0.222 | 0.024 | 0.052 |
| BM25 | 0.278 | 1.000 | 1.000 | 0.583 | 0.686 |
| Hybrid RRF | 0.278 | 0.944 | 1.000 | 0.569 | 0.643 |

### Representative Jira-Key & Cross-Document Query Examples

- **`QTE_000138`** (cross_document): `find the Confluence page that documents the resolution of TST-5685`
  - nDCG@10: Base `0.000` | FT `0.000` | BM25 `1.000` | **RRF `0.956`**
  - FT Top-1: [rel=0] CONFLUENCE_000253 (BACKEND): Service-to-Service Networking Notes > ECONNRESET and keep-alive timeouts
  - BM25 Top-1: [rel=3] CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner)
  - RRF Top-1: [rel=3] CONFLUENCE_000158 (QA): Test Runner Troubleshooting - e2e-runner > Resource leaks in long runs (e2e-runner)
- **`QTE_000167`** (cross_document): `find the Confluence page that documents the resolution of ARCH-8863`
  - nDCG@10: Base `0.337` | FT `0.000` | BM25 `1.000` | **RRF `0.956`**
  - FT Top-1: [rel=0] CONFLUENCE_000229 (DEVOPS): SSO and OIDC Setup > Registering redirect URIs for a new environment
  - BM25 Top-1: [rel=3] CONFLUENCE_000233 (ARCH): API Contract Standards > Versioning and deprecation policy
  - RRF Top-1: [rel=3] CONFLUENCE_000233 (ARCH): API Contract Standards > Versioning and deprecation policy
- **`QTE_000256`** (cross_document): `find the Confluence page that documents the resolution of API-9019`
  - nDCG@10: Base `0.000` | FT `0.000` | BM25 `1.000` | **RRF `0.956`**
  - FT Top-1: [rel=0] CONFLUENCE_000253 (BACKEND): Service-to-Service Networking Notes > ECONNRESET and keep-alive timeouts
  - BM25 Top-1: [rel=3] CONFLUENCE_000184 (BACKEND): Data Consistency Guidelines - event-router > Replica lag and read-after-write consistency (event-router)
  - RRF Top-1: [rel=3] CONFLUENCE_000184 (BACKEND): Data Consistency Guidelines - event-router > Replica lag and read-after-write consistency (event-router)
- **`QTE_000009`** (cross_document): `find the Confluence page that documents the resolution of REL-1148`
  - nDCG@10: Base `0.000` | FT `0.228` | BM25 `1.000` | **RRF `0.956`**
  - FT Top-1: [rel=0] JIRA_000050 (REL-8184): Release plan: reporting module slips to next train
  - BM25 Top-1: [rel=3] CONFLUENCE_000050 (PMO): Release Planning Process > Scope decisions near code freeze
  - RRF Top-1: [rel=3] CONFLUENCE_000050 (PMO): Release Planning Process > Scope decisions near code freeze
- **`QTE_000112`** (cross_document): `find the Confluence page that documents the resolution of INC-5474`
  - nDCG@10: Base `0.000` | FT `0.000` | BM25 `0.731` | **RRF `0.676`**
  - FT Top-1: [rel=0] JIRA_000050 (REL-8184): Release plan: reporting module slips to next train
  - BM25 Top-1: [rel=2] JIRA_000058 (INC-5474): INC: p99 latency spike on data-platform after cache config rollout
  - RRF Top-1: [rel=2] JIRA_000058 (INC-5474): INC: p99 latency spike on data-platform after cache config rollout
- **`QTE_000116`** (cross_document): `find the Confluence page that documents the resolution of PM-8662`
  - nDCG@10: Base `0.000` | FT `0.000` | BM25 `0.665` | **RRF `0.665`**
  - FT Top-1: [rel=0] CONFLUENCE_000102 (QA): Test Environment Setup > Resetting and seeding the regression environment
  - BM25 Top-1: [rel=0] JIRA_000065 (PM-2877): Release plan: reporting module slips to next train
  - RRF Top-1: [rel=0] JIRA_000065 (PM-2877): Release plan: reporting module slips to next train
- **`QTE_000148`** (cross_document): `find the Confluence page that documents the resolution of ORD-2831`
  - nDCG@10: Base `0.000` | FT `0.000` | BM25 `0.665` | **RRF `0.665`**
  - FT Top-1: [rel=0] CONFLUENCE_000102 (QA): Test Environment Setup > Resetting and seeding the regression environment
  - BM25 Top-1: [rel=0] CONFLUENCE_000097 (ENG): Order Service Persistence Notes > Lazy loading errors in API responses
  - RRF Top-1: [rel=0] CONFLUENCE_000097 (ENG): Order Service Persistence Notes > Lazy loading errors in API responses
- **`QTE_000334`** (cross_document): `find the Confluence page that documents the resolution of INC-9353`
  - nDCG@10: Base `0.000` | FT `0.000` | BM25 `0.606` | **RRF `0.606`**
  - FT Top-1: [rel=0] CONFLUENCE_000198 (ENG): Money Handling Standards - profile-service > Rounding rules and currency arithmetic (profile-service)
  - BM25 Top-1: [rel=0] JIRA_000311 (INC-9348): Latency regression traced to cache eviction change
  - RRF Top-1: [rel=0] JIRA_000311 (INC-9348): Latency regression traced to cache eviction change