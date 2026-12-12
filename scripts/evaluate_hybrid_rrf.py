"""Evaluation-only Hybrid Retrieval Experiment: BM25 + Fine-tuned BGE-small via Reciprocal Rank Fusion (RRF).

Strictly follows validation-only hyperparameter selection:
1. Computes BM25, baseline BGE, and fine-tuned BGE score matrices on validation_pairs.jsonl (260 queries, 675 docs).
2. Evaluates RRF configurations across k values and fusion weights on validation data ONLY.
3. Selects the best RRF configuration by validation nDCG@10 (tie-breakers: MRR@10, Recall@5).
4. Evaluates that single selected configuration ONCE on held-out test_queries.jsonl (348 queries, 675 docs).
5. Verifies corpus and query SHA-256 checksums against saved baseline results without modifying any existing files.
6. Produces detailed comparison + Jira-key and Confluence cross-document retrieval analysis.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lib as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JIRA_KEY_RE = re.compile(r"\b[A-Z]+-\d+\b")


def rrf_score_matrix(
    s_bm25: np.ndarray,
    s_dense: np.ndarray,
    k: int = 60,
    w_bm25: float = 1.0,
    w_dense: float = 1.0,
    bm25_positive_only: bool = True,
) -> np.ndarray:
    """Compute Reciprocal Rank Fusion score matrix for all queries and documents."""
    n_q, n_d = s_bm25.shape
    fused = np.zeros((n_q, n_d), dtype=np.float64)

    for i in range(n_q):
        # Dense ranks (1-based over all documents)
        d_order = np.argsort(-s_dense[i], kind="stable")
        d_ranks = np.empty(n_d, dtype=np.float64)
        d_ranks[d_order] = np.arange(1, n_d + 1, dtype=np.float64)
        fused[i] += w_dense / (k + d_ranks)

        # BM25 ranks (1-based; zero-score documents contribute 0 if bm25_positive_only)
        b_row = s_bm25[i]
        b_order = np.argsort(-b_row, kind="stable")
        b_ranks = np.empty(n_d, dtype=np.float64)
        b_ranks[b_order] = np.arange(1, n_d + 1, dtype=np.float64)
        if bm25_positive_only:
            pos_mask = b_row > 0.0
            fused[i, pos_mask] += w_bm25 / (k + b_ranks[pos_mask])
        else:
            fused[i] += w_bm25 / (k + b_ranks)

    return fused


def eval_score_matrix_val(S: np.ndarray, ids: list, vals: list) -> dict:
    pq = {}
    for v, row in zip(vals, S):
        order = np.argsort(-row, kind="stable")[:10]
        rel_ids = v.get("relevant_document_ids") or ([v["positive_id"]] + list(v.get("alt_positive_ids", [])))
        rels = {did: (v.get("relevance_grade", 3) if did == v["positive_id"] else 2) for did in rel_ids}
        pq[v["query_id"]] = E.per_query_metrics([ids[idx] for idx in order], rels)
    overall = {"n": len(vals)}
    first = next(iter(pq.values()))
    for m in first:
        overall[m] = float(np.mean([r[m] for r in pq.values()]))
    return {"overall": overall, "per_query": pq}


def eval_score_matrix_test(S: np.ndarray, ids: list, tests: list) -> dict:
    pq = {}
    for t, row in zip(tests, S):
        order = np.argsort(-row, kind="stable")[:10]
        rels = {x["document_id"]: x["relevance"] for x in t["relevant_documents"]}
        pq[t["query_id"]] = E.per_query_metrics([ids[idx] for idx in order], rels)
    return {"metrics": E.aggregate(pq, tests), "per_query": pq}


def subset_metrics(pq: dict, qids: list) -> dict:
    if not qids:
        return {"n": 0}
    out = {"n": len(qids)}
    for m in ("recall@1", "recall@5", "recall@10", "full_recall@10", "mrr@10", "ndcg@10"):
        out[m] = float(np.mean([pq[qid][m] for qid in qids]))
    return out


def cluster_bootstrap_delta(pq_a: dict, pq_b: dict, tests: list, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cluster bootstrap of (A - B) over held-out scenario cores."""
    rng = np.random.default_rng(seed)
    by_core = {}
    for t in tests:
        by_core.setdefault(t["core_id"], []).append(t["query_id"])
    cores = sorted(by_core)
    out = {}
    for metric in ("recall@1", "recall@5", "mrr@10", "ndcg@10"):
        diffs_by_core = {
            c: np.array([pq_a[qid][metric] - pq_b[qid][metric] for qid in by_core[c]])
            for c in cores
        }
        all_diffs = np.concatenate(list(diffs_by_core.values()))
        boot_means = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(cores), len(cores))
            boot_means.append(np.concatenate([diffs_by_core[cores[idx]] for idx in pick]).mean())
        out[metric] = {
            "delta_pp": float(100.0 * all_diffs.mean()),
            "ci95": [float(100.0 * np.percentile(boot_means, 2.5)), float(100.0 * np.percentile(boot_means, 97.5))],
        }
    return out


def doc_brief(d: dict) -> str:
    if d["document_type"] == "jira":
        return f"{d['document_id']} ({d.get('issue_key', '')}): {d.get('summary', '')}"
    return f"{d['document_id']} ({d.get('space_key', '')}): {d.get('page_title', '')} > {d.get('section_heading', '')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=E.default_data_dir(ROOT))
    ap.add_argument("--baseline-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--finetuned-model", default=os.path.join(ROOT, "models", "bge-small-jira-confluence"))
    ap.add_argument("--baseline-json", default=os.path.join(ROOT, "results", "baseline_bge-small-en-v1.5.json"))
    ap.add_argument("--query-prefix", default=E.BGE_QUERY_PREFIX)
    ap.add_argument("--k-values", nargs="+", type=int, default=[20, 40, 60])
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    corpus_path = os.path.join(a.data_dir, "source_documents.jsonl")
    val_path = os.path.join(a.data_dir, "validation_pairs.jsonl")
    test_path = os.path.join(a.data_dir, "test_queries.jsonl")

    corpus_sha = E.sha256(corpus_path)
    val_sha = E.sha256(val_path)
    test_sha = E.sha256(test_path)

    # Verify checksums match existing baseline run
    with open(a.baseline_json, encoding="utf-8") as f:
        saved_base = json.load(f)
    if corpus_sha != saved_base["corpus_sha256"] or test_sha != saved_base["test_queries_sha256"]:
        sys.exit("ERROR: corpus or test_queries SHA-256 differs from baseline run.")

    docs = E.load_jsonl(corpus_path)
    vals = E.load_jsonl(val_path)
    tests = E.load_jsonl(test_path)
    ids = [d["document_id"] for d in docs]
    doc_texts = [d["embedding_text"] for d in docs]
    doc_by_id = {d["document_id"]: d for d in docs}

    # ------------------------------------------------------------------
    # STAGE 1: VALIDATION-ONLY EVALUATION & PARAMETER TUNING
    # ------------------------------------------------------------------
    val_queries = [v["query"] for v in vals]
    S_val_bm25 = E.score_matrix("bm25", None, doc_texts, val_queries, "")
    S_val_base = E.score_matrix("st", a.baseline_model, doc_texts, val_queries, a.query_prefix)
    S_val_ft = E.score_matrix("st", a.finetuned_model, doc_texts, val_queries, a.query_prefix)

    val_single_systems = {
        "bm25": eval_score_matrix_val(S_val_bm25, ids, vals)["overall"],
        "baseline_bge": eval_score_matrix_val(S_val_base, ids, vals)["overall"],
        "finetuned_bge": eval_score_matrix_val(S_val_ft, ids, vals)["overall"],
    }

    # Test multiple RRF k values (20, 40, 60) and standard / weighted combinations on validation ONLY
    weight_pairs = [
        (1.0, 1.0),  # standard unweighted RRF
        (0.8, 1.0),
        (1.0, 0.8),
        (0.6, 1.0),
        (1.0, 0.6),
    ]
    val_sweep = []
    best_cfg = None
    best_key = (-1.0, -1.0, -1.0)

    for k in a.k_values:
        for w_bm25, w_dense in weight_pairs:
            S_val_rrf = rrf_score_matrix(
                S_val_bm25, S_val_ft, k=k, w_bm25=w_bm25, w_dense=w_dense, bm25_positive_only=True
            )
            ov = eval_score_matrix_val(S_val_rrf, ids, vals)["overall"]
            entry = {
                "k": k,
                "w_bm25": w_bm25,
                "w_dense": w_dense,
                "bm25_positive_only": True,
                "metrics": ov,
            }
            val_sweep.append(entry)
            score_key = (ov["ndcg@10"], ov["mrr@10"], ov["recall@5"])
            if score_key > best_key:
                best_key = score_key
                best_cfg = entry

    val_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "split": "validation",
        "n_queries": len(vals),
        "corpus_size": len(docs),
        "corpus_sha256": corpus_sha,
        "validation_pairs_sha256": val_sha,
        "single_systems": val_single_systems,
        "rrf_sweep": val_sweep,
        "selected_config": best_cfg,
    }
    with open(os.path.join(a.out_dir, "hybrid_rrf_validation.json"), "w", encoding="utf-8") as f:
        json.dump(val_payload, f, indent=2)

    cfg_payload = {
        "fusion_method": "Reciprocal Rank Fusion (RRF)",
        "sparse_backend": "bm25 (eval_lib.BM25, k1=1.5, b=0.75)",
        "dense_model": a.finetuned_model,
        "baseline_dense_model": a.baseline_model,
        "query_prefix": a.query_prefix,
        "max_seq_length": 512,
        "selection_split": "validation_pairs.jsonl",
        "selection_criterion": "(ndcg@10, mrr@10, recall@5)",
        "k_values_tested": a.k_values,
        "weight_pairs_tested": weight_pairs,
        "selected_k": best_cfg["k"],
        "selected_w_bm25": best_cfg["w_bm25"],
        "selected_w_dense": best_cfg["w_dense"],
        "bm25_positive_only": best_cfg["bm25_positive_only"],
        "corpus_sha256": corpus_sha,
        "validation_pairs_sha256": val_sha,
        "test_queries_sha256": test_sha,
    }
    with open(os.path.join(a.out_dir, "hybrid_rrf_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_payload, f, indent=2)

    # ------------------------------------------------------------------
    # STAGE 2: SINGLE HELD-OUT TEST EVALUATION OF SELECTED CONFIG
    # ------------------------------------------------------------------
    test_queries = [t["query"] for t in tests]
    S_test_bm25 = E.score_matrix("bm25", None, doc_texts, test_queries, "")
    S_test_base = E.score_matrix("st", a.baseline_model, doc_texts, test_queries, a.query_prefix)
    S_test_ft = E.score_matrix("st", a.finetuned_model, doc_texts, test_queries, a.query_prefix)
    S_test_rrf = rrf_score_matrix(
        S_test_bm25,
        S_test_ft,
        k=best_cfg["k"],
        w_bm25=best_cfg["w_bm25"],
        w_dense=best_cfg["w_dense"],
        bm25_positive_only=best_cfg["bm25_positive_only"],
    )

    res_bm25 = eval_score_matrix_test(S_test_bm25, ids, tests)
    res_base = eval_score_matrix_test(S_test_base, ids, tests)
    res_ft = eval_score_matrix_test(S_test_ft, ids, tests)
    res_rrf = eval_score_matrix_test(S_test_rrf, ids, tests)

    # Custom targeted subsets: Jira-key queries & Confluence cross-document queries
    jira_key_qids = [t["query_id"] for t in tests if JIRA_KEY_RE.search(t["query"])]
    non_key_qids = [t["query_id"] for t in tests if not JIRA_KEY_RE.search(t["query"])]
    conf_cross_qids = [
        t["query_id"]
        for t in tests
        if t["query_category"] == "cross_document"
        and any(x["document_type"] == "confluence" and x["relevance"] >= 2 for x in t["relevant_documents"])
    ]
    conf_key_cross_qids = [
        t["query_id"]
        for t in tests
        if t["query_id"] in set(jira_key_qids) and t["query_id"] in set(conf_cross_qids)
    ]

    systems = {
        "baseline_bge": res_base,
        "finetuned_bge": res_ft,
        "bm25": res_bm25,
        "hybrid_rrf": res_rrf,
    }
    subset_summary = {}
    for sname, sres in systems.items():
        pq = sres["per_query"]
        subset_summary[sname] = {
            "overall": sres["metrics"]["overall"],
            "jira_retrieval": sres["metrics"]["jira_retrieval"],
            "confluence_retrieval": sres["metrics"]["confluence_retrieval"],
            "cross_document_retrieval": sres["metrics"]["cross_document_retrieval"],
            "category:cross_document": sres["metrics"]["category:cross_document"],
            "hard_and_very_hard_queries": sres["metrics"]["hard_and_very_hard_queries"],
            "jira_key_queries": subset_metrics(pq, jira_key_qids),
            "non_jira_key_queries": subset_metrics(pq, non_key_qids),
            "confluence_cross_document_queries": subset_metrics(pq, conf_cross_qids),
            "confluence_with_jira_key_queries": subset_metrics(pq, conf_key_cross_qids),
        }

    # Cluster bootstrap comparisons on held-out test cores
    boot_rrf_vs_ft = cluster_bootstrap_delta(res_rrf["per_query"], res_ft["per_query"], tests)
    boot_rrf_vs_bm25 = cluster_bootstrap_delta(res_rrf["per_query"], res_bm25["per_query"], tests)
    boot_rrf_vs_base = cluster_bootstrap_delta(res_rrf["per_query"], res_base["per_query"], tests)

    # Concrete examples on Jira-key and Confluence cross-document queries
    examples = []
    for t_idx, t in enumerate(tests):
        qid = t["query_id"]
        if qid not in set(jira_key_qids) and qid not in set(conf_cross_qids):
            continue
        nd_bm25 = res_bm25["per_query"][qid]["ndcg@10"]
        nd_ft = res_ft["per_query"][qid]["ndcg@10"]
        nd_rrf = res_rrf["per_query"][qid]["ndcg@10"]
        rels = {x["document_id"]: x["relevance"] for x in t["relevant_documents"]}
        rrf_top1_idx = int(np.argsort(-S_test_rrf[t_idx], kind="stable")[0])
        ft_top1_idx = int(np.argsort(-S_test_ft[t_idx], kind="stable")[0])
        bm25_top1_idx = int(np.argsort(-S_test_bm25[t_idx], kind="stable")[0])
        examples.append({
            "query_id": qid,
            "query": t["query"],
            "query_category": t["query_category"],
            "has_jira_key": bool(JIRA_KEY_RE.search(t["query"])),
            "ndcg10_base": round(res_base["per_query"][qid]["ndcg@10"], 4),
            "ndcg10_ft": round(nd_ft, 4),
            "ndcg10_bm25": round(nd_bm25, 4),
            "ndcg10_rrf": round(nd_rrf, 4),
            "rrf_gain_over_max_single": round(nd_rrf - max(nd_bm25, nd_ft), 4),
            "rrf_top1": f"[rel={rels.get(ids[rrf_top1_idx], 0)}] {doc_brief(doc_by_id[ids[rrf_top1_idx]])}",
            "ft_top1": f"[rel={rels.get(ids[ft_top1_idx], 0)}] {doc_brief(doc_by_id[ids[ft_top1_idx]])}",
            "bm25_top1": f"[rel={rels.get(ids[bm25_top1_idx], 0)}] {doc_brief(doc_by_id[ids[bm25_top1_idx]])}",
        })

    examples_sorted = sorted(examples, key=lambda x: (-x["ndcg10_rrf"] + x["ndcg10_ft"], -x["ndcg10_rrf"]))

    test_payload = {
        "label": f"hybrid_rrf_k{best_cfg['k']}",
        "backend": "hybrid_rrf",
        "model": a.finetuned_model,
        "sparse_backend": "bm25",
        "query_prefix": a.query_prefix,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_queries": len(tests),
        "corpus_size": len(docs),
        "corpus_sha256": corpus_sha,
        "test_queries_sha256": test_sha,
        "selected_config": best_cfg,
        "metrics": res_rrf["metrics"],
        "per_query": res_rrf["per_query"],
    }
    with open(os.path.join(a.out_dir, "hybrid_rrf_test.json"), "w", encoding="utf-8") as f:
        json.dump(test_payload, f, indent=1)

    comp_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selected_config": best_cfg,
        "validation_summary": val_single_systems,
        "test_subset_summary": subset_summary,
        "all_test_groups": {sname: sres["metrics"] for sname, sres in systems.items()},
        "bootstrap_95ci_pp": {
            "hybrid_rrf_vs_finetuned_bge": boot_rrf_vs_ft,
            "hybrid_rrf_vs_bm25": boot_rrf_vs_bm25,
            "hybrid_rrf_vs_baseline_bge": boot_rrf_vs_base,
        },
        "jira_key_and_cross_doc_examples": examples_sorted[:12],
    }
    with open(os.path.join(a.out_dir, "hybrid_rrf_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comp_payload, f, indent=2)

    # Write clean Markdown report
    lines = [
        "# Hybrid Retrieval Experiment Report: BM25 + Fine-Tuned `BAAI/bge-small-en-v1.5` (RRF)",
        "",
        "## 1. Validation Tuning (260 Queries, 675 Documents)",
        "",
        f"- **Baseline BGE**: R@1 `{val_single_systems['baseline_bge']['recall@1']:.3f}`, R@5 `{val_single_systems['baseline_bge']['recall@5']:.3f}`, R@10 `{val_single_systems['baseline_bge']['recall@10']:.3f}`, MRR@10 `{val_single_systems['baseline_bge']['mrr@10']:.3f}`, nDCG@10 `{val_single_systems['baseline_bge']['ndcg@10']:.3f}`",
        f"- **Fine-tuned BGE**: R@1 `{val_single_systems['finetuned_bge']['recall@1']:.3f}`, R@5 `{val_single_systems['finetuned_bge']['recall@5']:.3f}`, R@10 `{val_single_systems['finetuned_bge']['recall@10']:.3f}`, MRR@10 `{val_single_systems['finetuned_bge']['mrr@10']:.3f}`, nDCG@10 `{val_single_systems['finetuned_bge']['ndcg@10']:.3f}`",
        f"- **BM25**: R@1 `{val_single_systems['bm25']['recall@1']:.3f}`, R@5 `{val_single_systems['bm25']['recall@5']:.3f}`, R@10 `{val_single_systems['bm25']['recall@10']:.3f}`, MRR@10 `{val_single_systems['bm25']['mrr@10']:.3f}`, nDCG@10 `{val_single_systems['bm25']['ndcg@10']:.3f}`",
        "",
        "### Validation RRF Sweep",
        "",
        "| k | w_bm25 | w_dense | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in val_sweep:
        m = e["metrics"]
        mark = " **(selected)**" if e is best_cfg else ""
        lines.append(
            f"| {e['k']} | {e['w_bm25']:.1f} | {e['w_dense']:.1f}{mark} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} | {m['ndcg@10']:.3f} |"
        )

    lines.extend([
        "",
        f"**Selected configuration (validation-only)**: `k={best_cfg['k']}`, `w_bm25={best_cfg['w_bm25']}`, `w_dense={best_cfg['w_dense']}`, `bm25_positive_only={best_cfg['bm25_positive_only']}`",
        "",
        "## 2. Held-Out Test Set Evaluation (348 Queries, 675 Documents)",
        "",
        "| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, key in [
        ("Baseline BGE-small", "baseline_bge"),
        ("Fine-tuned BGE-small", "finetuned_bge"),
        ("BM25", "bm25"),
        (f"Hybrid RRF (k={best_cfg['k']}, w={best_cfg['w_bm25']}/{best_cfg['w_dense']})", "hybrid_rrf"),
    ]:
        m = subset_summary[key]["overall"]
        lines.append(
            f"| {label} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} | {m['ndcg@10']:.3f} |"
        )

    lines.extend([
        "",
        "### Cluster Bootstrap (9 Held-Out Scenario Cores, 95% CI in pp)",
        "",
        f"- **Hybrid RRF vs Fine-tuned BGE**: R@1 `{boot_rrf_vs_ft['recall@1']['delta_pp']:+.2f}` `[{boot_rrf_vs_ft['recall@1']['ci95'][0]:+.2f}, {boot_rrf_vs_ft['recall@1']['ci95'][1]:+.2f}]` | R@5 `{boot_rrf_vs_ft['recall@5']['delta_pp']:+.2f}` `[{boot_rrf_vs_ft['recall@5']['ci95'][0]:+.2f}, {boot_rrf_vs_ft['recall@5']['ci95'][1]:+.2f}]` | MRR@10 `{boot_rrf_vs_ft['mrr@10']['delta_pp']:+.2f}` `[{boot_rrf_vs_ft['mrr@10']['ci95'][0]:+.2f}, {boot_rrf_vs_ft['mrr@10']['ci95'][1]:+.2f}]` | nDCG@10 `{boot_rrf_vs_ft['ndcg@10']['delta_pp']:+.2f}` `[{boot_rrf_vs_ft['ndcg@10']['ci95'][0]:+.2f}, {boot_rrf_vs_ft['ndcg@10']['ci95'][1]:+.2f}]`",
        f"- **Hybrid RRF vs BM25**: R@1 `{boot_rrf_vs_bm25['recall@1']['delta_pp']:+.2f}` `[{boot_rrf_vs_bm25['recall@1']['ci95'][0]:+.2f}, {boot_rrf_vs_bm25['recall@1']['ci95'][1]:+.2f}]` | R@5 `{boot_rrf_vs_bm25['recall@5']['delta_pp']:+.2f}` `[{boot_rrf_vs_bm25['recall@5']['ci95'][0]:+.2f}, {boot_rrf_vs_bm25['recall@5']['ci95'][1]:+.2f}]` | MRR@10 `{boot_rrf_vs_bm25['mrr@10']['delta_pp']:+.2f}` `[{boot_rrf_vs_bm25['mrr@10']['ci95'][0]:+.2f}, {boot_rrf_vs_bm25['mrr@10']['ci95'][1]:+.2f}]` | nDCG@10 `{boot_rrf_vs_bm25['ndcg@10']['delta_pp']:+.2f}` `[{boot_rrf_vs_bm25['ndcg@10']['ci95'][0]:+.2f}, {boot_rrf_vs_bm25['ndcg@10']['ci95'][1]:+.2f}]`",
        "",
        "## 3. Jira-Key & Confluence Cross-Document Retrieval Analysis",
        "",
    ])

    for sub_title, sub_key in [
        ("Jira-Key Queries (`[A-Z]+-\\d+` in query)", "jira_key_queries"),
        ("Non-Key Queries", "non_jira_key_queries"),
        ("Jira Retrieval (`jira_retrieval`)", "jira_retrieval"),
        ("Confluence Retrieval (`confluence_retrieval`)", "confluence_retrieval"),
        ("Cross-Document Retrieval (`cross_document_retrieval`)", "cross_document_retrieval"),
        ("Confluence Cross-Document Queries (`category:cross_document` w/ Confluence grade>=2)", "confluence_cross_document_queries"),
        ("Confluence Cross-Document Queries Containing a Jira Key", "confluence_with_jira_key_queries"),
    ]:
        n_sub = subset_summary["hybrid_rrf"][sub_key]["n"]
        lines.append(f"### {sub_title} (n={n_sub})")
        lines.append("")
        lines.append("| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for label, s_key in [
            ("Baseline BGE", "baseline_bge"),
            ("Fine-tuned BGE", "finetuned_bge"),
            ("BM25", "bm25"),
            ("Hybrid RRF", "hybrid_rrf"),
        ]:
            m = subset_summary[s_key][sub_key]
            lines.append(
                f"| {label} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} | {m['ndcg@10']:.3f} |"
            )
        lines.append("")

    lines.append("### Representative Jira-Key & Cross-Document Query Examples")
    lines.append("")
    for ex in examples_sorted[:8]:
        lines.append(f"- **`{ex['query_id']}`** ({ex['query_category']}): `{ex['query']}`")
        lines.append(
            f"  - nDCG@10: Base `{ex['ndcg10_base']:.3f}` | FT `{ex['ndcg10_ft']:.3f}` | BM25 `{ex['ndcg10_bm25']:.3f}` | **RRF `{ex['ndcg10_rrf']:.3f}`**"
        )
        lines.append(f"  - FT Top-1: {ex['ft_top1']}")
        lines.append(f"  - BM25 Top-1: {ex['bm25_top1']}")
        lines.append(f"  - RRF Top-1: {ex['rrf_top1']}")

    report_path = os.path.join(a.out_dir, "hybrid_rrf_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Print concise summary to stdout
    print("=== VALIDATION SINGLE SYSTEMS ===")
    for k, m in val_single_systems.items():
        print(f"  {k:15s}: R@1={m['recall@1']:.3f} R@5={m['recall@5']:.3f} R@10={m['recall@10']:.3f} MRR@10={m['mrr@10']:.3f} nDCG@10={m['ndcg@10']:.3f}")
    print("\n=== SELECTED CONFIG (VALIDATION) ===")
    print(" ", best_cfg)
    print("\n=== HELD-OUT TEST OVERALL (n=348) ===")
    for k in ("baseline_bge", "finetuned_bge", "bm25", "hybrid_rrf"):
        m = subset_summary[k]["overall"]
        print(f"  {k:15s}: R@1={m['recall@1']:.3f} R@5={m['recall@5']:.3f} R@10={m['recall@10']:.3f} MRR@10={m['mrr@10']:.3f} nDCG@10={m['ndcg@10']:.3f}")
    print("\nSaved:", report_path)


if __name__ == "__main__":
    main()
