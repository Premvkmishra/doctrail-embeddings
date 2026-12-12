"""Error analysis comparing BM25, baseline BAAI/bge-small-en-v1.5, and fine-tuned model on test_queries.jsonl.

Generates:
  - results/error_analysis_details.json
  - results/error_analysis_report.md
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lib as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tokens(s: str):
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


def doc_brief(d: dict):
    if d["document_type"] == "jira":
        return f"{d['document_id']} ({d.get('issue_key', '')} | {d.get('status', '')}): {d.get('summary', '')}"
    return f"{d['document_id']} ({d.get('space_key', '')}): {d.get('page_title', '')} > {d.get('section_heading', '')}"


def summarize_query_case(t, doc_by_id, ids, s_base, s_ft, s_bm25, pq_base, pq_ft, pq_bm25):
    rels = {x["document_id"]: x["relevance"] for x in t["relevant_documents"]}
    strong = {did for did, g in rels.items() if g >= 2}
    q_toks = tokens(t["query"])

    def topk_info(row, k=5):
        order = np.argsort(-row, kind="stable")[:k]
        out = []
        for rank, idx in enumerate(order, 1):
            did = ids[idx]
            d = doc_by_id[did]
            d_toks = tokens(d["embedding_text"])
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            out.append({
                "rank": rank,
                "document_id": did,
                "document_type": d["document_type"],
                "core_id": d.get("core_id"),
                "score": round(float(row[idx]), 4),
                "relevance": rels.get(did, 0),
                "lexical_overlap": round(overlap, 3),
                "brief": doc_brief(d),
            })
        return out

    ft_top5 = topk_info(s_ft, 5)
    base_top5 = topk_info(s_base, 5)
    bm25_top5 = topk_info(s_bm25, 5)

    # Find best rank of any grade>=2 doc in full 675-doc ranking for fine-tuned
    ft_order_all = np.argsort(-s_ft, kind="stable")
    best_strong_rank_ft = next(
        (r for r, idx in enumerate(ft_order_all, 1) if ids[idx] in strong), None
    )
    base_order_all = np.argsort(-s_base, kind="stable")
    best_strong_rank_base = next(
        (r for r, idx in enumerate(base_order_all, 1) if ids[idx] in strong), None
    )

    top3_types = sorted({x["document_type"] for x in t["relevant_documents"] if x["relevance"] == 3})
    fp_top1_ft = ft_top5[0] if ft_top5 and ft_top5[0]["relevance"] == 0 else None

    return {
        "query_id": t["query_id"],
        "query": t["query"],
        "query_category": t["query_category"],
        "difficulty": t["difficulty"],
        "query_scope": t.get("query_scope"),
        "core_id": t["core_id"],
        "primary_types": top3_types,
        "metrics_base": pq_base,
        "metrics_ft": pq_ft,
        "metrics_bm25": pq_bm25,
        "delta_ndcg10_ft_vs_base": round(pq_ft["ndcg@10"] - pq_base["ndcg@10"], 4),
        "delta_ndcg10_ft_vs_bm25": round(pq_ft["ndcg@10"] - pq_bm25["ndcg@10"], 4),
        "best_strong_rank_base": best_strong_rank_base,
        "best_strong_rank_ft": best_strong_rank_ft,
        "top1_false_positive_ft": fp_top1_ft,
        "top5_base": base_top5,
        "top5_ft": ft_top5,
        "top5_bm25": bm25_top5,
        "expected_strong_docs": [doc_brief(doc_by_id[did]) for did in sorted(strong)[:3]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=E.default_data_dir(ROOT))
    ap.add_argument("--baseline-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--finetuned-model", default=os.path.join(ROOT, "models", "bge-small-jira-confluence"))
    ap.add_argument("--query-prefix", default=E.BGE_QUERY_PREFIX)
    ap.add_argument("--out-md", default=os.path.join(ROOT, "results", "error_analysis_report.md"))
    ap.add_argument("--out-json", default=os.path.join(ROOT, "results", "error_analysis_details.json"))
    a = ap.parse_args()

    docs, tests = E.load_benchmark(a.data_dir)
    ids = [d["document_id"] for d in docs]
    texts = [d["embedding_text"] for d in docs]
    doc_by_id = {d["document_id"]: d for d in docs}
    queries = [t["query"] for t in tests]

    S_base = E.score_matrix("st", a.baseline_model, texts, queries, a.query_prefix)
    S_ft = E.score_matrix("st", a.finetuned_model, texts, queries, a.query_prefix)
    S_bm25 = E.score_matrix("bm25", None, texts, queries, "")

    cases = []
    for i, t in enumerate(tests):
        rels = {x["document_id"]: x["relevance"] for x in t["relevant_documents"]}
        pq_base = E.per_query_metrics([ids[j] for j in np.argsort(-S_base[i], kind="stable")[:10]], rels)
        pq_ft = E.per_query_metrics([ids[j] for j in np.argsort(-S_ft[i], kind="stable")[:10]], rels)
        pq_bm25 = E.per_query_metrics([ids[j] for j in np.argsort(-S_bm25[i], kind="stable")[:10]], rels)
        cases.append(summarize_query_case(t, doc_by_id, ids, S_base[i], S_ft[i], S_bm25[i], pq_base, pq_ft, pq_bm25))

    improved = sorted([c for c in cases if c["delta_ndcg10_ft_vs_base"] > 0.02], key=lambda x: -x["delta_ndcg10_ft_vs_base"])
    regressed = sorted([c for c in cases if c["delta_ndcg10_ft_vs_base"] < -0.02], key=lambda x: x["delta_ndcg10_ft_vs_base"])
    jira_failures = sorted([c for c in cases if "jira" in c["primary_types"] and c["metrics_ft"]["recall@1"] < 1.0], key=lambda x: x["metrics_ft"]["ndcg@10"])
    conf_failures = sorted([c for c in cases if "confluence" in c["primary_types"] and c["metrics_ft"]["recall@1"] < 1.0], key=lambda x: x["metrics_ft"]["ndcg@10"])
    missed_semantic = sorted([c for c in cases if c["metrics_ft"]["recall@5"] < 1.0], key=lambda x: x["metrics_ft"]["ndcg@10"])
    false_pos_wording = sorted(
        [c for c in cases if c["top1_false_positive_ft"] is not None and c["top1_false_positive_ft"]["lexical_overlap"] >= 0.25],
        key=lambda x: -x["top1_false_positive_ft"]["lexical_overlap"],
    )
    bm25_better = sorted([c for c in cases if c["delta_ndcg10_ft_vs_bm25"] < -0.05], key=lambda x: x["delta_ndcg10_ft_vs_bm25"])

    # Build a curated >= 30 query selection across all 7 categories
    buckets = [
        ("1. Improved by Fine-Tuning", improved[:8]),
        ("2. Regressed After Fine-Tuning", regressed[:8]),
        ("3. Jira-Specific Retrieval Failures (FT Recall@1 = 0)", jira_failures[:6]),
        ("4. Confluence-Specific Retrieval Failures (FT Recall@1 = 0)", conf_failures[:6]),
        ("5. Semantic Matches Missed in Top-5 (FT Recall@5 = 0)", missed_semantic[:6]),
        ("6. False Positives Caused by Similar Wording (Top-1 Irrelevant w/ High Overlap)", false_pos_wording[:6]),
        ("7. Cases Where BM25 Outperforms Fine-Tuned Embeddings", bm25_better[:6]),
    ]

    unique_selected = {c["query_id"] for _, lst in buckets for c in lst}

    summary = {
        "n_test_queries": len(cases),
        "counts": {
            "improved_gt_0.02_ndcg": len(improved),
            "regressed_lt_-0.02_ndcg": len(regressed),
            "unchanged_within_0.02_ndcg": len(cases) - len(improved) - len(regressed),
            "jira_recall1_failures": len(jira_failures),
            "confluence_recall1_failures": len(conf_failures),
            "ft_recall5_misses": len(missed_semantic),
            "top1_high_overlap_false_positives": len(false_pos_wording),
            "bm25_beats_ft_by_gt_0.05_ndcg": len(bm25_better),
            "unique_queries_analyzed_in_buckets": len(unique_selected),
        },
        "buckets": {name: lst for name, lst in buckets},
    }

    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "# Error Analysis Report: Baseline vs Fine-Tuned `BAAI/bge-small-en-v1.5` vs BM25",
        "",
        f"- **Test queries analyzed**: {len(cases)} (from `test_queries.jsonl` against 675 documents)",
        f"- **Distinct queries inspected across error/improvement categories**: {len(unique_selected)}",
        "",
        "## Aggregate Breakdown",
        "",
        f"- Queries improved (`Δ nDCG@10 > +0.02`): **{len(improved)}**",
        f"- Queries regressed (`Δ nDCG@10 < -0.02`): **{len(regressed)}**",
        f"- Queries unchanged (`|Δ nDCG@10| <= 0.02`): **{len(cases) - len(improved) - len(regressed)}**",
        f"- Jira-primary queries missing Recall@1 (FT): **{len(jira_failures)}**",
        f"- Confluence-primary queries missing Recall@1 (FT): **{len(conf_failures)}**",
        f"- Queries missing Recall@5 (FT): **{len(missed_semantic)}**",
        f"- Top-1 false positives with >=25% query token overlap (FT): **{len(false_pos_wording)}**",
        f"- Queries where BM25 beats fine-tuned nDCG@10 by >0.05: **{len(bm25_better)}**",
        "",
    ]

    for title, lst in buckets:
        lines.append(f"## {title}")
        lines.append("")
        if not lst:
            lines.append("_No queries matched this criterion._\n")
            continue
        for c in lst:
            lines.append(
                f"### `{c['query_id']}` ({c['query_category']} | {c['difficulty']} | {c['core_id']})"
            )
            lines.append(f"- **Query**: {c['query']}")
            lines.append(
                f"- **nDCG@10**: Base `{c['metrics_base']['ndcg@10']:.3f}` -> FT `{c['metrics_ft']['ndcg@10']:.3f}` "
                f"(Δ `{c['delta_ndcg10_ft_vs_base']:+.3f}`), BM25 `{c['metrics_bm25']['ndcg@10']:.3f}` | "
                f"Best grade>=2 rank: Base `#{c['best_strong_rank_base']}` -> FT `#{c['best_strong_rank_ft']}`"
            )
            lines.append(f"- **Expected strong docs**: {'; '.join(c['expected_strong_docs'])}")
            top_ft = c["top5_ft"][0]
            lines.append(
                f"- **FT Top-1**: `{top_ft['document_id']}` (rel={top_ft['relevance']}, "
                f"score={top_ft['score']}, overlap={top_ft['lexical_overlap']}) — {top_ft['brief']}"
            )
            top_bm = c["top5_bm25"][0]
            lines.append(
                f"- **BM25 Top-1**: `{top_bm['document_id']}` (rel={top_bm['relevance']}, "
                f"score={top_bm['score']}) — {top_bm['brief']}"
            )
            lines.append("")

    with open(a.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved {a.out_md} and {a.out_json} ({len(unique_selected)} unique queries in buckets)")


if __name__ == "__main__":
    main()
