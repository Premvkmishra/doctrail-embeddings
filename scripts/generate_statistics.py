"""Compute dataset statistics -> reports/dataset_statistics.json (all numbers computed from the data files)."""
import json, os, re
from collections import Counter
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
L = lambda f: [json.loads(l) for l in open(os.path.join(D, f), encoding="utf-8") if l.strip()]
docs = L("source_documents.jsonl"); tr = L("train_pairs.jsonl"); hn = L("hard_negatives.jsonl")
va = L("validation_pairs.jsonl"); te = L("test_queries.jsonl")
byid = {d["document_id"]: d for d in docs}
wc = lambda s: len(s.split())
dist = lambda rows, k: dict(Counter(r[k] for r in rows))
frac = lambda c: {k: round(v / sum(c.values()), 4) for k, v in c.items()}
val_path = os.path.join(ROOT, "reports", "validation_results.json")
vr = json.load(open(val_path)) if os.path.exists(val_path) else {}
# lexical difficulty of the test set (BM25 rank of best relevant doc) - computed, not assumed
import sys; sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eval_lib as E
bm = E.BM25([d["embedding_text"] for d in docs]); ids = [d["document_id"] for d in docs]
ranks = []
for t in te:
    s = bm.scores(t["query"]); order = np.argsort(-s, kind="stable"); pos = {ids[i]: r for r, i in enumerate(order, 1)}
    ranks.append(min(pos[x["document_id"]] for x in t["relevant_documents"] if x["relevance"] >= 2))
ranks = np.array(ranks)
def split_stats(rows):
    return {"n": len(rows), "difficulty": dist(rows, "difficulty"), "query_category": dist(rows, "query_category")}
st = {
 "n_source_documents": len(docs),
 "n_jira_documents": sum(d["document_type"] == "jira" for d in docs),
 "n_confluence_documents": sum(d["document_type"] == "confluence" for d in docs),
 "n_train_pairs": len(tr), "n_validation_pairs": len(va), "n_test_queries": len(te), "n_hard_negatives": len(hn),
 "distinct_train_queries_with_hard_negatives": len({h["query_id"] for h in hn}),
 "document_type_distribution_corpus": dist(docs, "document_type"),
 "document_domain_distribution_corpus": dist(docs, "domain_category"),
 "document_split_distribution": dist(docs, "split"),
 "train": {**split_stats(tr), "positive_document_type": dist(tr, "document_type"), "domain": dict(Counter(byid[r["positive_id"]]["domain_category"] for r in tr))},
 "validation": {**split_stats(va), "positive_document_type": dist(va, "document_type")},
 "test": {**split_stats(te), "primary_document_type": dict(Counter(max(r["relevant_documents"], key=lambda x: x["relevance"])["document_type"] for r in te)),
          "avg_relevant_docs_per_query": round(float(np.mean([len(r["relevant_documents"]) for r in te])), 2),
          "relevance_grade_counts": dict(Counter(x["relevance"] for r in te for x in r["relevant_documents"]))},
 "query_category_distribution_all": dict(Counter(r["query_category"] for r in tr + va + te)),
 "difficulty_distribution_train_fraction": frac(Counter(r["difficulty"] for r in tr)),
 "difficulty_distribution_test_fraction": frac(Counter(r["difficulty"] for r in te)),
 "relation_distribution_hard_negatives": dist(hn, "relation"),
 "duplicate_query_count": vr.get("exact_duplicate_queries"), "duplicate_document_count": vr.get("exact_duplicate_documents"),
 "invalid_record_count": vr.get("invalid_record_count"),
 "avg_query_length_words": round(float(np.mean([wc(r["query"]) for r in tr + va + te])), 2),
 "avg_positive_document_length_words": round(float(np.mean([wc(r["positive"]) for r in tr])), 1),
 "avg_negative_document_length_words": round(float(np.mean([wc(r["negative"]) for r in hn])), 1),
 "max_document_length_words": max(d["word_count"] for d in docs),
 "documents_over_300_words": sum(d["word_count"] > 300 for d in docs),
 "test_lexical_difficulty_bm25": {"best_relevant_doc_rank_1": float((ranks == 1).mean()), "within_top5": float((ranks <= 5).mean()),
                                  "not_in_top10": float((ranks > 10).mean()), "median_rank": float(np.median(ranks))},
}
out = os.path.join(ROOT, "reports", "dataset_statistics.json"); os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(st, open(out, "w"), indent=1); print(json.dumps(st, indent=1)[:3500]); print("saved", out)
