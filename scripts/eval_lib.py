"""Shared retrieval-evaluation code (used by evaluate_baseline.py and evaluate_finetuned.py).

Metric definitions (per query, corpus = ALL documents in data/source_documents.jsonl):
  recall@k       = 1 if at least one document with grade >= 2 is in the top-k else 0   (a.k.a. hit rate / success@k)
  full_recall@k  = (# grade >= 2 docs in top-k) / (# grade >= 2 docs)   (stricter; capped by k when many docs are relevant)
  mrr@10         = 1/rank of the first grade >= 2 document within the top 10 (else 0)
  ndcg@10        = graded nDCG with gain (2^grade - 1), all grade >= 1 judgments count, log2 discount
"""
import hashlib, json, math, os, re, time
from collections import defaultdict
import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KS = (1, 5, 10)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def load_jsonl(path):
    with open(path, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]

def default_data_dir(root):
    d = os.path.join(root, "data")
    return d if os.path.isdir(d) else os.path.join(root, "jira-confluence-embedding-dataset", "data")

def load_benchmark(data_dir):
    docs = load_jsonl(os.path.join(data_dir, "source_documents.jsonl"))
    tests = load_jsonl(os.path.join(data_dir, "test_queries.jsonl"))
    return docs, tests

def load_validation(data_dir):
    docs = load_jsonl(os.path.join(data_dir, "source_documents.jsonl"))
    vals = load_jsonl(os.path.join(data_dir, "validation_pairs.jsonl"))
    return docs, vals

# ---------------------------------------------------------------- backends
_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [_tok(t) for t in texts]; self.N = len(texts)
        self.avg = sum(len(d) for d in self.docs) / self.N
        df = defaultdict(int)
        for d in self.docs:
            for w in set(d): df[w] += 1
        self.idf = {w: math.log(1 + (self.N - n + .5) / (n + .5)) for w, n in df.items()}
        self.tf = [defaultdict(int) for _ in self.docs]
        for i, d in enumerate(self.docs):
            for w in d: self.tf[i][w] += 1
        self.len = np.array([len(d) for d in self.docs])
    def scores(self, q):
        s = np.zeros(self.N)
        for w in set(_tok(q)):
            if w not in self.idf: continue
            for i in range(self.N):
                f = self.tf[i].get(w, 0)
                if f: s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

def score_matrix(backend, model_name, doc_texts, queries, query_prefix, batch_size=32):
    if backend == "bm25":
        bm = BM25(doc_texts); return np.stack([bm.scores(q) for q in queries])
    if backend == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2)); D = v.fit_transform(doc_texts)
        return (v.transform(queries) @ D.T).toarray()
    if backend == "st":
        from sentence_transformers import SentenceTransformer
        if isinstance(model_name, str):
            m = SentenceTransformer(model_name)
            m.max_seq_length = 512
        else:
            m = model_name
        was_training = m.training
        m.eval()
        D = m.encode(doc_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        Q = m.encode([query_prefix + q.strip() for q in queries], batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        if was_training:
            m.train()
        return Q @ D.T
    raise ValueError(backend)

# ---------------------------------------------------------------- metrics
def per_query_metrics(ranked_ids, rels):
    """ranked_ids: doc ids sorted by score (at least 10). rels: {doc_id: grade>=1}."""
    top = ranked_ids[:10]; strong = {d for d, g in rels.items() if g >= 2}
    out = {}
    for k in KS:
        got = [d for d in top[:k] if d in strong]
        out[f"recall@{k}"] = 1.0 if got else 0.0
        out[f"full_recall@{k}"] = len(got) / len(strong) if strong else 0.0
    rr = 0.0
    for i, d in enumerate(top, 1):
        if d in strong: rr = 1.0 / i; break
    out["mrr@10"] = rr
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(top, 1))
    ideal = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    return out

def groups_for(t):
    g = ["overall"]
    top3 = {x["document_type"] for x in t["relevant_documents"] if x["relevance"] == 3}
    if t["query_category"] == "cross_document" or len(top3) > 1: g.append("cross_document_retrieval")
    elif top3 == {"jira"}: g.append("jira_retrieval")
    elif top3 == {"confluence"}: g.append("confluence_retrieval")
    cat = t["query_category"]; g.append(f"category:{cat}")
    if cat == "symptom_based": g.append("symptom_based_searches")
    if cat == "root_cause": g.append("root_cause_searches")
    if cat == "historical": g.append("historical_issue_searches")
    if cat == "informal": g.append("informal_language_searches")
    g.append(f"difficulty:{t['difficulty']}")
    if t["difficulty"] in ("hard", "very_hard"): g.append("hard_and_very_hard_queries")
    return g

def aggregate(per_query, tests):
    acc = defaultdict(list)
    for t in tests:
        for g in groups_for(t): acc[g].append(per_query[t["query_id"]])
    res = {}
    for g, rows in acc.items():
        res[g] = {"n": len(rows)}
        for m in rows[0]: res[g][m] = float(np.mean([r[m] for r in rows]))
    return res

def run_eval(data_dir, backend, model_name, query_prefix, label):
    docs, tests = load_benchmark(data_dir)
    ids = [d["document_id"] for d in docs]; texts = [d["embedding_text"] for d in docs]
    S = score_matrix(backend, model_name, texts, [t["query"] for t in tests], query_prefix)
    pq = {}
    for t, row in zip(tests, S):
        order = np.argsort(-row, kind="stable")[:10]
        pq[t["query_id"]] = per_query_metrics([ids[i] for i in order], {x["document_id"]: x["relevance"] for x in t["relevant_documents"]})
    return {"label": label, "backend": backend, "model": model_name if isinstance(model_name, str) else "<in-memory>", "query_prefix": query_prefix if backend == "st" else None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_queries": len(tests), "corpus_size": len(docs),
            "test_queries_sha256": sha256(os.path.join(data_dir, "test_queries.jsonl")),
            "corpus_sha256": sha256(os.path.join(data_dir, "source_documents.jsonl")),
            "metrics": aggregate(pq, tests), "per_query": pq}

def run_validation_eval(data_dir, backend, model_name, query_prefix, label="validation", batch_size=32):
    docs, vals = load_validation(data_dir)
    ids = [d["document_id"] for d in docs]; texts = [d["embedding_text"] for d in docs]
    S = score_matrix(backend, model_name, texts, [v["query"] for v in vals], query_prefix, batch_size=batch_size)
    pq = {}
    for v, row in zip(vals, S):
        order = np.argsort(-row, kind="stable")[:10]
        rel_ids = v.get("relevant_document_ids") or ([v["positive_id"]] + list(v.get("alt_positive_ids", [])))
        rels = {did: (v.get("relevance_grade", 3) if did == v["positive_id"] else 2) for did in rel_ids}
        pq[v["query_id"]] = per_query_metrics([ids[i] for i in order], rels)
    overall = {"n": len(vals)}
    first_row = next(iter(pq.values()))
    for m in first_row:
        overall[m] = float(np.mean([r[m] for r in pq.values()]))
    return {"label": label, "split": "validation", "backend": backend,
            "model": model_name if isinstance(model_name, str) else "<in-memory>",
            "query_prefix": query_prefix if backend == "st" else None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_queries": len(vals), "corpus_size": len(docs),
            "validation_pairs_sha256": sha256(os.path.join(data_dir, "validation_pairs.jsonl")),
            "corpus_sha256": sha256(os.path.join(data_dir, "source_documents.jsonl")),
            "metrics": {"overall": overall}, "per_query": pq}

def print_table(res, groups=None):
    cols = ["recall@1", "recall@5", "recall@10", "full_recall@10", "mrr@10", "ndcg@10"]
    print(f"{'group':34s} {'n':>4s} " + " ".join(f"{c:>14s}" for c in cols))
    for g, m in sorted(res["metrics"].items(), key=lambda x: (x[0] != "overall", x[0])):
        if groups and g not in groups: continue
        print(f"{g:34s} {m['n']:4d} " + " ".join(f"{m[c]:14.3f}" for c in cols))
