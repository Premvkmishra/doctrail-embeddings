"""Load + VALIDATE train_pairs.jsonl and turn it into Sentence-Transformers training data.

Stage 1 (initial):  (anchor=query, positive=document)              -> MultipleNegativesRankingLoss (in-batch negatives)
Stage 2 (optional): (anchor, positive, negative=hard negative)     -> MNRL with an explicit negative column

Why core-aware batches?  Several documents in the corpus are valid positives for the same generic query (the same
problem documented for other services).  With random batching one of those could land in the batch as an
"in-batch negative".  `core_diverse_batches` guarantees at most ONE row per scenario core (and no row whose positive
is a valid answer for another row in the batch).  Max useful batch size = number of train cores (39).

Usage:
  python scripts/load_training_data.py --dry-run                 # validate + show a few examples + batch check (no ML libs needed)
  python scripts/load_training_data.py --export-hf out_dir       # needs `datasets`: saves HF datasets for SentenceTransformerTrainer
"""
import argparse, json, os, random, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data") if os.path.isdir(os.path.join(ROOT, "data")) else os.path.join(ROOT, "jira-confluence-embedding-dataset", "data")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
REQUIRED = ["query_id", "query", "positive_id", "positive", "document_type", "query_category", "difficulty", "core_id", "alt_positive_ids"]

def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: invalid JSON ({e})")
    return rows

def validate_pairs(rows):
    """Returns (clean_rows, problems). Drops rows with missing/empty fields or duplicate query ids."""
    clean, problems, seen = [], [], set()
    for r in rows:
        miss = [k for k in REQUIRED if k not in r]
        if miss: problems.append((r.get("query_id"), f"missing fields {miss}")); continue
        if not isinstance(r["query"], str) or not r["query"].strip(): problems.append((r["query_id"], "empty query")); continue
        if not isinstance(r["positive"], str) or not r["positive"].strip(): problems.append((r["query_id"], "empty positive")); continue
        if r["query_id"] in seen: problems.append((r["query_id"], "duplicate query_id")); continue
        seen.add(r["query_id"]); clean.append(r)
    return clean, problems

def to_pairs(rows, query_prefix=BGE_QUERY_PREFIX):
    return [(query_prefix + r["query"].strip(), r["positive"].strip()) for r in rows]

def build_triplets(rows, hard_neg_rows, per_query=1, query_prefix=BGE_QUERY_PREFIX, seed=0):
    """(anchor, positive, hard_negative). Skips any negative that is a valid answer for the query."""
    rnd = random.Random(seed); byq = {r["query_id"]: r for r in rows}; negs = defaultdict(list)
    for h in hard_neg_rows:
        r = byq.get(h["query_id"])
        if r is None or h["negative_id"] == r["positive_id"] or h["negative_id"] in r["alt_positive_ids"]: continue
        if not h["negative"].strip(): continue
        negs[h["query_id"]].append(h)
    out = []
    for qid, lst in negs.items():
        r = byq[qid]; rnd.shuffle(lst)
        for h in lst[:per_query]: out.append((query_prefix + r["query"].strip(), r["positive"].strip(), h["negative"].strip(), h["negative_id"], r["positive_id"]))
    return out

def core_diverse_batches(rows, batch_size, seed=0):
    """Yield lists of rows; each batch has <=1 row per core and no row whose positive answers another row's query."""
    rnd = random.Random(seed); pools = defaultdict(list)
    for r in rows: pools[r["core_id"]].append(r)
    for l in pools.values(): rnd.shuffle(l)
    batches = []
    while any(pools.values()):
        live = [c for c, l in pools.items() if l]
        keyed = sorted(live, key=lambda c: rnd.random() ** (1.0 / len(pools[c])), reverse=True)  # favour cores with more rows left
        batch = [pools[c].pop() for c in keyed[:batch_size]]
        batches.append(batch)
    return batches

def check_batches(batches):
    bad = 0
    for b in batches:
        cores = [r["core_id"] for r in b]
        pos = {r["positive_id"] for r in b}
        if len(set(cores)) != len(cores): bad += 1; continue
        if any(set(r["alt_positive_ids"]) & (pos - {r["positive_id"]}) for r in b): bad += 1
    return bad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(DATA_DIR, "train_pairs.jsonl"))
    ap.add_argument("--hard-negatives", default=os.path.join(DATA_DIR, "hard_negatives.jsonl"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--query-prefix", default=BGE_QUERY_PREFIX)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export-hf", default=None)
    a = ap.parse_args()
    rows, problems = validate_pairs(load_jsonl(a.train))
    print(f"loaded {len(rows)} valid pairs, {len(problems)} problems {problems[:3]}")
    pairs = to_pairs(rows, a.query_prefix)
    print("example pair:\n  anchor  :", pairs[0][0][:120], "\n  positive:", pairs[0][1][:120].replace("\n", " | "))
    trip = build_triplets(rows, load_jsonl(a.hard_negatives), 1, a.query_prefix)
    print(f"{len(trip)} triplets with explicit hard negatives (1 per query)")
    batches = core_diverse_batches(rows, a.batch_size)
    sizes = [len(b) for b in batches]
    print(f"{len(batches)} core-diverse batches; full batches: {sum(s == a.batch_size for s in sizes)}; smallest: {min(sizes)}; violations: {check_batches(batches)}")
    if a.export_hf:
        from datasets import Dataset  # pip install datasets
        os.makedirs(a.export_hf, exist_ok=True)
        Dataset.from_dict({"anchor": [p[0] for p in pairs], "positive": [p[1] for p in pairs]}).save_to_disk(os.path.join(a.export_hf, "pairs"))
        Dataset.from_dict({"anchor": [t[0] for t in trip], "positive": [t[1] for t in trip], "negative": [t[2] for t in trip]}).save_to_disk(os.path.join(a.export_hf, "triplets"))
        print("saved HF datasets (columns anchor/positive[/negative]) to", a.export_hf)

if __name__ == "__main__":
    main()
