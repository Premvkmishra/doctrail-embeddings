"""Validate every data file. Rule-based + lexical checks only (NO embedding model is used).

Usage: python scripts/validate_dataset.py [--data-dir data] [--out reports/validation_results.json]
Exit code 1 if any ERROR-level check fails. WARNs are reported but do not fail the run.
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict

def load(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip(): bad += 1; continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: bad += 1
    return rows, bad

def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root, "data") if os.path.isdir(os.path.join(root, "data")) else os.path.join(root, "jira-confluence-embedding-dataset", "data")
    default_out = os.path.join(root, "reports", "validation_results.json") if os.path.isdir(os.path.join(root, "data")) else os.path.join(root, "logs", "validation_results.json")
    ap.add_argument("--data-dir", default=data_dir)
    ap.add_argument("--out", default=default_out)
    a = ap.parse_args()
    R = []  # (level, name, passed, detail)
    def chk(level, name, ok, detail=""):
        R.append({"level": level, "check": name, "passed": bool(ok), "detail": str(detail)})
    files = ["source_documents","train_pairs","hard_negatives","validation_pairs","test_queries"]
    data, invalid = {}, 0
    for f in files:
        rows, bad = load(os.path.join(a.data_dir, f + ".jsonl")); data[f] = rows; invalid += bad
        chk("ERROR", f"1. {f}.jsonl: every line is valid JSON", bad == 0, f"{len(rows)} rows, {bad} invalid lines")
    docs = {}; dup_doc_ids = 0
    for d in data["source_documents"]:
        if d["document_id"] in docs: dup_doc_ids += 1
        docs[d["document_id"]] = d
    chk("ERROR", "6. no duplicate document IDs", dup_doc_ids == 0, dup_doc_ids)
    # 14 empty sections
    empty = [d["document_id"] for d in docs.values() if not d["embedding_text"].strip()
             or (d["document_type"] == "confluence" and not d["section_content"].strip())
             or (d["document_type"] == "jira" and not d["summary"].strip())]
    chk("ERROR", "14. no empty documents / sections", not empty, empty[:5])
    # 8 exact duplicate docs + near duplicates (lexical TF-IDF)
    txt = Counter(d["embedding_text"] for d in docs.values())
    chk("ERROR", "8a. no exact duplicate document texts", all(c == 1 for c in txt.values()), sum(c-1 for c in txt.values()))
    near = 0; max_sim = 0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        ids = list(docs); M = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit_transform([docs[i]["embedding_text"] for i in ids])
        S = (M @ M.T).toarray()
        for i in range(len(ids)):
            for j in range(i+1, len(ids)):
                if S[i, j] > max_sim: max_sim = S[i, j]
                if S[i, j] > 0.92: near += 1
        chk("WARN", "8b. near-duplicate documents (TF-IDF cosine > 0.92)", near == 0, f"{near} pairs; max cosine {max_sim:.3f}")
        # cross-split near duplicates are the leakage-relevant ones
        cross = sum(1 for i in range(len(ids)) for j in range(i+1, len(ids))
                    if docs[ids[i]]["split"] != docs[ids[j]]["split"] and S[i, j] > 0.80)
        chk("WARN", "9b. documents in different splits with TF-IDF cosine > 0.80", cross == 0, f"{cross} pairs")
    except ImportError:
        chk("WARN", "8b. near-duplicate check skipped (scikit-learn missing)", False)
    # statuses / resolution consistency (12)
    UNRES = {"Open","In Progress","To Do","Blocked"}; RES = {"Done","Closed","Resolved"}
    bad = []; keys = {d["issue_key"] for d in docs.values() if d["document_type"] == "jira"}
    for d in docs.values():
        if d["document_type"] != "jira": continue
        if d["status"] in UNRES and (d["resolution"] or d["root_cause"] or d["resolution_notes"]): bad.append((d["document_id"], "unresolved has resolution"))
        if d["status"] in RES and not (d["resolution"] and d["resolution_notes"]): bad.append((d["document_id"], "resolved lacks resolution"))
        if d["resolution"] == "Duplicate":
            m = re.search(r"[A-Z]+-\d+", d["resolution_notes"] or "")
            if not m or m.group(0) not in keys: bad.append((d["document_id"], "duplicate points nowhere"))
        for r in d["related_issue_ids"]:
            if r not in docs: bad.append((d["document_id"], "related id missing"))
    chk("ERROR", "12. Jira status / resolution consistency", not bad, bad[:5])
    chk("ERROR", "6b. issue keys unique", len(keys) == sum(1 for d in docs.values() if d["document_type"] == "jira"))
    # queries
    allq = []
    for f in ("train_pairs","validation_pairs","test_queries"):
        for r in data[f]: allq.append((f, r))
    qids = Counter(r["query_id"] for _, r in allq)
    chk("ERROR", "5. no duplicate query IDs", all(c == 1 for c in qids.values()), [k for k, c in qids.items() if c > 1][:5])
    norm = Counter(re.sub(r"\s+", " ", r["query"].strip().lower()) for _, r in allq)
    chk("ERROR", "7. no exact duplicate queries (across all splits)", all(c == 1 for c in norm.values()), sum(c-1 for c in norm.values()))
    # positives
    def pos_checks(f):
        miss, empty_pos, mism, core_mism = [], [], [], []
        for r in data[f]:
            if r["positive_id"] not in docs: miss.append(r["query_id"]); continue
            if not r["positive"].strip(): empty_pos.append(r["query_id"])
            if r["positive"] != docs[r["positive_id"]]["embedding_text"]: mism.append(r["query_id"])
            if docs[r["positive_id"]]["core_id"] != r["core_id"]: core_mism.append(r["query_id"])
            for u in r.get("alt_positive_ids", []):
                if u not in docs: miss.append(r["query_id"])
        chk("ERROR", f"2/3. {f}: positives non-empty, exist in corpus, text equals corpus text", not (miss or empty_pos or mism), f"missing={len(miss)} empty={len(empty_pos)} text_mismatch={len(mism)}")
        chk("ERROR", f"10a. {f}: positive belongs to the same issue family/core as the query's source scenario", not core_mism, len(core_mism))
    pos_checks("train_pairs"); pos_checks("validation_pairs")
    # lexical sanity of positives (10b) - flag zero lexical overlap
    tok = lambda s: set(re.findall(r"[a-z0-9]{4,}", s.lower()))
    zero = 0; tot = 0
    for f in ("train_pairs","validation_pairs"):
        for r in data[f]:
            tot += 1
            if not tok(r["query"]) & tok(r["positive"]): zero += 1
    chk("WARN", "10b. positives with ZERO lexical overlap with query (expected for hard/very_hard; review)", True, f"{zero}/{tot} = {zero/tot:.1%}")
    # hard negatives
    posset = {r["query_id"]: r for r in data["train_pairs"]}
    bad_neg = []
    for h in data["hard_negatives"]:
        r = posset.get(h["query_id"])
        if r is None or h["positive_id"] != r["positive_id"]: bad_neg.append((h["query_id"], "unknown query/positive")); continue
        if h["negative_id"] not in docs: bad_neg.append((h["query_id"], "negative missing")); continue
        nd = docs[h["negative_id"]]
        if nd["core_id"] == r["core_id"]: bad_neg.append((h["query_id"], "negative from same core"))
        if h["negative_id"] in r["alt_positive_ids"] or h["negative_id"] == r["positive_id"]: bad_neg.append((h["query_id"], "negative is a positive"))
        if nd["split"] != "train": bad_neg.append((h["query_id"], "negative outside train split"))
        if not h["negative_reason"].strip() or not h["negative"].strip(): bad_neg.append((h["query_id"], "empty reason/text"))
        if h["negative"] != nd["embedding_text"]: bad_neg.append((h["query_id"], "text mismatch"))
    chk("ERROR", "4/11. hard negatives exist, are never positives/same-core, come from train split only, have reasons", not bad_neg, f"{len(bad_neg)} bad; {bad_neg[:3]}")
    chk("ERROR", "11b. hard negatives >= 1000", len(data["hard_negatives"]) >= 1000, len(data["hard_negatives"]))
    # leakage (9)
    split_cores = defaultdict(set)
    for d in docs.values(): split_cores[d["split"]].add(d["core_id"])
    overl = (split_cores["train"] & split_cores["val"]) | (split_cores["train"] & split_cores["test"]) | (split_cores["val"] & split_cores["test"])
    chk("ERROR", "9a. no core/family appears in more than one split (documents)", not overl, sorted(overl)[:5])
    leak = [r["query_id"] for r in data["train_pairs"] if docs[r["positive_id"]]["split"] != "train"] + \
           [r["query_id"] for r in data["validation_pairs"] if docs[r["positive_id"]]["split"] != "val"]
    chk("ERROR", "9c. train/val positives only come from their own split's documents", not leak, leak[:5])
    tleak = [r["query_id"] for r in data["test_queries"] for x in r["relevant_documents"] if docs[x["document_id"]]["split"] != "test"]
    chk("ERROR", "9d. test relevance judgments only reference test-split documents", not tleak, tleak[:5])
    chk("ERROR", "9e. test queries carry core ids disjoint from train/val", not ({r["core_id"] for r in data["test_queries"]} & (split_cores["train"] | split_cores["val"])))
    # test file schema
    bad_t = []
    for r in data["test_queries"]:
        if not r["relevant_documents"] or not any(x["relevance"] >= 2 for x in r["relevant_documents"]): bad_t.append(r["query_id"])
        for x in r["relevant_documents"]:
            if x["relevance"] not in (1,2,3) or x["document_id"] not in docs or not x["explanation"]: bad_t.append(r["query_id"])
    chk("ERROR", "test: every query has >=1 doc with grade>=2, valid ids, explanations", not bad_t, bad_t[:5])
    # sizes
    n_j = sum(1 for d in docs.values() if d["document_type"] == "jira"); n_c = len(docs) - n_j
    chk("ERROR", "size: 600-800 docs, 350-450 Jira, 250-350 Confluence", 600 <= len(docs) <= 800 and 350 <= n_j <= 450 and 250 <= n_c <= 350, f"{len(docs)} docs / {n_j} / {n_c}")
    chk("ERROR", "size: >=2500 train pairs, ~250 val, 300-400 test", len(data["train_pairs"]) >= 2500 and 200 <= len(data["validation_pairs"]) <= 300 and 300 <= len(data["test_queries"]) <= 400,
        f'{len(data["train_pairs"])}/{len(data["validation_pairs"])}/{len(data["test_queries"])}')
    # template reliance (15)
    for f in ("train_pairs","test_queries"):
        pre = Counter(" ".join(r["query"].lower().split()[:3]) for r in data[f])
        top = pre.most_common(5); share = top[0][1] / len(data[f])
        chk("WARN", f"15a. {f}: most common 3-word query prefix share < 8%", share < .08, f"{top}")
    sent = Counter()
    for d in docs.values():
        for s in re.split(r"(?<=[.!?])\s+|\n", d["embedding_text"]):
            if len(s) > 40: sent[s] += 1
    reps = sum(1 for s, c in sent.items() if c > 1); tots = len(sent)
    chk("WARN", "15b. long sentences reused verbatim across documents (scenario siblings share core sentences)", True, f"{reps}/{tots} distinct long sentences appear in >1 doc ({reps/tots:.1%})")
    # 13 fabricated metrics
    metric_keys = [k for f in files for r in data[f][:50] for k in r if re.search(r"recall|ndcg|mrr|accuracy", k, re.I)]
    chk("ERROR", "13a. no metric fields inside data files", not metric_keys, metric_keys[:3])
    resdir = os.path.join(os.path.dirname(a.data_dir), "results"); odd = []
    if os.path.isdir(resdir):
        for fn in os.listdir(resdir):
            if fn.endswith(".json"):
                j = json.load(open(os.path.join(resdir, fn)))
                if not all(k in j for k in ("backend","model","timestamp","n_queries","metrics")): odd.append(fn)
    chk("ERROR", "13b. every results/*.json was produced by an eval script (has backend/model/timestamp/n_queries)", not odd, odd)
    chk("WARN", "semantic validation of query-positive relevance", False, "NOT performed: no embedding/LLM judge is available in the build sandbox. Only rule-based provenance checks (same scenario core) + lexical sanity were run.")
    summ = {"errors_failed": sum(1 for r in R if r["level"]=="ERROR" and not r["passed"]),
            "warnings_failed": sum(1 for r in R if r["level"]=="WARN" and not r["passed"]),
            "invalid_record_count": invalid, "exact_duplicate_queries": sum(c-1 for c in norm.values()),
            "exact_duplicate_documents": sum(c-1 for c in txt.values()), "checks": R}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(summ, open(a.out, "w"), indent=1)
    for r in R: print(("PASS" if r["passed"] else ("FAIL" if r["level"]=="ERROR" else "WARN")), "|", r["check"], "|", r["detail"][:200])
    print(f'\nERRORS failed: {summ["errors_failed"]}   warnings: {summ["warnings_failed"]}')
    sys.exit(1 if summ["errors_failed"] else 0)

if __name__ == "__main__":
    main()
