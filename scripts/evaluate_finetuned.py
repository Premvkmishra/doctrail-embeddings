"""Evaluate a fine-tuned model on the SAME corpus / queries / judgments and compare with a saved baseline.

  python scripts/evaluate_finetuned.py --model ./bge-small-jira-confluence --baseline results/baseline_bge-small-en-v1.5.json
Refuses to compare if the corpus or test-query file differs from the one the baseline used.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lib as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="st", choices=["st", "bm25", "tfidf"])
ap.add_argument("--model", required=True, help="path or hub id of the fine-tuned model")
ap.add_argument("--baseline", required=True)
ap.add_argument("--query-prefix", default=None, help="defaults to the prefix stored in the baseline file")
ap.add_argument("--data-dir", default=E.default_data_dir(ROOT))
ap.add_argument("--label", default="finetuned")
ap.add_argument("--bootstrap", type=int, default=2000)
a = ap.parse_args()
base = json.load(open(a.baseline))
prefix = a.query_prefix if a.query_prefix is not None else (base.get("query_prefix") or "")
new = E.run_eval(a.data_dir, a.backend, a.model, prefix, a.label)
if new["test_queries_sha256"] != base["test_queries_sha256"] or new["corpus_sha256"] != base["corpus_sha256"]:
    sys.exit("ERROR: corpus or test queries differ from the baseline run; results are not comparable.")
out = os.path.join(ROOT, "results", f"finetuned_{a.label}.json"); json.dump(new, open(out, "w"), indent=1)
print("== fine-tuned =="); E.print_table(new)
M = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]
print("\n== delta vs baseline (percentage points; * = |delta| >= 2pp) ==")
print(f"{'group':34s} {'n':>4s} " + " ".join(f"{m:>10s}" for m in M))
regress = []
for g, m in sorted(new["metrics"].items(), key=lambda x: (x[0] != "overall", x[0])):
    b = base["metrics"][g]; d = {k: 100 * (m[k] - b[k]) for k in M}
    print(f"{g:34s} {m['n']:4d} " + " ".join(f"{d[k]:+9.1f}{'*' if abs(d[k])>=2 else ' '}" for k in M))
    if g != "overall" and d["ndcg@10"] <= -2 and m["n"] >= 15: regress.append((g, round(d["ndcg@10"], 1), m["n"]))
# cluster bootstrap: queries of one scenario core are strongly correlated, so resample CORES, not queries
ids = list(new["per_query"]); rng = np.random.default_rng(0)
core_of = {t["query_id"]: t["core_id"] for t in E.load_benchmark(a.data_dir)[1]}
by_core = {}
for i in ids: by_core.setdefault(core_of[i], []).append(i)
cores = list(by_core)
def boot(metric):
    d = {c: np.array([new["per_query"][i][metric] - base["per_query"][i][metric] for i in by_core[c]]) for c in cores}
    allv = np.concatenate(list(d.values())); bs = []
    for _ in range(a.bootstrap):
        pick = rng.integers(0, len(cores), len(cores)); bs.append(np.concatenate([d[cores[k]] for k in pick]).mean())
    return 100 * allv.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
print(f"\n== cluster bootstrap over {len(cores)} held-out scenario cores, overall (pp, 95% CI) ==")
summ = {}
for m in ("recall@5", "ndcg@10", "mrr@10"):
    mean, lo, hi = boot(m); summ[m] = {"delta_pp": mean, "ci95": [lo, hi]}
    print(f"{m:10s} {mean:+6.2f}  [{lo:+.2f}, {hi:+.2f}]")
r5, nd = summ["recall@5"]["delta_pp"], summ["ndcg@10"]["delta_pp"]
print(f"\nTarget (>= +5pp Recall@5 and >= +5pp nDCG@10): {'MET' if r5 >= 5 and nd >= 5 else 'NOT MET'}  (Recall@5 {r5:+.2f}pp, nDCG@10 {nd:+.2f}pp)")
print("Groups with nDCG@10 regression of >= 2pp (n >= 15):", regress or "none")
json.dump({"baseline": a.baseline, "finetuned": out, "overall_bootstrap": summ, "regressions": regress},
          open(os.path.join(ROOT, "results", f"comparison_{a.label}.json"), "w"), indent=1)
