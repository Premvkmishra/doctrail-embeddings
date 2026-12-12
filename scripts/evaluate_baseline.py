"""Evaluate a model BEFORE fine-tuning on the held-out benchmark (data/test_queries.jsonl + full corpus).

  python scripts/evaluate_baseline.py                       # BAAI/bge-small-en-v1.5 (needs sentence-transformers + HF access)
  python scripts/evaluate_baseline.py --backend bm25        # lexical reference baseline (no model needed)
Writes results/baseline_<label>.json (all numbers come from an actual run of this script).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lib as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="st", choices=["st", "bm25", "tfidf"])
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--query-prefix", default=E.BGE_QUERY_PREFIX, help="BGE retrieval instruction; use the SAME value for training and evaluation")
ap.add_argument("--data-dir", default=E.default_data_dir(ROOT))
ap.add_argument("--label", default=None)
ap.add_argument("--skip-validation", action="store_true")
a = ap.parse_args()
label = a.label or (a.backend if a.backend != "st" else "bge-small-en-v1.5")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
res = E.run_eval(a.data_dir, a.backend, a.model, a.query_prefix, label)
out = os.path.join(ROOT, "results", f"baseline_{label}.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
E.print_table(res); print("\nsaved", out)
if not a.skip_validation:
    val_res = E.run_validation_eval(a.data_dir, a.backend, a.model, a.query_prefix, label=f"{label}_validation")
    val_out = os.path.join(ROOT, "results", f"baseline_{label}_validation.json")
    with open(val_out, "w", encoding="utf-8") as f:
        json.dump(val_res, f, indent=1)
    print("\n== validation =="); E.print_table(val_res); print("\nsaved", val_out)
cfg = {
    "label": label,
    "backend": a.backend,
    "model": a.model,
    "query_prefix": a.query_prefix if a.backend == "st" else None,
    "max_seq_length": 512 if a.backend == "st" else None,
    "data_dir": a.data_dir,
    "test_results_file": out,
    "validation_results_file": None if a.skip_validation else os.path.join(ROOT, "results", f"baseline_{label}_validation.json"),
    "timestamp": res["timestamp"],
}
cfg_out = os.path.join(ROOT, "results", f"baseline_{label}_config.json")
with open(cfg_out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
print("saved", cfg_out)
