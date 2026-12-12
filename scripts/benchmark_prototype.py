"""Benchmark latency, memory usage, and evaluation preservation of the retrieval prototype."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import eval_lib as E  # noqa: E402
from retrieval_service import (  # noqa: E402
    BM25Index,
    DenseIndex,
    HybridRetrievalPipeline,
    JsonlCorpusLoader,
    RetrievalConfig,
    create_app,
)
from retrieval_service.jira_key import STRICT_JIRA_KEY_RE  # noqa: E402


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_s = float(arr.sum() / 1000.0)
    return {
        "n_queries": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std()), 3),
        "min_ms": round(float(arr.min()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(arr.max()), 3),
        "qps": round(float(len(arr) / total_s) if total_s > 0 else 0.0, 2),
    }


def evaluate_pipeline(
    pipeline: HybridRetrievalPipeline,
    tests: list[dict],
    enable_jira_key_boost: bool,
) -> dict:
    pq = {}
    latencies = []
    for t in tests:
        t0 = time.perf_counter()
        res = pipeline.search(
            t["query"],
            top_k=10,
            enable_jira_key_boost=enable_jira_key_boost,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        rels = {x["document_id"]: x["relevance"] for x in t["relevant_documents"]}
        pq[t["query_id"]] = E.per_query_metrics([r.document_id for r in res.results], rels)

    agg = E.aggregate(pq, tests)
    jira_key_qids = [t["query_id"] for t in tests if STRICT_JIRA_KEY_RE.search(t["query"])]
    jk_metrics = {"n": len(jira_key_qids)}
    for m in ("recall@1", "recall@5", "recall@10", "full_recall@10", "mrr@10", "ndcg@10"):
        jk_metrics[m] = float(np.mean([pq[qid][m] for qid in jira_key_qids]))

    return {
        "overall": agg["overall"],
        "cross_document_retrieval": agg["cross_document_retrieval"],
        "informal_language_searches": agg["informal_language_searches"],
        "jira_key_queries": jk_metrics,
        "latency_ms": latency_summary(latencies),
    }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def benchmark_live_uvicorn(queries: list[str], warmup: int = 10) -> dict:
    port = find_free_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "retrieval_service.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 60.0
        ready_payload = None
        with httpx.Client(timeout=10.0) as client:
            while time.time() < deadline:
                try:
                    r = client.get(f"{base_url}/health")
                    if r.status_code == 200 and r.json().get("ready"):
                        ready_payload = r.json()
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)

            if ready_payload is None:
                raise RuntimeError("Uvicorn server failed to become ready within 60s.")

            # Server RSS from psutil on subprocess
            server_rss_mb = round(psutil.Process(proc.pid).memory_info().rss / (1024 * 1024), 2)

            for q in queries[:warmup]:
                r = client.post(f"{base_url}/search", json={"query": q, "top_k": 10})
                r.raise_for_status()

            latencies = []
            for q in queries:
                t0 = time.perf_counter()
                r = client.post(f"{base_url}/search", json={"query": q, "top_k": 10})
                r.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000.0)

        return {
            "health": ready_payload,
            "server_rss_mb": server_rss_mb,
            "http_latency": latency_summary(latencies),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    cfg = RetrievalConfig(project_root=PROJECT_ROOT)
    _, tests = E.load_benchmark(E.default_data_dir(str(PROJECT_ROOT)))
    queries = [t["query"] for t in tests]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rss_start = rss_mb()
    t0 = time.perf_counter()
    loader = JsonlCorpusLoader(cfg.corpus_path)
    docs = loader.load()
    t_corpus = (time.perf_counter() - t0) * 1000.0
    rss_after_corpus = rss_mb()

    t0 = time.perf_counter()
    _ = BM25Index([d.embedding_text for d in docs], k1=cfg.bm25_k1, b=cfg.bm25_b)
    t_bm25 = (time.perf_counter() - t0) * 1000.0
    rss_after_bm25 = rss_mb()

    t0 = time.perf_counter()
    pipeline = HybridRetrievalPipeline(config=cfg)
    t_total_startup = (time.perf_counter() - t0) * 1000.0
    rss_after_pipeline = rss_mb()

    cuda_info = {
        "cuda_available": torch.cuda.is_available(),
        "device": pipeline.dense_index.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0,
    }

    # Warmup
    for q in queries[:10]:
        pipeline.search(q, top_k=10)

    # Evaluation parity (boost=False) and Jira-boosted (boost=True)
    eval_no_boost = evaluate_pipeline(pipeline, tests, enable_jira_key_boost=False)
    eval_with_boost = evaluate_pipeline(pipeline, tests, enable_jira_key_boost=True)

    # Verify exact match with saved hybrid_rrf_test.json
    saved = json.loads((PROJECT_ROOT / "results" / "hybrid_rrf_test.json").read_text(encoding="utf-8"))
    saved_overall = saved["metrics"]["overall"]
    for metric in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"):
        diff = abs(eval_no_boost["overall"][metric] - saved_overall[metric])
        assert diff < 1e-6, f"Metric {metric} mismatch: {diff}"

    # FastAPI TestClient benchmark (100 queries after 10 warmup)
    app = create_app(config=cfg, pipeline=pipeline)
    tc_latencies = []
    with TestClient(app) as tc:
        for q in queries[:10]:
            tc.post("/search", json={"query": q, "top_k": 10})
        for q in queries[:100]:
            t0 = time.perf_counter()
            r = tc.post("/search", json={"query": q, "top_k": 10})
            assert r.status_code == 200
            tc_latencies.append((time.perf_counter() - t0) * 1000.0)

    # Live Uvicorn HTTP benchmark (100 queries after 10 warmup)
    uvicorn_bench = benchmark_live_uvicorn(queries[:100], warmup=10)

    # CPU-only dense latency measurement (real measurement on CPU for comparison)
    cpu_cfg = RetrievalConfig(project_root=PROJECT_ROOT, device="cpu")
    t0 = time.perf_counter()
    cpu_dense = DenseIndex(
        model_path=cpu_cfg.model_path,
        doc_texts=[d.embedding_text for d in docs],
        query_prefix=cpu_cfg.query_prefix,
        max_seq_length=cpu_cfg.max_seq_length,
        batch_size=cpu_cfg.encode_batch_size,
        device="cpu",
    )
    t_cpu_build = (time.perf_counter() - t0) * 1000.0
    cpu_pipeline = HybridRetrievalPipeline(config=cpu_cfg, dense_index=cpu_dense)
    for q in queries[:5]:
        cpu_pipeline.search(q, top_k=10)
    cpu_latencies = []
    for q in queries[:100]:
        t0 = time.perf_counter()
        cpu_pipeline.search(q, top_k=10)
        cpu_latencies.append((time.perf_counter() - t0) * 1000.0)

    rss_peak = rss_mb()

    # Sample actual outputs for report (TST-5685, informal, typo, cross-doc)
    sample_queries = [
        "TST-5685",
        "find the Confluence page that documents the resolution of TST-5685",
        "app closes immediately, new installs work orders-service",
        "custmoers say they got billed two times for one order on qa-02",
    ]
    sample_outputs = {}
    for sq in sample_queries:
        sr = pipeline.search(sq, top_k=3)
        sample_outputs[sq] = sr.model_dump()

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "corpus_size": len(docs),
        "n_test_queries": len(tests),
        "startup_ms": {
            "corpus_load_ms": round(t_corpus, 2),
            "bm25_build_ms": round(t_bm25, 2),
            "full_pipeline_startup_ms": round(t_total_startup, 2),
            "cpu_dense_build_ms": round(t_cpu_build, 2),
        },
        "memory_mb": {
            "rss_before_load_mb": round(rss_start, 2),
            "rss_after_corpus_mb": round(rss_after_corpus, 2),
            "rss_after_bm25_mb": round(rss_after_bm25, 2),
            "rss_after_pipeline_mb": round(rss_after_pipeline, 2),
            "rss_peak_process_mb": round(rss_peak, 2),
            "doc_embeddings_mb": round(pipeline.dense_index.doc_embeddings.nbytes / (1024 * 1024), 3),
            **cuda_info,
        },
        "evaluation": {
            "saved_baseline_rrf_overall": saved_overall,
            "prototype_no_jira_boost": eval_no_boost,
            "prototype_with_jira_boost": eval_with_boost,
        },
        "latency_benchmarks": {
            "in_process_active_device_348q": eval_with_boost["latency_ms"],
            "fastapi_testclient_100q": latency_summary(tc_latencies),
            "live_uvicorn_http_100q": uvicorn_bench,
            "in_process_cpu_100q": latency_summary(cpu_latencies),
        },
        "sample_outputs": sample_outputs,
    }

    out_path = PROJECT_ROOT / "results" / "prototype_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_path}")
    print("Startup (ms):", report["startup_ms"])
    print("Memory (MB):", report["memory_mb"])
    print("Eval (no boost):", {k: round(v, 4) for k, v in eval_no_boost["overall"].items() if k != "n"})
    print("Eval (with Jira boost):", {k: round(v, 4) for k, v in eval_with_boost["overall"].items() if k != "n"})
    print("Jira-key subset (no boost):", {k: round(v, 4) for k, v in eval_no_boost["jira_key_queries"].items() if k != "n"})
    print("Jira-key subset (with Jira boost):", {k: round(v, 4) for k, v in eval_with_boost["jira_key_queries"].items() if k != "n"})
    print("In-process GPU latency:", report["latency_benchmarks"]["in_process_active_device_348q"])
    print("In-process CPU latency:", report["latency_benchmarks"]["in_process_cpu_100q"])
    print("Live Uvicorn HTTP latency:", uvicorn_bench["http_latency"], "Server RSS MB:", uvicorn_bench["server_rss_mb"])


if __name__ == "__main__":
    main()
