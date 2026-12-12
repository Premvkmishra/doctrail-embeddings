"""Fine-tune BAAI/bge-small-en-v1.5 with an in-batch-negatives contrastive loss (MNRL-equivalent),
core-diverse batches, optional explicit hard negatives, false-negative masking, validation monitoring,
and validation-based best checkpoint selection.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lib as E
import load_training_data as L


def set_all_seeds(seed: int):
    """Set Python, NumPy, PyTorch CPU, and PyTorch CUDA random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_grad_scaler(enabled: bool):
    """Create a GradScaler compatible across PyTorch versions."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(dev: str):
    """Create an autocast context compatible across PyTorch versions."""
    enabled = dev == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def val_score_tuple(val_metrics: dict):
    """Primary checkpoint selection criterion: validation nDCG@10, then MRR@10, then Recall@5."""
    ov = val_metrics["metrics"]["overall"]
    return (ov["ndcg@10"], ov["mrr@10"], ov["recall@5"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--data-dir", default=L.DATA_DIR)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-steps", type=int, default=30)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--hard-negatives", action="store_true")
    ap.add_argument("--out", default=os.path.join(L.ROOT, "models", "bge-small-jira-confluence"))
    ap.add_argument("--log-out", default=None)
    ap.add_argument("--query-prefix", default=L.BGE_QUERY_PREFIX)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.log_every is None:
        a.log_every = 1 if (a.max_steps is not None and a.max_steps <= 20) else 5

    set_all_seeds(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    model = SentenceTransformer(a.model, device=dev)
    model.max_seq_length = a.max_seq_length

    train_path = os.path.join(a.data_dir, "train_pairs.jsonl")
    rows, problems = L.validate_pairs(L.load_jsonl(train_path))
    assert not problems, problems[:5]

    neg_by_q = {}
    if a.hard_negatives:
        for h in L.load_jsonl(os.path.join(a.data_dir, "hard_negatives.jsonl")):
            neg_by_q.setdefault(h["query_id"], []).append(h)

    # Pre-build core-diverse batches per epoch and exclude skipped batches (< 4) for exact scheduler step count
    epoch_batches = []
    skipped_batches = 0
    for ep in range(a.epochs):
        raw_batches = L.core_diverse_batches(rows, a.batch_size, seed=a.seed + ep)
        kept = [b for b in raw_batches if len(b) >= 4]
        skipped_batches += len(raw_batches) - len(kept)
        epoch_batches.append(kept)

    total_opt_steps = sum(math.ceil(len(eb) / a.grad_accum) for eb in epoch_batches)
    sched_total = min(total_opt_steps, a.max_steps) if a.max_steps else total_opt_steps
    sched_total = max(1, sched_total)
    warmup_steps = max(1, int(0.1 * sched_total))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup_steps) * max(0.0, (sched_total - s) / sched_total),
    )
    scaler = make_grad_scaler(enabled=(dev == "cuda"))

    def embed(texts):
        feats = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
        feats = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in feats.items()}
        with autocast_ctx(dev):
            e = model(feats)["sentence_embedding"]
        return F.normalize(e.float(), dim=-1)

    # Track parameter snapshot for smoke-test update verification
    first_param_name, first_param = next(
        ((n, p) for n, p in model.named_parameters() if p.requires_grad), (None, None)
    )
    init_param_snap = first_param.detach().clone() if first_param is not None else None

    os.makedirs(a.out, exist_ok=True)
    log_path = a.log_out or os.path.join(
        L.ROOT, "logs", f"train_{os.path.basename(a.out.rstrip('/'))}.json"
    )
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Initial validation evaluation (step 0) using validation_pairs.jsonl only
    init_val = E.run_validation_eval(a.data_dir, "st", model, a.query_prefix, label="step_0")
    init_ov = init_val["metrics"]["overall"]
    print(
        f"[val step 0] recall@1={init_ov['recall@1']:.4f} recall@5={init_ov['recall@5']:.4f} "
        f"mrr@10={init_ov['mrr@10']:.4f} ndcg@10={init_ov['ndcg@10']:.4f}"
    )

    history = []
    val_history = [{"step": 0, "epoch": 0, "metrics": init_ov}]
    best_score = (-1.0, -1.0, -1.0)
    best_val_info = None

    def run_val_and_maybe_save(step_num: int, ep_num: int):
        nonlocal best_score, best_val_info
        v_res = E.run_validation_eval(a.data_dir, "st", model, a.query_prefix, label=f"step_{step_num}")
        ov = v_res["metrics"]["overall"]
        score = val_score_tuple(v_res)
        improved = score > best_score
        val_history.append({"step": step_num, "epoch": ep_num, "metrics": ov, "improved": improved})
        print(
            f"[val step {step_num} ep {ep_num}] recall@1={ov['recall@1']:.4f} recall@5={ov['recall@5']:.4f} "
            f"recall@10={ov['recall@10']:.4f} mrr@10={ov['mrr@10']:.4f} ndcg@10={ov['ndcg@10']:.4f}"
            + ("  <-- NEW BEST" if improved else "")
        )
        if improved:
            best_score = score
            best_val_info = {"step": step_num, "epoch": ep_num, "metrics": ov}
            model.eval()
            model.save(a.out)
            model.train()

    opt_step = 0
    micro_step = 0
    model.train()
    opt.zero_grad()

    stop_early = False
    for ep, batches in enumerate(epoch_batches, 1):
        for b_idx, batch in enumerate(batches):
            q = embed([a.query_prefix + r["query"].strip() for r in batch])
            cand_texts = [r["positive"].strip() for r in batch]
            cand_ids = [r["positive_id"] for r in batch]
            if a.hard_negatives:
                for r in batch:
                    hs = neg_by_q.get(r["query_id"])
                    if hs:
                        h = random.choice(hs)
                        cand_texts.append(h["negative"].strip())
                        cand_ids.append(h["negative_id"])
                    else:
                        cand_texts.append(r["positive"].strip())
                        cand_ids.append(r["positive_id"])

            c = embed(cand_texts)
            S = (q @ c.T) * a.scale

            mask = torch.zeros_like(S, dtype=torch.bool)
            for i, r in enumerate(batch):
                valid = set(r["alt_positive_ids"]) | {r["positive_id"]}
                for j, cid in enumerate(cand_ids):
                    if j != i and cid in valid:
                        mask[i, j] = True
            S = S.masked_fill(mask, float("-inf"))

            raw_loss = F.cross_entropy(S, torch.arange(len(batch), device=dev))
            loss = raw_loss / a.grad_accum
            scaler.scale(loss).backward()
            micro_step += 1

            is_accum_boundary = (micro_step % a.grad_accum == 0) or (b_idx == len(batches) - 1)
            if is_accum_boundary:
                scaler.unscale_(opt)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                cur_lr = float(opt.param_groups[0]["lr"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
                opt_step += 1
                vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev == "cuda" else 0.0
                rec = {
                    "step": opt_step,
                    "epoch": ep,
                    "batch_size": len(batch),
                    "loss": float(raw_loss.item()),
                    "lr": cur_lr,
                    "grad_norm": grad_norm,
                    "vram_mb": round(vram_mb, 2),
                }
                history.append(rec)

                if opt_step == 1 or opt_step % a.log_every == 0 or (a.max_steps and opt_step >= a.max_steps):
                    print(
                        f"epoch {ep}/{a.epochs} step {opt_step}/{sched_total} "
                        f"loss={rec['loss']:.4f} lr={cur_lr:.2e} grad_norm={grad_norm:.3f} "
                        f"vram_mb={rec['vram_mb']:.1f}"
                    )

                if a.eval_steps > 0 and opt_step % a.eval_steps == 0 and not (a.max_steps and opt_step >= a.max_steps):
                    run_val_and_maybe_save(opt_step, ep)

                if a.max_steps and opt_step >= a.max_steps:
                    stop_early = True
                    break

        if stop_early:
            break
        # End-of-epoch validation evaluation
        run_val_and_maybe_save(opt_step, ep)

    # If smoke test ended before any eval_steps, run validation and save checkpoint
    if best_val_info is None:
        run_val_and_maybe_save(opt_step, ep if epoch_batches else 0)

    param_delta = (
        float((first_param.detach() - init_param_snap).norm().item())
        if (first_param is not None and init_param_snap is not None)
        else None
    )
    elapsed_s = round(time.time() - t_start, 2)
    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev == "cuda" else 0.0, 2)

    summary = {
        "config": {
            "model": a.model,
            "data_dir": a.data_dir,
            "epochs": a.epochs,
            "batch_size": a.batch_size,
            "grad_accum": a.grad_accum,
            "effective_batch_size": a.batch_size * a.grad_accum,
            "lr": a.lr,
            "weight_decay": a.weight_decay,
            "scale": a.scale,
            "max_seq_length": a.max_seq_length,
            "max_steps": a.max_steps,
            "eval_steps": a.eval_steps,
            "hard_negatives": a.hard_negatives,
            "query_prefix": a.query_prefix,
            "seed": a.seed,
            "device": dev,
            "amp_enabled": dev == "cuda",
            "total_batches_kept": sum(len(eb) for eb in epoch_batches),
            "skipped_small_batches": skipped_batches,
            "scheduler_total_steps": sched_total,
            "warmup_steps": warmup_steps,
            "out": a.out,
        },
        "elapsed_seconds": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "steps_completed": opt_step,
        "param_delta_norm": param_delta,
        "best_validation": best_val_info,
        "validation_history": val_history,
        "train_history": history,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {elapsed_s}s | peak VRAM: {peak_vram_mb:.1f} MB | param_delta ({first_param_name}): {param_delta:.6f}")
    print("Best validation checkpoint:", a.out, best_val_info)
    print("Saved training log:", log_path)


if __name__ == "__main__":
    main()
