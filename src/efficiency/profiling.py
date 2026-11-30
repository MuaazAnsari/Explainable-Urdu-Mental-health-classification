"""
Compute efficiency profiling (latency / throughput / training time).

Aligned with the multi-backbone compute-efficiency benchmark:
  - Warmup dummy forward passes
  - Timed trials at batch sizes in cfg['benchmark_batch_sizes']
  - Reports latency_ms and throughput_instances_sec
  - Training wall-clock tracked separately by the pipeline (minutes)
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.utils.device import current_device


def profile_efficiency(
    model,
    cfg: Dict[str, Any],
    *,
    mode: str = "finetuned",
    embed_dim: Optional[int] = None,
    max_len: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Benchmark forward-pass latency / throughput of a trained hybrid model.

    Parameters
    ----------
    model : nn.Module
        Fine-tuned arm: ``FineTunedHybridModel`` — forward(input_ids, attention_mask).
        Frozen arm: ``HybridAttentionDNN`` — forward(token_emb, attention_mask, sentence_emb).
    mode : "finetuned" | "frozen"
        Selects dummy-input shape for the model forward signature.
    embed_dim : required when mode == "frozen"
    max_len : sequence length for dummy tensors (defaults to finetune_max_len / max_len)
    """
    device = current_device()
    max_len = max_len or cfg.get("finetune_max_len") or cfg.get("max_len", 65)
    batch_sizes = cfg.get("benchmark_batch_sizes", [1, 8, 32])
    n_trials = int(cfg.get("latency_trials", 30))
    warmup = 5

    results: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for b_size in batch_sizes:
            if mode == "frozen":
                if embed_dim is None:
                    raise ValueError("embed_dim is required for frozen-mode efficiency profiling")
                dummy_tok = torch.randn(b_size, max_len, embed_dim, device=device)
                dummy_mask = torch.ones(b_size, max_len, device=device)
                dummy_sent = torch.randn(b_size, embed_dim, device=device)

                def _fwd():
                    return model(dummy_tok, dummy_mask, dummy_sent)

            else:
                dummy_ids = torch.randint(0, 1000, (b_size, max_len), device=device)
                dummy_mask = torch.ones((b_size, max_len), device=device)

                def _fwd():
                    return model(dummy_ids, dummy_mask)

            # Warmup runs
            for _ in range(warmup):
                _ = _fwd()
            if device.type == "cuda":
                torch.cuda.synchronize()

            times = []
            for _ in range(n_trials):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                _ = _fwd()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)

            mean_t = float(np.mean(times))
            mean_lat_ms = mean_t * 1000.0
            throughput = b_size / mean_t if mean_t > 0 else 0.0
            row = {
                "batch_size": b_size,
                "latency_ms": round(mean_lat_ms, 3),
                "throughput_instances_sec": round(throughput, 2),
            }
            results.append(row)
            print(
                f"[efficiency] mode={mode} batch={b_size}: "
                f"{row['latency_ms']:.3f} ms/batch, "
                f"{row['throughput_instances_sec']:.2f} instances/sec"
            )
    return results


def clear_cuda() -> None:
    """VRAM hygiene between runs (matches benchmark script)."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_efficiency_matrix(
    records: List[Dict[str, Any]],
    output_dir: str,
    filename: str = "compute_efficiency_matrix.csv",
) -> pd.DataFrame:
    """
    Save the hardware compute / latency matrix.

    Preferred columns (when present):
      backbone, mode, classifier, seed, training_time_minutes,
      batch_size, latency_ms, throughput_instances_sec,
      accuracy, f1_weighted, mcc
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(records)
    if len(df) == 0:
        print("[efficiency] no efficiency records to write")
        return df

    preferred = [
        "backbone",
        "mode",
        "classifier",
        "seed",
        "training_time_minutes",
        "batch_size",
        "latency_ms",
        "throughput_instances_sec",
        "accuracy",
        "f1_weighted",
        "mcc",
    ]
    cols = [c for c in preferred if c in df.columns] + [
        c for c in df.columns if c not in preferred
    ]
    df = df[cols]
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False)

    print("\n" + "=" * 95)
    print("--- HARDWARE COMPUTE & TRAINING EFFICIENCY MATRIX ---")
    print("=" * 95)
    print(df.to_string(index=False))
    print(f"[efficiency] saved -> {path}")
    return df
