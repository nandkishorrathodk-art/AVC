"""Synthetic shape/compute benchmark for GUIKVCompressor on Qwen2.5-VL-3B KV shapes.

Explicit scope: measures KV memory reduction and CPU compression overhead on
synthetic FP16 tensors shaped identically to Qwen2.5-VL-3B (36 layers, 2 KV heads,
head_dim=128, 936 visual tokens/frame @ 752,640 px + 100 prompt tokens). Does NOT
measure live 3B model accuracy — that requires running inside the GPU model forward.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avcs.models.gui_kv import GUIKVCompressor


def main() -> None:
    torch.manual_seed(7)
    n_layers, kv_heads, head_dim = 36, 2, 128
    prompt_tok, vis_per_frame = 100, 936
    compressor = GUIKVCompressor(keep_ratio=0.35, latest_frame_keep_ratio=0.85, min_visual_per_frame=32)

    results = []
    for n_frames in (4, 8, 16):
        seq_len = prompt_tok + n_frames * vis_per_frame
        ranges = [(prompt_tok + f * vis_per_frame, prompt_tok + (f + 1) * vis_per_frame) for f in range(n_frames)]
        cache = [
            (
                torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float16),
                torch.randn(1, kv_heads, seq_len, head_dim, dtype=torch.float16),
            )
            for _ in range(n_layers)
        ]
        # Warmup once, then time 3 passes on CPU.
        _, stats = compressor.compress(cache, ranges)
        times_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            compressor.compress(cache, ranges)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        results.append({
            "frames": n_frames,
            "seq_len_before": stats.seq_len_before,
            "seq_len_after": stats.seq_len_after,
            "retention_ratio": stats.retention_ratio,
            "kv_mib_before": round(stats.kv_bytes_before / (1024**2), 2),
            "kv_mib_after": round(stats.kv_bytes_after / (1024**2), 2),
            "bytes_saved_pct": stats.bytes_saved_pct,
            "cpu_compress_min_ms": round(min(times_ms), 2),
        })
    out_path = REPO_ROOT / "benchmarks/results/gui_kv_shape_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scope": "synthetic_kv_shape_compute_only_not_live_3b_accuracy",
        "backbone_shape": {"layers": n_layers, "kv_heads": kv_heads, "head_dim": head_dim, "vis_per_frame": vis_per_frame},
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
