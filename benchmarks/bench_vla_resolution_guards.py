"""A/B latency, VRAM, parity, and overflow benchmark for single-pass GUI-Actor-3B.

Sweeps visual pixel budgets, FP16 overflow clamp guards, and static system-prompt
KV prefix caching against a baseline cell (first max_pixels, guards ON, prefix cache OFF).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from avcs.models.gui_actor_singlepass import (
    MSGUIActorSinglePassVLA,
    install_fp16_overflow_guards,
    remove_fp16_overflow_guards,
)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _make_probe_images(count: int, width: int, height: int) -> List[Image.Image]:
    """Build deterministic varying desktop-like RGB frames (no static-cache cheat)."""
    rng = np.random.default_rng(2026)
    imgs: List[Image.Image] = []
    for i in range(max(1, count)):
        arr = np.full((height, width, 3), 24 + (i * 17) % 120, dtype=np.uint8)
        # Draw high-contrast rectangles simulating buttons/windows
        y0 = 40 + (i * 37) % max(1, height - 180)
        x0 = 60 + (i * 73) % max(1, width - 320)
        arr[y0 : y0 + 120, x0 : x0 + 260] = (230, 235, 245)
        arr[y0 + 12 : y0 + 44, x0 + 16 : x0 + 116] = (40, 120, 220)
        noise = rng.integers(0, 8, size=(height, width, 1), dtype=np.uint8)
        imgs.append(Image.fromarray(np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)))
    return imgs


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_cell(
    model: MSGUIActorSinglePassVLA,
    images: Sequence[Image.Image],
    queries: Sequence[str],
    *,
    max_pixels: int,
    guards_on: bool,
    prefix_cache_on: bool,
    warmup: int,
    iters: int,
    canvas_wh: Tuple[int, int],
) -> Dict[str, Any]:
    """Run one A/B configuration cell and return latency, VRAM, overflow, and outputs."""
    model.max_pixels = int(max_pixels)
    model.enable_static_prefix_cache = bool(prefix_cache_on)
    model.clear_static_prefix_cache()
    model.static_prefix_cache_hits = 0
    model.static_prefix_cache_misses = 0

    if not model.dry_run:
        has_fp16 = any(
            p.dtype == torch.float16
            for n, p in model.backbone.named_parameters()
            if not n.startswith("multi_patch_pointer_head.")
        )
        if has_fp16:
            if guards_on:
                install_fp16_overflow_guards(model.backbone, max_abs=32768.0)
            else:
                remove_fp16_overflow_guards(model.backbone)

    device = next(model.query_proj.parameters()).device
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.eval()
    with torch.no_grad():
        for w in range(max(0, warmup)):
            idx = w % len(images)
            _ = model([images[idx]], queries=[queries[idx % len(queries)]])
        _sync_if_cuda(device)

        latencies_ms: List[float] = []
        coords: List[Tuple[float, float]] = []
        actions: List[str] = []
        overflows = 0
        vis_tokens = 0
        prefill_len = 0

        for step in range(max(1, iters)):
            idx = step % len(images)
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            out = model([images[idx]], queries=[queries[idx % len(queries)]])
            _sync_if_cuda(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            xy = out["subpixel_coords"][0].detach().float().cpu().tolist()
            coords.append((float(xy[0]), float(xy[1])))
            acts = out.get("action_names") or []
            actions.append(str(acts[0]) if acts else "unknown")
            if bool(out.get("backbone_overflow", False)):
                overflows += 1
            vis_tokens = int(out.get("original_visual_token_count", vis_tokens))
            prefill_len = int(out.get("prefill_sequence_length", prefill_len))

    peak_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )
    w_px, h_px = canvas_wh
    return {
        "max_pixels": int(max_pixels),
        "fp16_guards": bool(guards_on),
        "static_prefix_cache": bool(prefix_cache_on),
        "visual_tokens": vis_tokens,
        "prefill_len": prefill_len,
        "p50_ms": round(_percentile(latencies_ms, 0.50), 2),
        "p90_ms": round(_percentile(latencies_ms, 0.90), 2),
        "p99_ms": round(_percentile(latencies_ms, 0.99), 2),
        "mean_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "peak_vram_mib": peak_mib,
        "overflow_count": overflows,
        "prefix_cache_hits": int(model.static_prefix_cache_hits),
        "prefix_cache_misses": int(model.static_prefix_cache_misses),
        "canvas_wh": [w_px, h_px],
        "_coords": coords,
        "_actions": actions,
    }


def _attach_parity_vs_baseline(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    base = rows[0]
    bw, bh = float(base["canvas_wh"][0]), float(base["canvas_wh"][1])
    base_coords = base["_coords"]
    base_actions = base["_actions"]
    for row in rows:
        diffs_px = [
            math.hypot((x - bx) * bw, (y - by) * bh)
            for (x, y), (bx, by) in zip(row["_coords"], base_coords)
        ]
        act_match = sum(1 for a, ba in zip(row["_actions"], base_actions) if a == ba)
        row["coord_delta_mean_px"] = round(sum(diffs_px) / max(1, len(diffs_px)), 2)
        row["coord_delta_max_px"] = round(max(diffs_px, default=0.0), 2)
        row["action_match_frac"] = round(act_match / max(1, len(base_actions)), 4)
    for row in rows:
        row.pop("_coords", None)
        row.pop("_actions", None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark single-pass GUI-Actor resolution, FP16 guards, and prefix KV cache.")
    parser.add_argument("--max-pixels", type=str, default="752640,501760", help="Comma-separated max_pixels budgets")
    parser.add_argument("--guards", type=str, default="on,off", help="Comma-separated FP16 guard states: on,off")
    parser.add_argument("--prefix-cache", type=str, default="off,on", help="Comma-separated static prefix cache states: off,on")
    parser.add_argument("--backbone-dtype", type=str, default="auto", choices=["auto", "fp16", "bf16"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1200)
    parser.add_argument("--dry-run", action="store_true", help="Smoke-test benchmark harness without loading 3B weights")
    parser.add_argument("--output", type=str, default="benchmarks/results/vla_ab_bench.json")
    args = parser.parse_args()

    budgets = [int(x.strip()) for x in args.max_pixels.split(",") if x.strip()]
    guard_modes = [x.strip().lower() in ("on", "1", "true") for x in args.guards.split(",") if x.strip()]
    cache_modes = [x.strip().lower() in ("on", "1", "true") for x in args.prefix_cache.split(",") if x.strip()]

    queries = [
        "Click the Save button",
        "Open File Explorer",
        "Click the search bar",
        "Press the Cancel button",
    ]
    images = _make_probe_images(max(4, args.iters), args.width, args.height)

    model = MSGUIActorSinglePassVLA(
        backbone_dtype=args.backbone_dtype,
        max_pixels=budgets[0],
        dry_run=args.dry_run,
        enable_fp16_guards=guard_modes[0],
        enable_static_prefix_cache=False,
    ).eval()
    if not args.dry_run and torch.cuda.is_available():
        model = model.to("cuda")

    results: List[Dict[str, Any]] = []
    for px in budgets:
        for g_on in guard_modes:
            for c_on in cache_modes:
                row = benchmark_cell(
                    model,
                    images,
                    queries,
                    max_pixels=px,
                    guards_on=g_on,
                    prefix_cache_on=c_on,
                    warmup=args.warmup,
                    iters=args.iters,
                    canvas_wh=(args.width, args.height),
                )
                results.append(row)
                print(
                    f"px={row['max_pixels']:>7} | guards={int(g_on)} | pfx_kv={int(c_on)} | "
                    f"vis={row['visual_tokens']:>4} | p50={row['p50_ms']:>7.2f}ms | p90={row['p90_ms']:>7.2f}ms | "
                    f"vram={row['peak_vram_mib']:>7.1f}MiB | ovf={row['overflow_count']} | hits={row['prefix_cache_hits']}",
                    flush=True,
                )

    _attach_parity_vs_baseline(results)
    payload = {
        "dry_run": bool(args.dry_run),
        "cuda": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "backbone_dtype": args.backbone_dtype,
        "results": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
