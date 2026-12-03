"""Phase 3 VLA Stateful Latency, Memory & Rolling-KV Stress Profiler.

Measures Gate 3 / QA Layer 3 metrics for Pure-RGB single-pass VLA models:
- Cold-start vs warm P50 / P95 / P99 latency over a stateful N-step session (default 100).
- Process RSS ceiling & growth after step 16 (and CUDA peak VRAM when CUDA is enabled).
- Rolling KV-cache bounded history length enforcement (`len(history) <= max_history_steps`).
- Supports `PureRGBVLAPolicy`, `MSGUIActorSinglePassVLA` (dry_run or checkpoint), or `OpenVINOGUIActorSinglePassVLA`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
from avcs.models.vla_cortex import PureRGBVLAPolicy, RollingMemoryState


def _get_process_rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 3)
    except Exception:
        return None


def profile_vla_stateful_session(
    *,
    backend: str = "pure_rgb",
    steps: int = 100,
    resolution_hw: Tuple[int, int] = (224, 320),
    target_token_budget: int = 400,
    enable_token_pruning: bool = False,
    max_history_steps: int = 16,
    device: str = "cpu",
    checkpoint_path: Optional[str] = None,
    openvino_dir: Optional[str] = None,
    ov_device: str = "CPU",
    dry_run: bool = True,
    max_p95_ms: float = 350.0,
) -> Dict[str, Any]:
    """Profiles a stateful multi-step session (default 100 steps) and checks memory stability."""
    n_steps = max(2, int(steps))
    h, w = int(resolution_hw[0]), int(resolution_hw[1])
    b_name = (backend or "pure_rgb").strip().lower()

    if b_name == "pure_rgb":
        policy = PureRGBVLAPolicy(
            target_token_budget=target_token_budget,
            max_history_steps=max_history_steps,
            enable_token_pruning=enable_token_pruning,
            token_pruner_trained=enable_token_pruning,
        ).to(device)
        policy.eval()
        tensor_frames = [
            torch.rand((1, 3, h, w), device=device, dtype=torch.float32)
            for _ in range(2)
        ]
        pil_frames = []
    elif b_name == "gui_actor_3b":
        if not dry_run and checkpoint_path is None:
            raise ValueError("gui_actor_3b profiling with dry_run=False requires checkpoint_path")
        policy = MSGUIActorSinglePassVLA(
            dry_run=dry_run,
            enable_rolling_kv=True,
            max_history_steps=max_history_steps,
            enable_token_pruning=enable_token_pruning,
            target_token_budget=target_token_budget,
        ).to(device)
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location=device, weights_only=True)
            sd = state.get("model_state_dict", state) if isinstance(state, dict) else state
            policy.load_state_dict(sd, strict=False)
        policy.eval()
        tensor_frames = []
        pil_frames = [
            Image.fromarray(np.full((h, w, 3), 40 + i * 60, dtype=np.uint8), mode="RGB")
            for i in range(2)
        ]
    elif b_name == "openvino":
        if not openvino_dir:
            raise ValueError("openvino profiling requires openvino_dir")
        from avcs.runtime.openvino_vla import OpenVINOGUIActorSinglePassVLA

        policy = OpenVINOGUIActorSinglePassVLA(
            ov_ir_dir=openvino_dir,
            ov_device=ov_device,
            enable_rolling_kv=True,
            max_history_steps=max_history_steps,
            enable_token_pruning=enable_token_pruning,
            target_token_budget=target_token_budget,
        )
        policy.eval()
        tensor_frames = []
        pil_frames = [
            Image.fromarray(np.full((h, w, 3), 50 + i * 50, dtype=np.uint8), mode="RGB")
            for i in range(2)
        ]
    else:
        raise ValueError(f"Unsupported backend={backend!r}; expected pure_rgb, gui_actor_3b, or openvino")

    mem_state = RollingMemoryState(max_history_steps=max_history_steps)
    latencies_ms: List[float] = []
    rss_samples_mb: List[Tuple[int, Optional[float]]] = []
    vram_samples_mb: List[Tuple[int, float]] = []
    max_seen_history = 0

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for step_idx in range(n_steps):
            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            if b_name == "pure_rgb":
                out = policy(
                    images=tensor_frames[step_idx % 2],
                    goals=["Click target control"],
                    cursor_xy=torch.tensor([[0.25 + 0.002 * step_idx, 0.5]], device=device),
                    memory_state=mem_state,
                )
                mem_state = out.memory_state
            else:
                out = policy(
                    images=[pil_frames[step_idx % 2]],
                    queries=["Click target control"],
                    memory_state=mem_state,
                    cursor_pre_xy=torch.tensor([[0.25 + 0.002 * step_idx, 0.5]], device=device if b_name != "openvino" else "cpu"),
                )
                if isinstance(out, dict) and out.get("memory_state") is not None:
                    mem_state = out["memory_state"]

            if use_cuda:
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hist_len = len(getattr(mem_state, "step_summaries", []))
            if hist_len > max_seen_history:
                max_seen_history = hist_len

            if step_idx in (0, 15, 31, 63, n_steps - 1):
                rss_samples_mb.append((step_idx + 1, _get_process_rss_mb()))
                if use_cuda:
                    vram_samples_mb.append(
                        (step_idx + 1, round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 3))
                    )

    cold_start_ms = latencies_ms[0]
    warm = np.array(latencies_ms[1:], dtype=np.float64)
    p50_ms = float(np.percentile(warm, 50))
    p95_ms = float(np.percentile(warm, 95))
    p99_ms = float(np.percentile(warm, 99))
    mean_ms = float(np.mean(warm))

    rss_by_step = {s: v for s, v in rss_samples_mb if v is not None}
    rss_step16 = rss_by_step.get(min(16, n_steps))
    rss_final = rss_by_step.get(n_steps)
    rss_growth_after_16_mb = (
        round(rss_final - rss_step16, 3) if (rss_step16 is not None and rss_final is not None) else None
    )

    vram_by_step = {s: v for s, v in vram_samples_mb}
    vram_step16 = vram_by_step.get(min(16, n_steps))
    vram_final = vram_by_step.get(n_steps)
    vram_growth_after_16_mb = (
        round(vram_final - vram_step16, 3) if (vram_step16 is not None and vram_final is not None) else None
    )

    history_bounded = (1 <= max_seen_history <= max_history_steps) if b_name == "pure_rgb" else (max_seen_history <= max_history_steps)
    return {
        "backend": b_name,
        "device": ov_device if b_name == "openvino" else device,
        "steps": n_steps,
        "resolution_hw": [h, w],
        "max_history_steps": max_history_steps,
        "max_observed_history_len": max_seen_history,
        "rolling_history_bounded": history_bounded,
        "cold_start_ms": round(cold_start_ms, 3),
        "warm_p50_ms": round(p50_ms, 3),
        "warm_p95_ms": round(p95_ms, 3),
        "warm_p99_ms": round(p99_ms, 3),
        "warm_mean_ms": round(mean_ms, 3),
        "budget_ms": float(max_p95_ms),
        "under_p95_budget": bool(p95_ms < float(max_p95_ms)),
        "rss_samples_mb": rss_by_step,
        "rss_growth_after_step16_mb": rss_growth_after_16_mb,
        "cuda_vram_samples_mb": vram_by_step,
        "cuda_vram_growth_after_step16_mb": vram_growth_after_16_mb,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 3 VLA 100-step stateful stress profiler.")
    parser.add_argument("--backend", default="pure_rgb", choices=["pure_rgb", "gui_actor_3b", "openvino"])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max-history-steps", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--openvino-dir", type=str, default=None)
    parser.add_argument("--ov-device", type=str, default="CPU")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--no-dry-run", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(argv)

    rep = profile_vla_stateful_session(
        backend=args.backend,
        steps=args.steps,
        resolution_hw=(args.height, args.width),
        max_history_steps=args.max_history_steps,
        device=args.device,
        checkpoint_path=args.checkpoint,
        openvino_dir=args.openvino_dir,
        ov_device=args.ov_device,
        dry_run=not args.no_dry_run,
    )
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
