"""Option A Cloud GPU Feasibility Sweep: Latency (<350 ms), Pixel Budget, Compile & Accuracy.

Evaluates `FastVLAInferenceEngine` (`GUI-Actor-3B-Qwen2.5-VL` single-pass) on any NVIDIA
Cloud GPU (T4, L4, A10G, RTX 4090, H100) across visual pixel budgets, precision dtypes,
and optional `torch.compile`, alongside loopback TurboJPEG + WebSocket serving telemetry
and Showdown-Clicks accuracy.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avcs.runtime.turbo_jpeg import encode_turbo_jpeg
from avcs.runtime.vla_engine import FastVLAInferenceEngine


DEFAULT_PIXEL_BUDGETS = (105840, 214032, 373248, 501760)
DEFAULT_DTYPE = "auto"


@dataclasses.dataclass
class SweepRow:
    backbone_dtype: str
    compiled: bool
    max_pixels: int
    approx_visual_tokens: int
    cold_start_ms: float
    warm_p50_ms: float
    warm_p95_ms: float
    warm_mean_ms: float
    ws_server_p50_ms: Optional[float]
    ws_server_p95_ms: Optional[float]
    ws_payload_kb: Optional[float]
    peak_vram_mb: float
    showdown_evaluated: int
    showdown_strict_pct: Optional[float]
    showdown_15px_pct: Optional[float]
    showdown_wilson_95_ci: Optional[List[float]]
    latency_budget_ms: float
    under_p95_budget: bool
    accuracy_floor_pct: float
    passes_option_a_gate: bool
    compile_note: str = ""


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def collect_hardware_info(device: str) -> Dict[str, Any]:
    """Collect CUDA/CPU environment telemetry without assuming GPU capabilities."""
    cuda_ok = device.startswith("cuda") and torch.cuda.is_available()
    flash_attn_ok = importlib.util.find_spec("flash_attn") is not None
    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "target_device": device,
        "cpu_count": os.cpu_count() or 1,
        "flash_attn_installed": flash_attn_ok,
    }
    if cuda_ok:
        major, minor = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{major}.{minor}",
            "native_bf16_supported": major >= 8,
            "native_fp8_tensorcore_supported": (major > 8) or (major == 8 and minor >= 9),
            "total_vram_mb": round(props.total_memory / (1024.0 * 1024.0), 1),
        })
    return info


def _make_probe_frames(count: int, width: int = 1280, height: int = 800) -> List[Image.Image]:
    """Generate distinct structured desktop-like RGB frames so no cache short-circuits."""
    frames: List[Image.Image] = []
    for idx in range(max(1, count)):
        arr = np.full((height, width, 3), 240, dtype=np.uint8)
        arr[height - 48 :, :] = 32
        x0 = 60 + (idx * 37) % max(120, width - 360)
        y0 = 70 + (idx * 29) % max(120, height - 260)
        arr[y0 : y0 + 180, x0 : x0 + 280] = 255
        arr[y0 : y0 + 28, x0 : x0 + 280] = (45, 95, 190)
        arr[y0 + 120 : y0 + 156, x0 + 24 : x0 + 132] = (30, 140, 80)
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


def _update_engine_pixel_budget(engine: FastVLAInferenceEngine, max_pixels: int) -> None:
    """Propagate max_pixels budget into both engine and wrapped single-pass processor."""
    engine.max_pixels = int(max_pixels)
    model = getattr(engine, "model", None)
    if model is None:
        return
    if hasattr(model, "max_pixels"):
        model.max_pixels = int(max_pixels)
    proc = getattr(model, "processor", None)
    ip = getattr(proc, "image_processor", None) if proc is not None else None
    if ip is not None and max_pixels > 0:
        min_px = min(256 * 28 * 28, int(max_pixels))
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = min_px
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = int(max_pixels)
        if isinstance(getattr(ip, "size", None), dict):
            ip.size["shortest_edge"] = min_px
            ip.size["longest_edge"] = int(max_pixels)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def measure_warm_engine_latency(
    engine: FastVLAInferenceEngine,
    *,
    warmup_steps: int = 3,
    measure_steps: int = 20,
    width: int = 1280,
    height: int = 800,
) -> Dict[str, float]:
    """Measure cold-start step and steady-state warm inference latency on distinct frames."""
    frames = _make_probe_frames(max(warmup_steps, 1) + max(measure_steps, 1), width=width, height=height)
    device = engine.device
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    cold_ms = 0.0
    for idx in range(max(1, warmup_steps)):
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        engine.act(
            frames[idx],
            instruction="Click the Launch button",
            canvas_w=width,
            canvas_h=height,
            session_id="option_a_warmup",
        )
        _sync_if_cuda(device)
        dt = (time.perf_counter() - t0) * 1000.0
        if idx == 0:
            cold_ms = dt

    latencies: List[float] = []
    for step_idx in range(max(1, measure_steps)):
        frame = frames[max(1, warmup_steps) + step_idx]
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        engine.act(
            frame,
            instruction=f"Click toolbar item {step_idx}",
            canvas_w=width,
            canvas_h=height,
            session_id="option_a_steady",
        )
        _sync_if_cuda(device)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    lat_sorted = sorted(latencies)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    return {
        "cold_start_ms": round(cold_ms, 2),
        "warm_p50_ms": round(_percentile(lat_sorted, 0.50), 2),
        "warm_p95_ms": round(_percentile(lat_sorted, 0.95), 2),
        "warm_mean_ms": round(sum(lat_sorted) / len(lat_sorted), 2),
        "peak_vram_mb": peak_vram_mb,
    }


def measure_ws_roundtrip_latency(
    engine: FastVLAInferenceEngine,
    *,
    steps: int = 8,
    width: int = 1280,
    height: int = 800,
    jpeg_quality: int = 68,
    api_key: str = "avcs-option-a-bench-key",
) -> Dict[str, Optional[float]]:
    """Measure TurboJPEG encode + authenticated WebSocket /ws/act server pipeline latency."""
    if steps <= 0:
        return {"ws_server_p50_ms": None, "ws_server_p95_ms": None, "ws_payload_kb": None}
    try:
        from fastapi.testclient import TestClient
        from avcs.runtime import vla_server
    except ImportError:
        return {"ws_server_p50_ms": None, "ws_server_p95_ms": None, "ws_payload_kb": None}

    frames = _make_probe_frames(steps + 1, width=width, height=height)
    prev_engine = vla_server.get_fast_engine()
    prev_key = vla_server.get_api_key()
    vla_server.set_fast_engine(engine)
    vla_server.set_api_key(api_key)
    server_totals: List[float] = []
    payload_sizes_kb: List[float] = []
    try:
        client = TestClient(vla_server.app)
        with client.websocket_connect(
            f"/ws/act?instruction=Click+Save&width={width}&height={height}",
            headers={"X-API-Key": api_key},
        ) as ws:
            for idx in range(steps):
                jpeg_bytes = encode_turbo_jpeg(frames[idx], quality=jpeg_quality)
                header_bytes = json.dumps(
                    {"instruction": f"Click Save {idx}", "width": width, "height": height, "seq": idx}
                ).encode("utf-8")
                packet = len(header_bytes).to_bytes(4, byteorder="big") + header_bytes + jpeg_bytes
                ws.send_bytes(packet)
                resp = ws.receive_json()
                payload_sizes_kb.append(len(jpeg_bytes) / 1024.0)
                if (idx > 0 or steps == 1) and "total_server_ms" in resp:
                    server_totals.append(float(resp["total_server_ms"]))
    finally:
        vla_server.set_fast_engine(prev_engine)
        vla_server.set_api_key(prev_key)

    sorted_totals = sorted(server_totals)
    return {
        "ws_server_p50_ms": round(_percentile(sorted_totals, 0.50), 2) if sorted_totals else None,
        "ws_server_p95_ms": round(_percentile(sorted_totals, 0.95), 2) if sorted_totals else None,
        "ws_payload_kb": round(sum(payload_sizes_kb) / max(1, len(payload_sizes_kb)), 2),
    }


def _evaluate_showdown_slice(
    engine: FastVLAInferenceEngine,
    *,
    max_pixels: int,
    eval_limit: int,
    cache_dir: str,
    dry_run: bool,
) -> Dict[str, Any]:
    if dry_run or eval_limit == 0:
        return {"evaluated": 0, "strict_pct": None, "hit_15px_pct": None, "wilson_95_ci": None}

    # Load by explicit file path so the pip-installed `kaggle` package on Kaggle workers
    # never shadows `<repo>/kaggle/eval_gui_actor_showdown.py`.
    eval_gui_actor_showdown = sys.modules.get("avcs_repo_eval_gui_actor_showdown")
    if eval_gui_actor_showdown is None:
        eval_path = REPO_ROOT / "kaggle" / "eval_gui_actor_showdown.py"
        spec = importlib.util.spec_from_file_location("avcs_repo_eval_gui_actor_showdown", eval_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load Showdown evaluator from {eval_path}")
        eval_gui_actor_showdown = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = eval_gui_actor_showdown
        spec.loader.exec_module(eval_gui_actor_showdown)

    eff_limit: Optional[int] = None if int(eval_limit) < 0 else int(eval_limit)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_out = tf.name
    try:
        summary = eval_gui_actor_showdown.run_evaluation(
            limit=eff_limit,
            output_path=tmp_out,
            cache_dir=cache_dir,
            max_pixels=int(max_pixels),
            preloaded_model=engine.model,
        )
    finally:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
    sub = summary.get("subpixel_argmax", {})
    return {
        "evaluated": int(summary.get("evaluated_samples", 0)),
        "coverage_complete": bool(summary.get("coverage_complete", False)),
        "strict_pct": float(sub["accuracy_percent"]) if "accuracy_percent" in sub else None,
        "hit_15px_pct": float(sub["hit_15px_percent"]) if "hit_15px_percent" in sub else None,
        "wilson_95_ci": list(sub["wilson_95_ci"]) if "wilson_95_ci" in sub else None,
    }


def _build_engine(
    *,
    checkpoint_path: Optional[str],
    device: str,
    backbone_dtype: str,
    max_pixels: int,
    compile_backbone: bool,
    dry_run: bool,
    base_model_only: bool = False,
) -> Tuple[FastVLAInferenceEngine, str]:
    if dry_run or (not checkpoint_path and not base_model_only):
        engine = FastVLAInferenceEngine(
            device=device,
            backbone_dtype=backbone_dtype,
            dry_run=True,
            max_pixels=max_pixels,
            model_backend="gui_actor_3b",
            compile_backbone=False,
        )
        note = "dry_run"
        if compile_backbone:
            note = "compile_skipped_in_dry_run"
        return engine, note

    if base_model_only or not checkpoint_path:
        engine = FastVLAInferenceEngine(
            device=device,
            backbone_dtype=backbone_dtype,
            dry_run=False,
            checkpoint_path=None,
            max_pixels=max_pixels,
            model_backend="gui_actor_3b",
            compile_backbone=compile_backbone,
        )
    else:
        engine = FastVLAInferenceEngine.from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            backbone_dtype=backbone_dtype,
            dry_run=False,
            max_pixels=max_pixels,
            model_backend="gui_actor_3b",
            compile_backbone=compile_backbone,
        )
    compiled_ok = bool(getattr(engine, "_backbone_compiled", False))
    note = "torch.compile_active" if compiled_ok else ("torch.compile_failed_fallback_eager" if compile_backbone else "")
    if base_model_only:
        note = f"base_model_only;{note}" if note else "base_model_only"
    return engine, note


def run_option_a_sweep(
    *,
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
    dtypes: Sequence[str] = (DEFAULT_DTYPE,),
    compile_modes: Sequence[bool] = (False,),
    pixel_budgets: Sequence[int] = DEFAULT_PIXEL_BUDGETS,
    warmup_steps: int = 3,
    measure_steps: int = 20,
    ws_steps: int = 8,
    eval_limit: int = 0,
    cache_dir: str = "data/showdown-clicks-dev",
    latency_budget_ms: float = 350.0,
    accuracy_floor_pct: float = 50.0,
    dry_run: bool = False,
    base_model_only: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full Option A GPU latency/accuracy feasibility sweep."""
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hw = collect_hardware_info(resolved_device)
    rows: List[SweepRow] = []

    def _build_report() -> Dict[str, Any]:
        return {
            "benchmark": "option_a_cloud_gpu_feasibility_sweep",
            "dry_run": bool(dry_run or (not checkpoint_path and not base_model_only)),
            "base_model_only": bool(base_model_only),
            "checkpoint_path": checkpoint_path,
            "hardware": hw,
            "latency_budget_ms": float(latency_budget_ms),
            "accuracy_floor_pct": float(accuracy_floor_pct),
            "any_latency_pass": any(r.under_p95_budget for r in rows),
            "any_full_option_a_pass": any(r.passes_option_a_gate for r in rows),
            "results": [dataclasses.asdict(r) for r in rows],
        }

    def _flush_report() -> Dict[str, Any]:
        rep = _build_report()
        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    for dtype in dtypes:
        for use_compile in compile_modes:
            engine, compile_note = _build_engine(
                checkpoint_path=checkpoint_path,
                device=resolved_device,
                backbone_dtype=dtype,
                max_pixels=int(pixel_budgets[0]),
                compile_backbone=bool(use_compile),
                dry_run=dry_run,
                base_model_only=base_model_only,
            )
            try:
                for budget in pixel_budgets:
                    budget_int = int(budget)
                    _update_engine_pixel_budget(engine, budget_int)
                    approx_tokens = max(1, round(budget_int / (28 * 28)))
                    lat_stats = measure_warm_engine_latency(
                        engine,
                        warmup_steps=warmup_steps,
                        measure_steps=measure_steps,
                    )
                    ws_stats = measure_ws_roundtrip_latency(engine, steps=ws_steps)
                    acc_stats = _evaluate_showdown_slice(
                        engine,
                        max_pixels=budget_int,
                        eval_limit=eval_limit,
                        cache_dir=cache_dir,
                        dry_run=dry_run,
                    )
                    under_lat = lat_stats["warm_p95_ms"] < latency_budget_ms
                    strict_pct = acc_stats["strict_pct"]
                    acc_ok = (strict_pct is not None) and (strict_pct >= accuracy_floor_pct)
                    effective_note = getattr(engine, "_compile_fallback_note", "") or compile_note
                    rows.append(
                        SweepRow(
                            backbone_dtype=dtype,
                            compiled=bool(getattr(engine, "_backbone_compiled", False)),
                            max_pixels=budget_int,
                            approx_visual_tokens=approx_tokens,
                            cold_start_ms=lat_stats["cold_start_ms"],
                            warm_p50_ms=lat_stats["warm_p50_ms"],
                            warm_p95_ms=lat_stats["warm_p95_ms"],
                            warm_mean_ms=lat_stats["warm_mean_ms"],
                            ws_server_p50_ms=ws_stats["ws_server_p50_ms"],
                            ws_server_p95_ms=ws_stats["ws_server_p95_ms"],
                            ws_payload_kb=ws_stats["ws_payload_kb"],
                            peak_vram_mb=lat_stats["peak_vram_mb"],
                            showdown_evaluated=acc_stats["evaluated"],
                            showdown_strict_pct=strict_pct,
                            showdown_15px_pct=acc_stats["hit_15px_pct"],
                            showdown_wilson_95_ci=acc_stats["wilson_95_ci"],
                            latency_budget_ms=float(latency_budget_ms),
                            under_p95_budget=under_lat,
                            accuracy_floor_pct=float(accuracy_floor_pct),
                            passes_option_a_gate=bool(under_lat and acc_ok),
                            compile_note=effective_note,
                        )
                    )
                    _flush_report()
            finally:
                del engine
                if resolved_device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return _flush_report()


def _format_summary_table(report: Dict[str, Any]) -> str:
    lines = [
        f"Hardware: {report['hardware'].get('gpu_name', report['hardware'].get('target_device'))} "
        f"(CUDA={report['hardware'].get('cuda_available')}, BF16={report['hardware'].get('native_bf16_supported', False)})",
        "dtype | compiled | max_px (tok) | warm P50 ms | warm P95 ms | WS P95 ms | VRAM MB | Showdown Strict | Option A Gate",
        "------|----------|--------------|-------------|-------------|-----------|---------|-----------------|--------------",
    ]
    for r in report["results"]:
        strict_str = f"{r['showdown_strict_pct']:.2f}%" if r["showdown_strict_pct"] is not None else "skipped"
        ws_str = f"{r['ws_server_p95_ms']:.1f}" if r["ws_server_p95_ms"] is not None else "-"
        gate_str = "PASS" if r["passes_option_a_gate"] else ("LAT_ONLY" if r["under_p95_budget"] else "FAIL")
        lines.append(
            f"{r['backbone_dtype']} | {r['compiled']} | {r['max_pixels']} (~{r['approx_visual_tokens']}) | "
            f"{r['warm_p50_ms']:.1f} | {r['warm_p95_ms']:.1f} | {ws_str} | {r['peak_vram_mb']:.1f} | {strict_str} | {gate_str}"
        )
    return "\n".join(lines)


L4_GATE_A1_PIXEL_BUDGETS = (501760, 752640, 1003520)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Option A Cloud GPU Latency + Accuracy Feasibility Sweep")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained gui_actor_3b .pt checkpoint")
    parser.add_argument(
        "--base-model-only",
        action="store_true",
        help="Evaluate untouched HuggingFace microsoft/GUI-Actor-3B-Qwen2.5-VL without a fine-tuned .pt checkpoint",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=["l4-gate-a1"],
        help="Optional preset (`l4-gate-a1`: base-model-only, bf16, compile, 501760/752640/1003520 px, floor 65%%)",
    )
    parser.add_argument("--device", type=str, default=None, help="Target device: cuda or cpu (default: auto)")
    parser.add_argument("--dtypes", nargs="+", default=None, choices=["auto", "fp16", "bf16"])
    parser.add_argument("--compile", action="store_true", help="Also sweep torch.compile(dynamic=True)")
    parser.add_argument("--no-compile", action="store_true", help="Skip torch.compile even when a preset enables it")
    parser.add_argument("--pixel-budgets", nargs="+", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--ws-steps", type=int, default=8)
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="Showdown-Clicks sample count per budget (0=skip, -1=full 557-sample dataset)",
    )
    parser.add_argument("--cache-dir", type=str, default="data/showdown-clicks-dev")
    parser.add_argument("--latency-budget-ms", type=float, default=350.0)
    parser.add_argument("--accuracy-floor-pct", type=float, default=None)
    parser.add_argument("--download-hf-model", action="store_true", help="Explicitly pre-download microsoft/GUI-Actor-3B-Qwen2.5-VL to HF cache")
    parser.add_argument("--dry-run", action="store_true", help="Run dry single-pass sweep without 3B weights")
    parser.add_argument("--output", type=str, default="benchmarks/results/option_a_cloud_gpu_sweep.json")
    return parser


def resolve_cli_options(args: argparse.Namespace) -> argparse.Namespace:
    if args.preset == "l4-gate-a1":
        if args.dtypes is None:
            args.dtypes = ["bf16"]
        if args.pixel_budgets is None:
            args.pixel_budgets = list(L4_GATE_A1_PIXEL_BUDGETS)
        if args.accuracy_floor_pct is None:
            args.accuracy_floor_pct = 65.0
        args.base_model_only = True
        args.compile = True
    else:
        if args.dtypes is None:
            args.dtypes = ["auto"]
        if args.pixel_budgets is None:
            args.pixel_budgets = list(DEFAULT_PIXEL_BUDGETS)
        if args.accuracy_floor_pct is None:
            args.accuracy_floor_pct = 50.0
    if getattr(args, "no_compile", False):
        args.compile = False
    return args


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_cli_parser()
    args = resolve_cli_options(parser.parse_args(argv))

    if args.download_hf_model and not args.dry_run:
        from huggingface_hub import snapshot_download

        print("[HF] Downloading microsoft/GUI-Actor-3B-Qwen2.5-VL into local HF cache...", flush=True)
        snapshot_download("microsoft/GUI-Actor-3B-Qwen2.5-VL")

    if not args.dry_run and not args.checkpoint and not args.base_model_only:
        raise SystemExit(
            "Pass --checkpoint <path> or --base-model-only for real GPU evaluation, or --dry-run for local smoke testing."
        )

    compile_modes = (False, True) if args.compile else (False,)
    report = run_option_a_sweep(
        checkpoint_path=args.checkpoint,
        device=args.device,
        dtypes=args.dtypes,
        compile_modes=compile_modes,
        pixel_budgets=args.pixel_budgets,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        ws_steps=args.ws_steps,
        eval_limit=args.eval_limit,
        cache_dir=args.cache_dir,
        latency_budget_ms=args.latency_budget_ms,
        accuracy_floor_pct=args.accuracy_floor_pct,
        dry_run=args.dry_run,
        base_model_only=args.base_model_only,
        output_path=args.output,
    )
    print(_format_summary_table(report), flush=True)
    print(f"Saved Option A sweep report to: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
