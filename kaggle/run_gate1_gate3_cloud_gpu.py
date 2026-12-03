"""Kaggle Cloud GPU Runner: Phase 1 ScreenSpot-Pro + Phase 2 1080p Loader + Phase 3 CUDA Profiling.

Runs inside Kaggle Tesla T4 (CUDA, internet enabled):
1. Clones `origin/forge-bounded-agency` and `microsoft/GUI-Actor`.
2. Runs Phase 2 multi-worker 1080p LeRobot v3.0 DataLoader benchmark on Linux worker.
3. Runs Phase 3 100-step stateful `PureRGBVLAPolicy` CUDA 1080p profiler + TRT/CUDA Graph parity gate.
4. Downloads `Voxel51/ScreenSpot-Pro` from HuggingFace (Pure-RGB annotations + images) and
   evaluates `microsoft/GUI-Actor-3B-Qwen2.5-VL` single-pass (0-generate) on CUDA FP16.
5. Profiles real `MSGUIActorSinglePassVLA` (`microsoft/GUI-Actor-3B-Qwen2.5-VL`) warm CUDA latency & VRAM.
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
import zipfile

from PIL import Image


def run_live(cmd: List[str], log_path: str, env: Dict[str, str]) -> int:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        return proc.wait()


def evaluate_screenspot_pro_cuda(
    *,
    repo: str,
    model_id: str,
    max_samples: int,
    max_pixels: int,
    out_dir: Path,
) -> Dict[str, Any]:
    sys.path.insert(0, repo)
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    from avcs.eval.screenspot_pro import load_screenspot_pro
    from avcs.eval.showdown import bootstrap_confidence_interval, wilson_score_interval
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    ss_dir = Path("/kaggle/working/data_screenspot_pro")
    print(f"\n[ScreenSpot-Pro] Downloading Voxel51/ScreenSpot-Pro -> {ss_dir} ...", flush=True)
    snapshot_download(
        repo_id="Voxel51/ScreenSpot-Pro",
        repo_type="dataset",
        local_dir=str(ss_dir),
    )
    all_samples = load_screenspot_pro(str(ss_dir), limit=None)
    # Stratified sample across app categories so small icons & every domain are covered cleanly.
    if max_samples > 0 and len(all_samples) > max_samples:
        by_cat: Dict[str, List[Any]] = {}
        for s in all_samples:
            by_cat.setdefault(s.app_category, []).append(s)
        selected: List[Any] = []
        idx = 0
        cats = sorted(by_cat.keys())
        while len(selected) < max_samples:
            progressed = False
            for cat in cats:
                bucket = by_cat[cat]
                if idx < len(bucket):
                    selected.append(bucket[idx])
                    progressed = True
                    if len(selected) >= max_samples:
                        break
            if not progressed:
                break
            idx += 1
        samples = selected
    else:
        samples = all_samples

    valid_img_samples = [s for s in samples if s.image_bytes]
    print(
        f"[ScreenSpot-Pro] Loaded {len(all_samples)} total annotations; evaluating {len(valid_img_samples)}/{len(samples)} with RGB images.",
        flush=True,
    )
    if not valid_img_samples:
        raise RuntimeError("No ScreenSpot-Pro RGB images found after snapshot_download!")

    t_load0 = time.perf_counter()
    model = MSGUIActorSinglePassVLA(
        model_name=model_id,
        max_pixels=max_pixels,
        backbone_dtype="float16",
        dry_run=False,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    load_s = time.perf_counter() - t_load0
    print(f"[ScreenSpot-Pro] Loaded {model_id} in {load_s:.1f}s on CUDA FP16.", flush=True)

    torch.cuda.reset_peak_memory_stats("cuda")
    results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    small_hits = 0
    small_strict = 0
    small_total = 0
    hits = 0
    strict_hits = 0
    total_generate_calls = 0

    for idx, sample in enumerate(valid_img_samples):
        with Image.open(io.BytesIO(sample.image_bytes)) as im:
            rgb = im.convert("RGB")
        sw, sh = sample.screen_size

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(
                images=[rgb],
                queries=[sample.instruction],
            )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx > 0:
            latencies.append(dt_ms)

        total_generate_calls += int(out.get("generate_calls", 0))
        coords = out["target_coords"][0].detach().cpu().tolist()
        px = int(round(float(coords[0]) * sw))
        py = int(round(float(coords[1]) * sh))
        bx1, by1, bx2, by2 = sample.target_bbox
        dx = max(0.0, float(bx1 - px), float(px - bx2))
        dy = max(0.0, float(by1 - py), float(py - by2))
        edge_dist = math.hypot(dx, dy)
        center_l2 = math.hypot(float(px - sample.target_center[0]), float(py - sample.target_center[1]))
        is_strict = (bx1 <= px <= bx2) and (by1 <= py <= by2)
        is_hit = is_strict or (edge_dist <= 15.0)

        hits += int(is_hit)
        strict_hits += int(is_strict)
        if sample.is_small_icon:
            small_total += 1
            small_hits += int(is_hit)
            small_strict += int(is_strict)

        results.append({
            "id": sample.id,
            "app_category": sample.app_category,
            "is_small_icon": sample.is_small_icon,
            "screen_size": list(sample.screen_size),
            "pred_xy": [px, py],
            "target_bbox": list(sample.target_bbox),
            "strict_hit": is_strict,
            "hit_at_15px": is_hit,
            "center_l2_px": round(center_l2, 2),
            "latency_ms": round(dt_ms, 2),
        })
        if (idx + 1) % 25 == 0 or (idx + 1) == len(valid_img_samples):
            print(
                f"  [ScreenSpot-Pro {idx+1}/{len(valid_img_samples)}] "
                f"strict={strict_hits}/{idx+1} ({100.0*strict_hits/(idx+1):.2f}%) | "
                f"@15px={hits}/{idx+1} ({100.0*hits/(idx+1):.2f}%) | last={dt_ms:.1f}ms",
                flush=True,
            )

    total = len(results)
    w_lo, w_hi = wilson_score_interval(strict_hits, total, confidence=0.95)
    b_lo, b_hi = bootstrap_confidence_interval([r["strict_hit"] for r in results], n_resamples=1000, confidence=0.95, seed=42)
    peak_vram_mb = round(torch.cuda.max_memory_allocated("cuda") / (1024.0 * 1024.0), 2)

    cat_stats: Dict[str, Dict[str, Any]] = {}
    for r in results:
        c = cat_stats.setdefault(r["app_category"], {"total": 0, "strict_hits": 0, "hits_15px": 0})
        c["total"] += 1
        c["strict_hits"] += int(r["strict_hit"])
        c["hits_15px"] += int(r["hit_at_15px"])
    for c in cat_stats.values():
        c["strict_accuracy"] = round(100.0 * c["strict_hits"] / max(1, c["total"]), 2)
        c["accuracy_15px"] = round(100.0 * c["hits_15px"] / max(1, c["total"]), 2)

    report = {
        "benchmark": "screenspot-pro",
        "dataset_source": "Voxel51/ScreenSpot-Pro",
        "evaluation_mode": "cuda_zero_shot_single_pass",
        "model": model_id,
        "hardware": torch.cuda.get_device_name(0),
        "precision": "fp16",
        "max_pixels": max_pixels,
        "total_dataset_annotations": len(all_samples),
        "sample_count": total,
        "strict_hits": strict_hits,
        "strict_accuracy": round((strict_hits / max(1, total)) * 100.0, 2),
        "hits": hits,
        "accuracy": round((hits / max(1, total)) * 100.0, 2),
        "wilson_95_ci": [round(w_lo * 100.0, 2), round(w_hi * 100.0, 2)],
        "bootstrap_95_ci": [round(b_lo * 100.0, 2), round(b_hi * 100.0, 2)],
        "small_icon_count": small_total,
        "small_icon_strict_recall": round((small_strict / max(1, small_total)) * 100.0, 2),
        "small_icon_recall": round((small_hits / max(1, small_total)) * 100.0, 2),
        "median_center_l2_px": round(float(np.median([r["center_l2_px"] for r in results])), 2),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 1) if latencies else 0.0,
        "cuda_peak_vram_mb": peak_vram_mb,
        "generate_calls": total_generate_calls,
        "model_load_s": round(load_s, 2),
        "category_breakdown": cat_stats,
        "results": results,
    }
    report_path = out_dir / "phase1_screenspot_pro_cuda.json"
    summary_only = {k: v for k, v in report.items() if k != "results"}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "phase1_screenspot_pro_cuda_summary.json").write_text(
        json.dumps(summary_only, indent=2), encoding="utf-8"
    )
    return summary_only


def main() -> None:
    import torch

    print("Cloud GPU Environment Check:", flush=True)
    print(
        f"PyTorch={torch.__version__} | CUDA={torch.cuda.is_available()} | "
        f"GPUs={torch.cuda.device_count()} | "
        f"Device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers>=4.45.0",
            "accelerate",
            "datasets",
            "huggingface_hub",
            "qwen-vl-utils",
            "torchvision",
            "pyyaml",
            "pyarrow",
            "av",
            "psutil",
        ],
        check=True,
    )

    repo = "/tmp/AVCS-v1"
    if not os.path.exists(repo):
        subprocess.run(
            ["git", "clone", "-b", "forge-bounded-agency", "https://github.com/nandkishorrathodk-art/AVCS-v1.git", repo],
            check=True,
        )
    os.chdir(repo)
    subprocess.run(["git", "fetch", "origin", "forge-bounded-agency"], check=True)
    subprocess.run(["git", "checkout", "forge-bounded-agency"], check=True)
    subprocess.run(["git", "pull", "origin", "forge-bounded-agency"], check=True)
    subprocess.run(["git", "log", "-n", "1", "--oneline"], check=True)

    if not os.path.isfile("/tmp/GUI-Actor/src/gui_actor/modeling_qwen25vl.py"):
        if os.path.exists("/tmp/GUI-Actor"):
            shutil.rmtree("/tmp/GUI-Actor", ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/microsoft/GUI-Actor.git", "/tmp/GUI-Actor"],
            check=True,
        )

    out_dir = Path("/kaggle/working/cloud_gpu_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = repo

    # 1. Phase 2 1080p multi-worker DataLoader benchmark on Linux cloud host
    rc1 = run_live(
        [
            sys.executable, "-u", "-m", "benchmarks.benchmark_lerobot_v3_loader",
            "--workers", "4", "--batch-size", "8", "--epochs", "2",
            "--output", str(out_dir / "phase2_lerobot_v3_loader_kaggle.json"),
        ],
        "/kaggle/working/phase2_loader.log",
        env,
    )
    print(f"[Task 1] LeRobot v3 1080p Loader Benchmark exit={rc1}", flush=True)

    # 2. Phase 3 100-step stateful CUDA 1080p profiler + TRT/CUDA parity validation
    rc2 = run_live(
        [
            sys.executable, "-u", "-m", "avcs.runtime.vla_profiler",
            "--backend", "pure_rgb", "--device", "cuda", "--height", "1080", "--width", "1920",
            "--steps", "100", "--output", str(out_dir / "phase3_pure_rgb_cuda_1080p_profile.json"),
        ],
        "/kaggle/working/phase3_cuda_profiler.log",
        env,
    )
    rc3 = run_live(
        [
            sys.executable, "-u", "-m", "avcs.train.trt_export",
            "--output", str(out_dir / "phase3_cuda_parity_validation.json"),
        ],
        "/kaggle/working/phase3_trt_parity.log",
        env,
    )
    print(f"[Task 2] CUDA Profiler exit={rc2}, TRT Parity exit={rc3}", flush=True)

    # 3. Phase 1 ScreenSpot-Pro real dataset evaluation on CUDA FP16
    ss_summary = evaluate_screenspot_pro_cuda(
        repo=repo,
        model_id="microsoft/GUI-Actor-3B-Qwen2.5-VL",
        max_samples=250,
        max_pixels=1003520,
        out_dir=out_dir,
    )
    print("SCREENSPOT-PRO-SUMMARY:", json.dumps(ss_summary, indent=2), flush=True)

    # Copy summaries directly to /kaggle/working and bundle zip
    for jf in out_dir.glob("*.json"):
        shutil.copy2(jf, Path("/kaggle/working") / jf.name)

    zip_path = Path("/kaggle/working/avcs_cloud_gpu_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out_dir.glob("*.json"):
            zf.write(f, arcname=f"cloud_gpu_results/{f.name}")
        for lf in Path("/kaggle/working").glob("*.log"):
            zf.write(lf, arcname=f"logs/{lf.name}")
    print(f"Cloud GPU bundle complete: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
