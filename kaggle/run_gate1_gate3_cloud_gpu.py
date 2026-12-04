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

import argparse
import base64
import dataclasses
import gc
import hashlib
import importlib.util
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


def _resolve_github_token() -> Optional[str]:
    """Read GITHUB_TOKEN from Kaggle UserSecretsClient or process environment."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secret = UserSecretsClient().get_secret("GITHUB_TOKEN")
        if isinstance(secret, str) and secret.strip():
            return secret.strip()
    except Exception:
        pass
    env_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    return env_tok or None


def _git_clone_with_retry(
    url: str,
    destination: str,
    *,
    branch: Optional[str] = None,
    token: Optional[str] = None,
) -> None:
    """Retry transient Kaggle worker GitHub failures without interactive auth prompts."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    command = ["git"]
    if token and "github.com" in url:
        basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        command.extend(["-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}"])
    command.extend(["clone", "--depth", "1"])
    if branch:
        command.extend(["-b", branch])
    command.extend([url, destination])
    for attempt in range(1, 4):
        if os.path.exists(destination):
            shutil.rmtree(destination, ignore_errors=True)
        try:
            subprocess.run(command, check=True, env=env)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            delay = 5 * attempt
            print(
                f"[network-retry] Git clone failed (attempt {attempt}/3); "
                f"retrying in {delay}s.",
                flush=True,
            )
            time.sleep(delay)


def _prepare_source_repo(dataset_root: Path, work_root: Path) -> Path:
    """Resolve either Kaggle's pre-extracted dataset layout or a raw source ZIP."""
    extracted = dataset_root / "avcs_eval_source"
    archive = dataset_root / "avcs_eval_source.zip"
    if (extracted / "avcs" / "models" / "gui_actor_singlepass.py").is_file():
        repo = extracted
    elif archive.is_file():
        import zipfile

        work_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            bad_member = bundle.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupt AVCS source bundle member: {bad_member}")
            bundle.extractall(work_root)
        repo = work_root
    else:
        raise FileNotFoundError(
            "AVCS evaluation source dataset contains neither the extracted "
            f"`avcs_eval_source/` tree nor `avcs_eval_source.zip`: {dataset_root}"
        )

    required = (
        repo / "avcs" / "models" / "gui_actor_singlepass.py",
        repo / "avcs" / "eval" / "screenspot_pro.py",
        repo / "kaggle" / "train_vla_gui_actor.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"AVCS source bundle is incomplete: {missing}")
    return repo


def _checkpoint_model_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build the inference model with the recorded Stage 2 module topology."""
    if payload.get("model_backend") != "gui_actor_3b":
        raise ValueError("Checkpoint is not a GUI-Actor-3B AVCS training checkpoint")
    lora = payload.get("lora_config") or {}
    if not isinstance(lora, dict):
        raise ValueError("Checkpoint lora_config must be a mapping")
    return {
        "lora_layers": int(lora.get("lora_layers", 0)),
        "lora_r": int(lora.get("r", 16)),
        "enable_rolling_kv": bool(payload.get("rolling_kv_enabled", False)),
        "enable_flow_drag": bool(payload.get("flow_drag_trained", False)),
        # Pruning remains fail-closed until it has trained weights.
        "enable_token_pruning": False,
        "train_token_pruner": False,
    }


def _load_checkpoint_into_model(repo: str, model: Any, checkpoint_path: Path) -> Dict[str, Any]:
    """Load the repo's checkpoint helper by file path, avoiding Kaggle package shadowing."""
    loader_path = Path(repo) / "kaggle" / "train_vla_gui_actor.py"
    if not loader_path.is_file():
        raise FileNotFoundError(f"Repository checkpoint loader is missing: {loader_path}")
    spec = importlib.util.spec_from_file_location(
        "avcs_repo_train_vla_gui_actor_checkpoint_loader", loader_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load checkpoint helper from {loader_path}")
    module = importlib.util.module_from_spec(spec)
    # Some decorators and type helpers expect their executing module in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    loader = getattr(module, "load_checkpoint_into_model", None)
    if not callable(loader):
        raise ImportError(f"Checkpoint loader function is missing in {loader_path}")
    return loader(model, checkpoint_path)


def _assert_trainable_pointer_restored(
    payload: Dict[str, Any], checkpoint_state: Dict[str, Any], model_state_keys: List[str]
) -> None:
    """Reject a nominally trainable pointer checkpoint if any pointer tensors are absent."""
    if bool(payload.get("pointer_frozen", True)):
        return
    expected = {
        key for key in model_state_keys if key.startswith("backbone.multi_patch_pointer_head.")
    }
    normalized_checkpoint_keys = {
        key[len("module."):] if key.startswith("module.") else key
        for key in checkpoint_state
    }
    restored = expected.intersection(normalized_checkpoint_keys)
    if not expected or restored != expected:
        missing = sorted(expected - restored)
        raise RuntimeError(
            "Checkpoint says its pointer was trainable, but the complete "
            f"GUI-Actor pointer head was not restored (missing={missing[:8]})"
        )


def evaluate_screenspot_pro_cuda(
    *,
    repo: str,
    model_id: str,
    max_samples: int,
    max_pixels: int,
    out_dir: Path,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    sys.path.insert(0, repo)
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    from avcs.eval.screenspot_pro import load_screenspot_pro
    from avcs.eval.showdown import bootstrap_confidence_interval, wilson_score_interval
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    ss_dir = Path("/tmp/data_screenspot_pro")
    ss_dir.mkdir(parents=True, exist_ok=True)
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

    checkpoint_payload: Optional[Dict[str, Any]] = None
    checkpoint_state: Optional[Dict[str, Any]] = None
    checkpoint_sha256: Optional[str] = None
    model_kwargs: Dict[str, Any] = {}
    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Requested AVCS checkpoint is missing: {checkpoint_path}")
        checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(loaded, dict):
            raise ValueError("AVCS checkpoint payload must be a mapping")
        checkpoint_payload = loaded
        checkpoint_state = loaded.get("model_state_dict")
        if not isinstance(checkpoint_state, dict) or not checkpoint_state:
            raise ValueError("AVCS checkpoint has no non-empty model_state_dict")
        model_kwargs = _checkpoint_model_kwargs(loaded)

    t_load0 = time.perf_counter()
    model = MSGUIActorSinglePassVLA(
        model_name=model_id,
        max_pixels=max_pixels,
        backbone_dtype="float16",
        dry_run=False,
        **model_kwargs,
    )
    checkpoint_load: Optional[Dict[str, Any]] = None
    if checkpoint_path is not None:
        checkpoint_load = _load_checkpoint_into_model(repo, model, checkpoint_path)
        if checkpoint_load["unexpected"]:
            raise RuntimeError(
                f"AVCS checkpoint contains unexpected model keys: {checkpoint_load['unexpected'][:8]}"
            )
        if not checkpoint_load["loaded_tensors"]:
            raise RuntimeError("AVCS checkpoint loader restored zero tensors")
        _assert_trainable_pointer_restored(
            checkpoint_payload,
            checkpoint_state,
            list(model.state_dict().keys()),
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
        "evaluation_mode": (
            "cuda_finetuned_checkpoint_single_pass"
            if checkpoint_path is not None
            else "cuda_zero_shot_single_pass"
        ),
        "model": model_id,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_epoch": int(checkpoint_payload.get("epoch", 0)) if checkpoint_payload else None,
        "checkpoint_loaded_tensors": int(checkpoint_load["loaded_tensors"]) if checkpoint_load else 0,
        "checkpoint_pointer_frozen": bool(checkpoint_payload.get("pointer_frozen", True)) if checkpoint_payload else None,
        "token_pruning_enabled": False,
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
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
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

    source_dataset_root = Path("/kaggle/input/avcs-eval-source-bundle")
    if source_dataset_root.exists():
        repo = str(_prepare_source_repo(
            source_dataset_root,
            Path("/kaggle/working/avcs_eval_source"),
        ))
        print(f"[source-bundle] Using AVCS source tree at {repo}.", flush=True)
    else:
        gh_token = _resolve_github_token()
        repo = "/tmp/AVCS-v1"
        _git_clone_with_retry(
            "https://github.com/nandkishorrathodk-art/AVCS-v1.git",
            repo,
            branch="forge-bounded-agency",
            token=gh_token,
        )
        print("[git] Using AVCS source tree cloned from GitHub.", flush=True)
    os.chdir(repo)

    if not os.path.isfile("/tmp/GUI-Actor/src/gui_actor/modeling_qwen25vl.py"):
        if os.path.exists("/tmp/GUI-Actor"):
            shutil.rmtree("/tmp/GUI-Actor", ignore_errors=True)
        _git_clone_with_retry(
            "https://github.com/microsoft/GUI-Actor.git",
            "/tmp/GUI-Actor",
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

    checkpoint_path = Path(
        "/kaggle/input/avcs-step4-windows-stage2-checkpoint/gui_actor_step6_2_best.pt"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Required trained AVCS checkpoint dataset is not attached: "
            f"{checkpoint_path}"
        )

    # Pre-validate held-out Windows demo dataset mount BEFORE running long GPU evals.
    import torch

    step4_runner_path = Path(repo) / "kaggle" / "run_step4_windows_stage2.py"
    step4_spec = importlib.util.spec_from_file_location(
        "avcs_step4_windows_validation_helpers", step4_runner_path
    )
    if step4_spec is None or step4_spec.loader is None:
        raise ImportError(f"Could not load Windows validation helpers from {step4_runner_path}")
    step4_helpers = importlib.util.module_from_spec(step4_spec)
    sys.modules[step4_spec.name] = step4_helpers
    step4_spec.loader.exec_module(step4_helpers)

    demo_dirs = step4_helpers.find_verified_demo_dirs()
    checkpoint_metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    validation_dirs = step4_helpers.select_validation_demo_dirs(demo_dirs, checkpoint_metadata)
    del checkpoint_metadata
    print(f"[preflight] Verified {len(validation_dirs)} held-out Windows validation episodes.", flush=True)

    # 3. Phase 1 ScreenSpot-Pro real dataset evaluation in an isolated subprocess
    # so the CUDA driver reclaims 100% of the ~8.6 GiB VRAM before Showdown starts.
    ss_summary_path = out_dir / "phase1_screenspot_pro_cuda_summary.json"
    rc_screenspot = run_live(
        [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--screenspot-only",
            "--repo",
            repo,
            "--checkpoint",
            str(checkpoint_path),
            "--out-dir",
            str(out_dir),
            "--max-samples",
            "250",
            "--max-pixels",
            "1003520",
        ],
        "/kaggle/working/phase1_screenspot_pro.log",
        env,
    )
    if rc_screenspot != 0 or not ss_summary_path.is_file():
        raise RuntimeError(f"ScreenSpot-Pro CUDA evaluation failed with exit code {rc_screenspot}")
    ss_summary = json.loads(ss_summary_path.read_text(encoding="utf-8"))
    print("SCREENSPOT-PRO-SUMMARY:", json.dumps(ss_summary, indent=2), flush=True)

    # 4. Full held-out Showdown evaluation with the checkpoint's exact LoRA,
    # RollingKV, pointer, and drag topology (the evaluator refuses key mismatch).
    showdown_out = out_dir / "phase1_showdown_step4_cuda.json"
    showdown_cache = Path("/tmp/data_showdown_clicks_dev")
    showdown_cache.mkdir(parents=True, exist_ok=True)
    try:
        rc_showdown = run_live(
            [
                sys.executable,
                "-u",
                "kaggle/eval_gui_actor_showdown.py",
                "--model-name",
                "microsoft/GUI-Actor-3B-Qwen2.5-VL",
                "--checkpoint",
                str(checkpoint_path),
                "--cache-dir",
                str(showdown_cache),
                "--max-pixels",
                "1003520",
                "--limit",
                "557",
                "--output",
                str(showdown_out),
            ],
            "/kaggle/working/phase1_showdown.log",
            env,
        )
        if rc_showdown != 0:
            raise RuntimeError(f"Checkpoint-matched Showdown evaluation failed with exit code {rc_showdown}")

        # 5. Re-evaluate the checkpoint on its declared, episode-disjoint Windows
        # validation set. This is evaluation only; no optimizer or training path runs.
        windows_out = out_dir / "phase3_gate3_windows_checkpoint.json"
        rc_windows = run_live(
            [
                sys.executable,
                "-u",
                "-m",
                "avcs.train.overfit_check",
                "--model-backend",
                "gui_actor_3b",
                "--checkpoint",
                str(checkpoint_path),
                "--dataset-paths",
                *validation_dirs,
                "--max-samples",
                "200",
                "--steps",
                "0",
                "--micro-batch-size",
                "1",
                "--output",
                str(windows_out),
            ],
            "/kaggle/working/phase3_gate3_windows.log",
            env,
        )
        if rc_windows != 0:
            raise RuntimeError(f"Checkpoint-matched Windows Gate 3 evaluation failed with exit code {rc_windows}")
    finally:
        # Always copy completed summaries and bundle zip even if a fail-closed gate aborts later.
        for jf in out_dir.glob("*.json"):
            shutil.copy2(jf, Path("/kaggle/working") / jf.name)

        zip_path = Path("/kaggle/working/avcs_cloud_gpu_results.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in out_dir.glob("*.json"):
                zf.write(f, arcname=f"cloud_gpu_results/{f.name}")
            for lf in Path("/kaggle/working").glob("*.log"):
                zf.write(lf, arcname=f"logs/{lf.name}")
        print(f"Cloud GPU bundle complete: {zip_path}", flush=True)


def _cli_main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--screenspot-only", action="store_true")
    parser.add_argument("--repo", type=str, default="/tmp/AVCS-v1")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/cloud_gpu_results")
    parser.add_argument("--max-samples", type=int, default=250)
    parser.add_argument("--max-pixels", type=int, default=1003520)
    args, _ = parser.parse_known_args()
    if args.screenspot_only:
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        evaluate_screenspot_pro_cuda(
            repo=args.repo,
            model_id="microsoft/GUI-Actor-3B-Qwen2.5-VL",
            max_samples=int(args.max_samples),
            max_pixels=int(args.max_pixels),
            out_dir=out_path,
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        )
        return
    main()


if __name__ == "__main__":
    _cli_main()
