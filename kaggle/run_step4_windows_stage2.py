"""Kaggle Step 4 Windows-35 Stage 2 Runner (~20-25m T4 budget, Token Pruning OFF):

1. Discovers verified Windows 11 demos (`demo_10..demo_99`, never unaudited `demo_01..09`)
   mounted from `nandkishorrathod/avcs-windows-clean-demos` under `/kaggle/input/`.
2. Loads `microsoft/GUI-Actor-3B-Qwen2.5-VL` with backbone + `multi_patch_pointer_head`
   100% frozen (`--freeze-pointer-head`, `--lora-layers 0`, `--backbone-lr 0.0`).
3. Trains Stage 2 modules ONLY (`RollingKVMemory` + `temporal_residual_head` +
   `prev_action_embed` + `cursor_proj` + `query_proj` + `ParallelActionHeads` +
   `FlowMatchingDragExpert`) on chronological sequential `lerobot_v3` Windows
   episodes (`--enable-rolling-kv`, `--enable-scroll`, `--enable-flow-drag`,
   `--enable-key-payload`) with ShowUI token pruning OFF so pointer & Windows
   bbox recovery isolate cleanly.
4. Evaluates sequential native-aspect `overfit_check` (`--steps 0`) and 100-sample
   `showdown-clicks-dev` parity check (`1,003,520` px), then packages
   `/kaggle/working/avcs_step4_windows_stage2_results.zip`.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import zipfile


def run_live(cmd: list[str], log_path: str, env: dict[str, str]) -> int:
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


def find_verified_demo_dirs() -> list[str]:
    """Discovers verified Windows demo_10..99 directories (excluding unaudited demo_01..09)."""
    demo_dirs: list[str] = []
    for i in range(10, 100):
        matches = sorted(glob.glob(f"/kaggle/input/**/demo_{i}", recursive=True))
        for m in matches:
            if os.path.isdir(os.path.join(m, "data")):
                demo_dirs.append(m)
                break
    for bad_i in range(1, 10):
        bad_matches = glob.glob(f"/kaggle/input/**/demo_0{bad_i}", recursive=True)
        for bm in bad_matches:
            if bm in demo_dirs:
                raise RuntimeError(f"Refusing unaudited demo directory: {bm}")
    return demo_dirs


def main() -> None:
    print("Step 4 Windows Stage 2 + Pruner: Environment & GPU Check", flush=True)
    import torch

    print(
        "PyTorch:",
        torch.__version__,
        "| CUDA:",
        torch.cuda.is_available(),
        "| GPUs:",
        torch.cuda.device_count(),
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
            "qwen-vl-utils",
            "torchvision",
            "pyyaml",
            "pyarrow",
            "av",
        ],
        check=True,
    )

    repo = "/tmp/AVCS-v1"
    if not os.path.exists(repo):
        subprocess.run(
            [
                "git",
                "clone",
                "-b",
                "forge-bounded-agency",
                "https://github.com/nandkishorrathodk-art/AVCS-v1.git",
                repo,
            ],
            check=True,
        )
    os.chdir(repo)
    subprocess.run(["git", "fetch", "origin", "forge-bounded-agency"], check=True)
    subprocess.run(["git", "checkout", "forge-bounded-agency"], check=True)
    subprocess.run(["git", "pull", "origin", "forge-bounded-agency"], check=True)
    subprocess.run(["git", "log", "-n", "1", "--oneline"], check=True)

    ms_ref_ready = "/tmp/GUI-Actor/src/gui_actor/modeling_qwen25vl.py"
    if not os.path.isfile(ms_ref_ready):
        if os.path.exists("/tmp/GUI-Actor"):
            shutil.rmtree("/tmp/GUI-Actor", ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/microsoft/GUI-Actor.git", "/tmp/GUI-Actor"],
            check=True,
        )

    demo_dirs = find_verified_demo_dirs()
    if len(demo_dirs) == 0:
        raise RuntimeError("Fail-closed Step 4 gate: no verified demo_10+ dirs found under /kaggle/input/!")
    print(f"Verified Windows demos ({len(demo_dirs)} dirs): {demo_dirs}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = repo

    max_pixels = os.environ.get("AVCS_STEP4_MAX_PIXELS", "752640")
    epochs = os.environ.get("AVCS_STEP4_EPOCHS", "4")
    save_dir = os.path.join(repo, "runs", "checkpoints_step4_windows")

    train_cmd = [
        sys.executable,
        "-u",
        "kaggle/train_vla_gui_actor.py",
        "--model-backend",
        "gui_actor_3b",
        "--dataset-source",
        "lerobot_v3",
        "--dataset-paths",
        *demo_dirs,
        "--freeze-pointer-head",
        "--enable-rolling-kv",
        "--enable-scroll",
        "--enable-flow-drag",
        "--enable-key-payload",
        "--preserve-aspect",
        "--max-pixels",
        str(max_pixels),
        "--epochs",
        str(epochs),
        "--batch-size",
        "1",
        "--grad-accum-steps",
        "2",
        "--lora-layers",
        "0",
        "--lr",
        "3e-4",
        "--backbone-lr",
        "0.0",
        "--log-interval",
        "20",
        "--no-early-abort",
        "--save-dir",
        save_dir,
    ]
    print("\nStep 4-Train: Launching Sequential Stage 2 DDP Training (Token Pruning OFF)...", flush=True)
    rc = run_live(train_cmd, "/kaggle/working/step4_train.log", env)
    if rc != 0:
        raise RuntimeError(f"Step 4 training failed with exit code {rc}")

    best_ckpt = os.path.join(save_dir, "gui_actor_step6_2_best.pt")
    if not os.path.isfile(best_ckpt):
        best_ckpt = os.path.join(save_dir, f"gui_actor_step6_2_epoch_{epochs}.pt")
    print(f"\nStep 4-Eval: Evaluating Best Checkpoint -> {best_ckpt}", flush=True)

    ov_dir = os.path.join(repo, "runs", "overlays_step4")
    win_out = os.path.join(repo, "benchmarks", "results", "windows_step4_stage2.json")
    rc_win = run_live(
        [
            sys.executable,
            "-u",
            "-m",
            "avcs.train.overfit_check",
            "--model-backend",
            "gui_actor_3b",
            "--checkpoint",
            best_ckpt,
            "--dataset-paths",
            *demo_dirs,
            "--max-samples",
            "200",
            "--steps",
            "0",
            "--micro-batch-size",
            "1",
            "--export-overlays-dir",
            ov_dir,
            "--export-overlays-count",
            "15",
            "--output",
            win_out,
        ],
        "/kaggle/working/step4_eval_windows.log",
        env,
    )
    if rc_win != 0:
        raise RuntimeError(f"Step 4 Windows eval failed with exit code {rc_win}")

    sd_out = os.path.join(repo, "benchmarks", "results", "showdown_step4_parity_100.json")
    rc_sd = run_live(
        [
            sys.executable,
            "-u",
            "kaggle/eval_gui_actor_showdown.py",
            "--model-name",
            "microsoft/GUI-Actor-3B-Qwen2.5-VL",
            "--checkpoint",
            best_ckpt,
            "--max-pixels",
            "1003520",
            "--limit",
            "100",
            "--output",
            sd_out,
        ],
        "/kaggle/working/step4_eval_showdown_100.log",
        env,
    )
    if rc_sd != 0:
        raise RuntimeError(f"Step 4 Showdown parity check failed with exit code {rc_sd}")

    zip_path = "/kaggle/working/avcs_step4_windows_stage2_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel_dir in (save_dir, os.path.join(repo, "benchmarks", "results"), ov_dir):
            if not os.path.isdir(rel_dir):
                continue
            for root_d, _, files in os.walk(rel_dir):
                for fn in files:
                    if fn.endswith((".json", ".pt", ".png")):
                        fp = os.path.join(root_d, fn)
                        zf.write(fp, arcname=os.path.relpath(fp, repo))
        for log_fn in (
            "step4_train.log",
            "step4_eval_windows.log",
            "step4_eval_showdown_100.log",
        ):
            lp = os.path.join("/kaggle/working", log_fn)
            if os.path.isfile(lp):
                zf.write(lp, arcname=f"logs/{log_fn}")
    print(f"\nDownload ready: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
