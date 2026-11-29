"""Kaggle Account #2 Step 3.5A Runner (Frozen-Pointer Windows Action Head, ~16-18m budget):

1. Discovers ONLY verified Windows 11 demos (`demo_10..19`, never unaudited `demo_01..09`).
2. Loads fresh pretrained `microsoft/GUI-Actor-3B-Qwen2.5-VL` (`backbone` +
   `multi_patch_pointer_head` 100% FROZEN via `--freeze-pointer-head`, `--lora-layers 0`).
3. Trains ONLY `query_proj` + `ParallelActionHeads` (~1.61M params, 0 spatial loss)
   on class-balanced `demo_10..19` (`32` samples/class = `320`/epoch x `6 epochs` = `1,920` samples).
4. Runs spatial-only `overfit_check` (`--steps 0`) across all 10 primitives + exports
   15 annotated Windows overlay PNGs (`pred` vs `gt`, crosshair, `peak_probability`, `CapabilityKernel`).
5. Runs 100-sample `showdown-clicks-dev` parity check (`1,003,520` px) and zips
   `/kaggle/working/avcs_step3_5a_results.zip`.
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
    """Discovers ONLY verified Windows demo_10..19 directories (never demo_01..09)."""
    demo_dirs: list[str] = []
    for i in range(10, 20):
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
    print("Step 3.5A: Environment & GPU Check", flush=True)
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
        raise RuntimeError("Fail-closed Step 3.5A gate: demo_10..19 dataset not found under /kaggle/input/!")
    print(f"Verified Windows demos ({len(demo_dirs)} dirs): {demo_dirs}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = repo

    max_pixels = os.environ.get("AVCS_STEP35A_MAX_PIXELS", "752640")
    epochs = os.environ.get("AVCS_STEP35A_EPOCHS", "6")
    per_class = os.environ.get("AVCS_STEP35A_PER_CLASS", "32")
    save_dir = os.path.join(repo, "runs", "checkpoints_step3_5a")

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
        "--windows-samples-per-class",
        str(per_class),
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
    print("\nStep 3.5A-Train: Launching 6-Epoch Frozen-Pointer Action Head DDP Training...", flush=True)
    rc = run_live(train_cmd, "/kaggle/working/step3_5a_train.log", env)
    if rc != 0:
        raise RuntimeError(f"Step 3.5A training failed with exit code {rc}")

    best_ckpt = os.path.join(save_dir, "gui_actor_step6_2_best.pt")
    if not os.path.isfile(best_ckpt):
        best_ckpt = os.path.join(save_dir, f"gui_actor_step6_2_epoch_{epochs}.pt")
    print(f"\nStep 3.5A-Eval: Evaluating Best Checkpoint -> {best_ckpt}", flush=True)

    ov_dir = os.path.join(repo, "runs", "overlays_step3_5a")
    win_out = os.path.join(repo, "benchmarks", "results", "windows_step3_5a_10prim.json")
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
            "128",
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
        "/kaggle/working/step3_5a_eval_windows.log",
        env,
    )
    if rc_win != 0:
        raise RuntimeError(f"Step 3.5A Windows eval failed with exit code {rc_win}")

    sd_out = os.path.join(repo, "benchmarks", "results", "showdown_step3_5a_parity_100.json")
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
        "/kaggle/working/step3_5a_eval_showdown_100.log",
        env,
    )
    if rc_sd != 0:
        raise RuntimeError(f"Step 3.5A Showdown parity check failed with exit code {rc_sd}")

    zip_path = "/kaggle/working/avcs_step3_5a_results.zip"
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
            "step3_5a_train.log",
            "step3_5a_eval_windows.log",
            "step3_5a_eval_showdown_100.log",
        ):
            lp = os.path.join("/kaggle/working", log_fn)
            if os.path.isfile(lp):
                zf.write(lp, arcname=f"logs/{log_fn}")
    print(f"\nDownload ready: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
