"""Kaggle Account #2 Step 3 Full Single-Brain Training Runner (2x T4 DDP, <= 3.5h budget):

1. Discovers ONLY verified Windows 11 demos (`demo_10..19`, never unaudited `demo_01..09`).
2. Prepares clean Apache-2.0 desktop grounding + `demo_10..19` mixed corpus (`--preserve-aspect`,
   `--max-elements-per-image 4`, `--windows-mix-ratio 0.18`).
3. Runs 2-epoch DDP training (`--model-backend gui_actor_3b`, `batch_size=1`, `grad_accum_steps=4`,
   `lr=3e-4` for new `ParallelActionHeads`+`query_proj`, conservative `--backbone-lr 2e-5` +
   `--head-warmup-steps 50` for pretrained `LoRA`+`multi_patch_pointer_head`).
4. Runs Epoch 1 & 2 Guard Evals (200-sample `showdown-clicks-dev` @ 1M px + `demo_10..19`
   10-primitive recall), saving `gui_actor_step6_2_best.pt` strictly on highest Showdown score.
5. Runs Final Best-Checkpoint Evals: full 557/557 `showdown-clicks-dev` @ 1,003,520 px + full
   `demo_10..19` 10-primitive recall, packaging `/kaggle/working/avcs_step3_results.zip`.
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
    print("Step 3.0: Environment & GPU Check", flush=True)
    import torch

    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count(), flush=True)

    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers>=4.45.0", "accelerate", "datasets", "qwen-vl-utils",
            "torchvision", "pyyaml", "pyarrow", "av",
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
        raise RuntimeError("Fail-closed Step 3 gate: demo_10..19 dataset not found under /kaggle/input/!")
    print(f"Verified Windows demos ({len(demo_dirs)} dirs): {demo_dirs}", flush=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = repo

    max_pixels = os.environ.get("AVCS_STEP3_MAX_PIXELS", "752640")
    hf_samples = os.environ.get("AVCS_STEP3_HF_SAMPLES", "3400")
    epochs = os.environ.get("AVCS_STEP3_EPOCHS", "2")
    save_dir = os.path.join(repo, "runs", "checkpoints_step3")

    train_cmd = [
        sys.executable, "-u", "kaggle/train_vla_gui_actor.py",
        "--model-backend", "gui_actor_3b",
        "--dataset-source", "mixed",
        "--dataset-paths", *demo_dirs,
        "--hf-samples", str(hf_samples),
        "--max-elements-per-image", "4",
        "--windows-mix-ratio", "0.18",
        "--preserve-aspect",
        "--max-pixels", str(max_pixels),
        "--epochs", str(epochs),
        "--batch-size", "1",
        "--grad-accum-steps", "4",
        "--lora-layers", "8",
        "--lora-r", "16",
        "--lr", "3e-4",
        "--backbone-lr", "2e-5",
        "--head-warmup-steps", "50",
        "--epoch-showdown-samples", "200",
        "--showdown-max-pixels", "1003520",
        "--log-interval", "25",
        "--no-early-abort",
        "--save-dir", save_dir,
    ]
    print("\nStep 3A: Launching 2-Epoch Mixed DDP Training...", flush=True)
    rc = run_live(train_cmd, "/kaggle/working/step3a_train_gui_actor_3b.log", env)
    if rc != 0:
        raise RuntimeError(f"Step 3A training failed with exit code {rc}")

    best_ckpt = os.path.join(save_dir, "gui_actor_step6_2_best.pt")
    if not os.path.isfile(best_ckpt):
        ep1 = os.path.join(save_dir, "gui_actor_step6_2_epoch_1.pt")
        best_ckpt = ep1 if os.path.isfile(ep1) else os.path.join(save_dir, f"gui_actor_step6_2_epoch_{epochs}.pt")
    print(f"\nStep 3B: Evaluating Best Checkpoint -> {best_ckpt}", flush=True)

    sd_out = os.path.join(repo, "benchmarks", "results", "showdown_step3_best_1m.json")
    rc_sd = run_live(
        [
            sys.executable, "-u", "kaggle/eval_gui_actor_showdown.py",
            "--model-name", "microsoft/GUI-Actor-3B-Qwen2.5-VL",
            "--checkpoint", best_ckpt,
            "--max-pixels", "1003520",
            "--output", sd_out,
        ],
        "/kaggle/working/step3b_eval_showdown_557.log",
        env,
    )
    if rc_sd != 0:
        raise RuntimeError(f"Step 3B Showdown eval failed with exit code {rc_sd}")

    win_out = os.path.join(repo, "benchmarks", "results", "windows_step3_best_10prim.json")
    run_live(
        [
            sys.executable, "-u", "-m", "avcs.train.overfit_check",
            "--model-backend", "gui_actor_3b",
            "--checkpoint", best_ckpt,
            "--dataset-paths", *demo_dirs,
            "--max-samples", "64",
            "--steps", "0",
            "--micro-batch-size", "1",
            "--output", win_out,
        ],
        "/kaggle/working/step3c_eval_windows_10prim.log",
        env,
    )

    out_ckpt_dir = "/kaggle/working/checkpoints_step3"
    os.makedirs(out_ckpt_dir, exist_ok=True)
    for fn in ("gui_actor_step6_2_best.pt", "gui_actor_step6_2_epoch_1.pt", "gui_actor_step6_2_epoch_2.pt"):
        src = os.path.join(save_dir, fn)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out_ckpt_dir, fn))

    zip_path = "/kaggle/working/avcs_step3_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel_dir in (save_dir, os.path.join(repo, "benchmarks", "results")):
            if not os.path.isdir(rel_dir):
                continue
            for root_d, _, files in os.walk(rel_dir):
                for fn in files:
                    if fn.endswith((".json", ".pt")):
                        fp = os.path.join(root_d, fn)
                        zf.write(fp, arcname=os.path.relpath(fp, repo))
        for log_fn in (
            "step3a_train_gui_actor_3b.log",
            "step3b_eval_showdown_557.log",
            "step3c_eval_windows_10prim.log",
        ):
            lp = os.path.join("/kaggle/working", log_fn)
            if os.path.isfile(lp):
                zf.write(lp, arcname=f"logs/{log_fn}")
    print(f"\nDownload ready: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
