"""Kaggle Cloud GPU Runner for Option A `<350 ms` + Accuracy Feasibility Sweep.

Runs inside Kaggle GPU (`2x Tesla T4`):
1. Installs runtime dependencies (`transformers`, `qwen-vl-utils`, `fastapi`, `httpx`, etc.).
2. Extracts the updated AVCS source bundle from `/kaggle/input/avcs-eval-source-bundle`.
3. Clones `microsoft/GUI-Actor` for `Qwen2_5_VLForConditionalGenerationWithPointer`.
4. Pre-downloads `microsoft/GUI-Actor-3B-Qwen2.5-VL` weights and runs
   `benchmarks/benchmark_cloud_gpu_option_a.py` against
   `/kaggle/input/avcs-step4-windows-stage2-checkpoint/gui_actor_step6_2_best.pt`.
5. Saves eager and optional `torch.compile` sweep JSONs in `/kaggle/working/`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def _run(cmd: list[str], *, cwd: str | None = None, env: dict[str, str] | None = None) -> int:
    print("[CMD]", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def _prepare_source_repo(dataset_root: Path, work_root: Path) -> Path:
    archive = dataset_root / "avcs_eval_source.zip"
    if archive.is_file():
        if work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)
        work_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupt AVCS source bundle member: {bad_member}")
            zf.extractall(work_root)
        if (work_root / "benchmarks" / "benchmark_cloud_gpu_option_a.py").is_file():
            return work_root

    candidates = [
        dataset_root / "avcs_eval_source",
        dataset_root,
        Path("/kaggle/input/datasets/nandkishorrathod/avcs-eval-source-bundle"),
        Path("/kaggle/input/datasets/nandkishorrathod/avcs-eval-source-bundle/avcs_eval_source"),
    ]
    for cand in candidates:
        if (cand / "benchmarks" / "benchmark_cloud_gpu_option_a.py").is_file():
            return cand

    for found in Path("/kaggle/input").rglob("benchmark_cloud_gpu_option_a.py"):
        if found.parent.name == "benchmarks":
            return found.parent.parent

    diag = [str(p) for p in Path("/kaggle/input").rglob("*")][:40] if Path("/kaggle/input").exists() else []
    raise FileNotFoundError(
        f"No valid AVCS bundle found under {dataset_root}. Sample /kaggle/input entries: {diag}"
    )


def _find_checkpoint() -> Path:
    direct = Path("/kaggle/input/avcs-step4-windows-stage2-checkpoint/gui_actor_step6_2_best.pt")
    if direct.is_file():
        return direct
    for found in Path("/kaggle/input").rglob("gui_actor_step6_2_best.pt"):
        if found.is_file():
            return found
    raise FileNotFoundError(f"Checkpoint dataset missing: {direct}")


def main() -> int:
    import torch

    print("Option A Cloud GPU Environment Check:", flush=True)
    print(
        f"PyTorch={torch.__version__} | CUDA={torch.cuda.is_available()} | "
        f"GPUs={torch.cuda.device_count()} | "
        f"Device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Option A feasibility sweep")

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
            "fastapi",
            "httpx",
            "psutil",
        ],
        check=True,
    )

    repo = str(
        _prepare_source_repo(
            Path("/kaggle/input/avcs-eval-source-bundle"),
            Path("/kaggle/working/avcs_eval_source"),
        )
    )
    print(f"[source-bundle] Using AVCS source tree at {repo}", flush=True)

    if not os.path.isfile("/tmp/GUI-Actor/src/gui_actor/modeling_qwen25vl.py"):
        shutil.rmtree("/tmp/GUI-Actor", ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/microsoft/GUI-Actor.git", "/tmp/GUI-Actor"],
            check=True,
        )

    checkpoint_path = _find_checkpoint()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = f"{repo}:/tmp/GUI-Actor/src"

    eager_out = Path("/kaggle/working/option_a_t4_eager_sweep.json")
    rc_eager = _run(
        [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.benchmark_cloud_gpu_option_a",
            "--download-hf-model",
            "--checkpoint",
            str(checkpoint_path),
            "--device",
            "cuda",
            "--dtypes",
            "fp16",
            "--pixel-budgets",
            "105840",
            "214032",
            "373248",
            "501760",
            "--warmup-steps",
            "3",
            "--measure-steps",
            "15",
            "--ws-steps",
            "6",
            "--eval-limit",
            "50",
            "--cache-dir",
            "/tmp/data_showdown_clicks_dev",
            "--output",
            str(eager_out),
        ],
        cwd=repo,
        env=env,
    )
    if rc_eager != 0 or not eager_out.is_file():
        raise RuntimeError(f"Eager Option A sweep failed with exit code {rc_eager}")

    print("\n[EAGER_SWEEP_JSON]", flush=True)
    print(eager_out.read_text(encoding="utf-8"), flush=True)

    compile_out = Path("/kaggle/working/option_a_t4_compile_sweep.json")
    rc_compile = _run(
        [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.benchmark_cloud_gpu_option_a",
            "--checkpoint",
            str(checkpoint_path),
            "--device",
            "cuda",
            "--dtypes",
            "fp16",
            "--compile",
            "--pixel-budgets",
            "105840",
            "214032",
            "--warmup-steps",
            "3",
            "--measure-steps",
            "12",
            "--ws-steps",
            "4",
            "--eval-limit",
            "0",
            "--output",
            str(compile_out),
        ],
        cwd=repo,
        env=env,
    )
    if rc_compile == 0 and compile_out.is_file():
        print("\n[COMPILE_SWEEP_JSON]", flush=True)
        print(compile_out.read_text(encoding="utf-8"), flush=True)
    else:
        print(f"[WARN] Optional compile sweep exited with code {rc_compile}; eager report preserved.", flush=True)

    summary_manifest = {
        "eager_exit": rc_eager,
        "compile_exit": rc_compile,
        "eager_report": str(eager_out),
        "compile_report": str(compile_out) if compile_out.is_file() else None,
    }
    (Path("/kaggle/working/option_a_run_manifest.json")).write_text(
        json.dumps(summary_manifest, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
