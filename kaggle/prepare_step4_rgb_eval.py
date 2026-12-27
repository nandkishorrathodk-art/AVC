"""Stage the private V14 evaluator and its pinned Python sources locally. No network calls."""
from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import zipfile


ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle/kernels/step4_windows_gate3_eval"


def stage(destination: Path) -> str:
    runner = KERNEL / "run_kernel.py"
    kernel = runpy.run_path(str(runner))
    metadata = json.loads((KERNEL / "kernel-metadata.json").read_text(encoding="utf-8"))
    if metadata["is_private"] is not True:
        raise ValueError("V14 evaluation requires a private kernel")
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "avcs", "forge", "benchmarks"],
        cwd=ROOT,
    ).decode("utf-8").split("\0")
    names = {name for name in files if name.endswith(".py")}
    names.update({
        "avcs/protocol/motor_context.py", "DATA_PROVENANCE.yaml", "pyproject.toml",
        "kaggle/run_step4_windows_stage2.py", "kaggle/train_vla_gui_actor.py",
    })
    source_dir = destination / "source"
    kernel_dir = destination / "kernel"
    for folder in (source_dir, kernel_dir):
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        tree = Path(tmp) / "avcs_source"
        for name in sorted(names):
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
        digest = kernel["source_digest"](tree)
        (tree / "SOURCE_REVISION").write_bytes(digest.encode("ascii"))
        archive = source_dir / "avcs_source.zip"
        with zipfile.ZipFile(archive, "w") as output:
            for name in sorted(names | {"SOURCE_REVISION"}):
                output.writestr(zipfile.ZipInfo("avcs_source/" + name), (tree / name).read_bytes(),
                                compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as check:
            if check.testzip() is not None:
                raise RuntimeError("Staged source archive failed CRC validation")
    (source_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": "AVCS Step4 V14 RGB Eval Source", "id": metadata["dataset_sources"][0],
        "licenses": [{"name": "other"}],
    }, indent=2), encoding="utf-8")
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    code = runner.read_text(encoding="utf-8").replace(kernel["SOURCE_SHA256"], digest, 1)
    (kernel_dir / "run_kernel.py").write_text(code, encoding="utf-8")
    return digest


if __name__ == "__main__":
    dest = ROOT / "runs/kaggle_step4_v14_rgb_eval_ready"
    print(f"Local evaluator staged in {dest}, source SHA-256 {stage(dest)}")
