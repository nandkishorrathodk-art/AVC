"""Kaggle GPU entry point for pinned, evaluation-only Step 4 Showdown Dev."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

SAMPLES = 557
BENCHMARK = "generalagents/showdown-clicks-dev"
MODEL = "microsoft/GUI-Actor-3B-Qwen2.5-VL"
DEFAULT_CHECKPOINT_SHA256 = "0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("--expected-checkpoint-sha256 must be 64 hex characters")
    return value.lower()


def find_checkpoint(configured: Path, expected: str, input_root: Path) -> Path:
    candidates = ([configured] if configured.is_file() else [])
    if input_root.is_dir():
        candidates.extend(p for p in input_root.rglob("*.pt") if p.is_file())
    matches = {p.resolve() for p in candidates if sha256(p) == expected}
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one checkpoint matching pinned SHA; found {len(matches)}")
    return matches.pop()


def source_root(mount: Path, work: Path) -> Path:
    """Use mounted repository source or safely unpack the private source zip."""
    for candidate in (mount / "avcs_source", mount):
        if all((candidate / path).is_file() for path in (
            "kaggle/eval_gui_actor_showdown.py",
            "kaggle/eval_step4_checkpoint_full557.py",
        )):
            return candidate
    archive_path = mount / "avcs_source.zip"
    if not archive_path.is_file():
        if mount.exists():
            raise RuntimeError(f"Mounted source under {mount} is missing a pinned full-557 evaluator dependency")
        raise FileNotFoundError(f"No usable source tree or avcs_source.zip under {mount}")
    root = work.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Corrupt source archive member: {bad}")
        for entry in archive.infolist():
            if not (root / entry.filename).resolve().is_relative_to(root):
                raise RuntimeError(f"Unsafe source archive path: {entry.filename}")
        archive.extractall(root)
    for candidate in (root / "avcs_source", root):
        if all((candidate / path).is_file() for path in (
            "kaggle/eval_gui_actor_showdown.py",
            "kaggle/eval_step4_checkpoint_full557.py",
        )):
            return candidate
    raise RuntimeError("Extracted source is missing a pinned full-557 evaluator dependency")


def validate(report_path: Path, expected: str) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    required = {
        "benchmark": BENCHMARK, "checkpoint_sha256": expected,
        "requested_samples": SAMPLES, "evaluated_samples": SAMPLES,
        "total_samples": SAMPLES, "coverage_complete": True,
        "evaluation_role": "development", "confirmatory": False,
        "gate_eligible": False, "skipped_count": 0, "skipped_samples": [],
    }
    bad = {key: {"expected": val, "actual": report.get(key)}
           for key, val in required.items() if report.get(key) != val}
    if bad:
        raise RuntimeError(f"Fail-closed report validation failed: {bad}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="/kaggle/input/avcs-step4-windows-stage2-checkpoint/checkpoint.pt",
    )
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=os.getenv("AVCS_EXPECTED_CHECKPOINT_SHA256", DEFAULT_CHECKPOINT_SHA256),
    )
    parser.add_argument("--source-mount", default="/kaggle/input/avcs-step4-v9-source")
    parser.add_argument("--output", default="/kaggle/working/step4_showdown_full557_dev.json")
    parser.add_argument("--cache-dir", default="/kaggle/working/showdown-clicks-dev")
    args = parser.parse_args()
    expected = require_sha(args.expected_checkpoint_sha256)
    checkpoint = find_checkpoint(Path(args.checkpoint), expected, Path("/kaggle/input"))
    source = source_root(Path(args.source_mount), Path("/kaggle/working/avcs_eval_source"))
    evaluator = source / "kaggle/eval_gui_actor_showdown.py"
    runner = source / "kaggle/eval_step4_checkpoint_full557.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source) + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, str(runner), "--checkpoint", str(checkpoint),
               "--expected-checkpoint-sha256", expected, "--evaluator", str(evaluator),
               "--output", args.output, "--cache-dir", args.cache_dir,
               "--max-pixels", "1003520", "--backbone-dtype", "fp16"]
    subprocess.run(command, check=True, env=env)
    validate(Path(args.output), expected)
    print(f"[DEV ONLY] verified 557/557; confirmatory=false; gate_eligible=false; sha256={expected}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
