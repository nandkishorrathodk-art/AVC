"""Fail-closed full-coverage Showdown-Dev evaluation for a pinned Step 4 checkpoint.

This is a development-set evaluation, not a confirmatory Gate 1 test. It never
trains or changes the checkpoint. The caller must provide the expected SHA-256
so a stale or wrong checkpoint cannot silently be evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_SAMPLES = 557
EXPECTED_BENCHMARK = "generalagents/showdown-clicks-dev"
MODEL_NAME = "microsoft/GUI-Actor-3B-Qwen2.5-VL"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_report(report: dict[str, Any], expected_sha256: str) -> None:
    """Reject partial, identity-mismatched, or mislabeled dev evaluations."""
    expected = {
        "benchmark": EXPECTED_BENCHMARK,
        "checkpoint_sha256": expected_sha256,
        "requested_samples": EXPECTED_SAMPLES,
        "evaluated_samples": EXPECTED_SAMPLES,
        "total_samples": EXPECTED_SAMPLES,
        "coverage_complete": True,
        "evaluation_role": "development",
        "confirmatory": False,
        "gate_eligible": False,
        "skipped_count": 0,
        "skipped_samples": [],
    }
    mismatches = {
        key: {"expected": value, "actual": report.get(key)}
        for key, value in expected.items()
        if report.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Full Showdown development evaluation contract failed: {mismatches}")


def run_full_evaluation(
    *,
    checkpoint: Path,
    expected_sha256: str,
    output: Path,
    cache_dir: Path,
    max_pixels: int,
    evaluator: Path,
    backbone_dtype: str = "fp16",
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
    expected_sha256 = expected_sha256.lower()
    checkpoint = checkpoint.expanduser().resolve()
    evaluator = evaluator.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not evaluator.is_file():
        raise FileNotFoundError(f"Showdown evaluator not found: {evaluator}")
    before_sha256 = sha256_file(checkpoint)
    if before_sha256 != expected_sha256:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch: expected {expected_sha256}, got {before_sha256}"
        )

    output = output.expanduser().resolve()
    cache_dir = cache_dir.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the full 557-sample evaluation")
    device_name = torch.cuda.get_device_name(0)
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    command = [
        sys.executable,
        "-u",
        str(evaluator),
        "--checkpoint",
        str(checkpoint),
        "--model-name",
        MODEL_NAME,
        "--max-pixels",
        str(max_pixels),
        "--backbone-dtype",
        backbone_dtype,
        "--cache-dir",
        str(cache_dir),
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True)

    if not output.is_file():
        raise RuntimeError(f"Evaluator exited without producing report: {output}")
    report = json.loads(output.read_text(encoding="utf-8"))
    validate_report(report, expected_sha256)
    after_sha256 = sha256_file(checkpoint)
    if after_sha256 != before_sha256:
        raise RuntimeError(
            f"Checkpoint bytes changed during evaluation: before={before_sha256}, after={after_sha256}"
        )

    audit = {
        "benchmark": EXPECTED_BENCHMARK,
        "evaluation_role": "development",
        "confirmatory": False,
        "gate_eligible": False,
        "requested_samples": EXPECTED_SAMPLES,
        "evaluated_samples": report["evaluated_samples"],
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": before_sha256,
        "model_name": MODEL_NAME,
        "device": device_name,
        "torch_version": str(torch.__version__),
        "backbone_dtype": backbone_dtype,
        "max_pixels": max_pixels,
        "started_utc": started_utc,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "report_path": str(output),
    }
    audit_path = output.with_name(f"{output.stem}.execution_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Verified full-coverage development report: {output}", flush=True)
    print(f"Execution audit: {audit_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--evaluator", default="kaggle/eval_gui_actor_showdown.py")
    parser.add_argument("--output", default="runs/step4_showdown_full557_dev.json")
    parser.add_argument("--cache-dir", default="runs/showdown-clicks-dev")
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    parser.add_argument("--backbone-dtype", choices=("fp16", "bf16"), default="fp16")
    args = parser.parse_args()
    run_full_evaluation(
        checkpoint=Path(args.checkpoint),
        expected_sha256=args.expected_checkpoint_sha256,
        evaluator=Path(args.evaluator),
        output=Path(args.output),
        cache_dir=Path(args.cache_dir),
        max_pixels=args.max_pixels,
        backbone_dtype=args.backbone_dtype,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
