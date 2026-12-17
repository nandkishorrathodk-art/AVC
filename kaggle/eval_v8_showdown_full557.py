"""Checkpoint-only full-coverage Showdown development evaluation for V8.

This runner never trains or updates a model. It evaluates the pinned V8
checkpoint on all of showdown-clicks-dev and enforces that the resulting
report remains labeled development/non-confirmatory. A full development-set
run is useful for comparison, but is not a locked confirmatory test. Run it
from a Kaggle GPU session with the repository checkout available so the sibling
`eval_gui_actor_showdown.py` implementation is the one used for scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

EXPECTED_CHECKPOINT_SHA256 = "90630cb11daf01f16fe248a5a468dc169ba717fb40d77873cae2e19083abec68"
EXPECTED_SAMPLES = 557
EXPECTED_MAX_PIXELS = 1_003_520
EXPECTED_MODEL = "microsoft/GUI-Actor-3B-Qwen2.5-VL"
REPO_URL = "https://github.com/nandkishorrathodk-art/AVC.git"
REPO_COMMIT = "bc6907e55f731a0901948a9092e38c1e756e8c21"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_checkpoint(configured_path: str) -> Path:
    """Resolve Kaggle's varying private-dataset mount layouts by file identity."""
    configured = Path(configured_path).expanduser()
    candidates = [configured] if configured.is_file() else []
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        candidates.extend(path for path in input_root.rglob("gui_actor_step6_2_best.pt") if path.is_file())
    seen: set[Path] = set()
    matches: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if sha256_file(resolved) == EXPECTED_CHECKPOINT_SHA256:
            matches.append(resolved)
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected exactly one mounted checkpoint with the pinned V8 SHA-256; "
            f"found {len(matches)} under {input_root}. Candidates={[str(p) for p in candidates]}"
        )
    return matches[0]


def validate_report(report: dict[str, Any], checkpoint_sha256: str) -> None:
    """Reject partial, mismatched, or misleading reports."""
    required = {
        "benchmark": "generalagents/showdown-clicks-dev",
        "checkpoint_sha256": checkpoint_sha256,
        "max_pixels": EXPECTED_MAX_PIXELS,
        "total_samples": EXPECTED_SAMPLES,
        "requested_samples": EXPECTED_SAMPLES,
        "evaluated_samples": EXPECTED_SAMPLES,
        "coverage_complete": True,
        "evaluation_role": "development",
        "confirmatory": False,
        "gate_eligible": False,
        "skipped_count": 0,
        "skipped_samples": [],
    }
    mismatches = {
        key: {"expected": expected, "actual": report.get(key)}
        for key, expected in required.items()
        if report.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"Full-coverage development evaluation contract failed: {mismatches}")


def prepare_source_tree() -> Path:
    """Use the local repo or fetch the exact V8 source revision for a Kaggle script kernel."""
    configured = os.environ.get("AVCS_REPO_ROOT")
    if configured:
        root = Path(configured).expanduser().resolve()
    else:
        here = Path(__file__).resolve().parent
        root = here.parent if (here / "eval_gui_actor_showdown.py").is_file() else Path("/kaggle/working/AVC")

    evaluator = root / "kaggle" / "eval_gui_actor_showdown.py"
    if not evaluator.is_file():
        subprocess.run(
            ["git", "clone", "--branch", "option-a-p0-fixes", REPO_URL, str(root)],
            check=True,
        )
        subprocess.run(["git", "-C", str(root), "checkout", REPO_COMMIT], check=True)

    actual_commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual_commit != REPO_COMMIT:
        raise RuntimeError(f"Source revision mismatch: expected {REPO_COMMIT}, got {actual_commit}")

    # V8's source revision printed an unmatched historical "speedup". Keep
    # this evaluation artifact free of that invalid comparison.
    source = evaluator.read_text(encoding="utf-8")
    old_metric = '"speedup_vs_autoregressive_baseline": round(3580.4 / max(0.1, mean_lat), 1),'
    safe_metric = (
        '"speed_comparison": {"status": "not_measured", "reason": '
        '"No matched same-task, same-hardware end-to-end baseline was measured."},'
    )
    old_print = (
        'print(f"Inference Acceleration:         '
        '{3580.4 / max(0.1, mean_lat):.1f}x faster than autoregressive base model")'
    )
    safe_print = 'print("Speed comparison: not measured (no matched end-to-end baseline)")'
    if old_metric in source and old_print in source:
        source = source.replace(old_metric, safe_metric, 1).replace(old_print, safe_print, 1)
        evaluator.write_text(source, encoding="utf-8")
    elif old_metric in source or old_print in source:
        raise RuntimeError("Evaluator contains only part of the known invalid speed comparison; refusing to run")
    elif '"speed_comparison"' not in source:
        raise RuntimeError("Evaluator speed-comparison code is unknown; refusing to publish an unreviewed report")
    return root


def install_runtime_dependencies() -> None:
    """Install the evaluator's Python dependencies in a Kaggle script kernel."""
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
            "requests",
            "Pillow",
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="/kaggle/input/avcs-v8-step4-checkpoint/gui_actor_step6_2_best.pt",
        help="Mounted V8 checkpoint file (must match the pinned SHA-256).",
    )
    parser.add_argument(
        "--cache-dir",
        default="/kaggle/working/showdown-clicks-dev",
        help="Local cache for the benchmark CSV and RGB frames.",
    )
    parser.add_argument(
        "--output",
        default="/kaggle/working/showdown_v8_full557_dev.json",
        help="Report destination.",
    )
    args = parser.parse_args()

    checkpoint = locate_checkpoint(args.checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint)
    if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "Checkpoint identity mismatch: "
            f"expected {EXPECTED_CHECKPOINT_SHA256}, got {checkpoint_sha256} ({checkpoint})"
        )

    install_runtime_dependencies()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this checkpoint-only evaluation")

    source_root = prepare_source_tree()
    eval_dir = source_root / "kaggle"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    from eval_gui_actor_showdown import run_evaluation

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run_evaluation(
        checkpoint_path=str(checkpoint),
        limit=None,
        output_path=str(output),
        cache_dir=str(Path(args.cache_dir).expanduser().resolve()),
        native_size=True,
        temperature=0.05,
        model_name=EXPECTED_MODEL,
        backbone_dtype="fp16",
        max_pixels=EXPECTED_MAX_PIXELS,
        allow_untrained=False,
        legacy_ms_generate=False,
    )
    validate_report(report, checkpoint_sha256)

    final_sha256 = sha256_file(checkpoint)
    if final_sha256 != checkpoint_sha256:
        raise RuntimeError(
            f"Checkpoint changed during evaluation: before={checkpoint_sha256}, after={final_sha256}"
        )
    report["runner_provenance"] = {
        "runner": "kaggle/eval_v8_showdown_full557.py",
        "source_commit": REPO_COMMIT,
        "checkpoint_sha256": checkpoint_sha256,
        "claim_scope": "full-coverage development comparison; not confirmatory",
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "[V8 FULL-557 DEV COMPLETE] "
        f"strict={report['primary_accuracy_percent']:.2f}% "
        f"checkpoint_sha256={checkpoint_sha256} report={output}"
    )
    print("[GATE STATUS] Development data only; confirmatory=false; gate_eligible=false.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
