from __future__ import annotations

import importlib.util
import hashlib
from pathlib import Path

import pytest

_path = Path("kaggle/eval_step4_checkpoint_full557.py")
_spec = importlib.util.spec_from_file_location("step4_full557_eval", _path)
assert _spec and _spec.loader
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def _report(**overrides):
    report = {
        "benchmark": _module.EXPECTED_BENCHMARK,
        "checkpoint_sha256": "a" * 64,
        "requested_samples": 557,
        "evaluated_samples": 557,
        "total_samples": 557,
        "coverage_complete": True,
        "evaluation_role": "development",
        "confirmatory": False,
        "gate_eligible": False,
        "skipped_count": 0,
        "skipped_samples": [],
    }
    report.update(overrides)
    return report


def test_full557_report_contract_accepts_complete_dev_report():
    _module.validate_report(_report(), "a" * 64)


@pytest.mark.parametrize(
    "override",
    [
        {"evaluated_samples": 556, "coverage_complete": False},
        {"checkpoint_sha256": "b" * 64},
        {"confirmatory": True},
        {"gate_eligible": True},
        {"skipped_count": 1, "skipped_samples": ["row-1"]},
    ],
)
def test_full557_report_contract_rejects_partial_or_mislabeled_report(override):
    with pytest.raises(RuntimeError, match="contract failed"):
        _module.validate_report(_report(**override), "a" * 64)


def test_checkpoint_hash_mismatch_fails_before_gpu_or_evaluator(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"wrong model bytes")
    evaluator = tmp_path / "eval.py"
    evaluator.write_text("raise SystemExit('should not run')\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _module.run_full_evaluation(
            checkpoint=checkpoint,
            expected_sha256="0" * 64,
            output=tmp_path / "report.json",
            cache_dir=tmp_path / "cache",
            max_pixels=1_003_520,
            evaluator=evaluator,
        )

    assert not (tmp_path / "report.json").exists()
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() != "0" * 64
