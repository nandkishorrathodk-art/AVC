from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "kaggle/kernels/step4_full557_eval/run_kernel.py"
SPEC = importlib.util.spec_from_file_location("step4_full557_kernel", WRAPPER)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_kernel_metadata_is_private_gpu_eval_only_package():
    meta = json.loads((WRAPPER.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "run_kernel.py"
    assert meta["id"] == "nandkishorrathod/avcs-step-4-full-557-development-evaluation"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["dataset_sources"] == [
        "nandkishorrathod/avcs-step4-v9-source",
        "nandkishorrathod/avcs-step4-windows-stage2-checkpoint",
    ]
    assert MODULE.require_sha(MODULE.DEFAULT_CHECKPOINT_SHA256) == (
        "0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e"
    )
    source = WRAPPER.read_text(encoding="utf-8").lower()
    assert "train_vla_gui_actor.py" not in source
    assert "run_step4_windows_stage2.py" not in source


def test_checkpoint_resolution_requires_one_sha_match(tmp_path):
    item = tmp_path / "checkpoint.pt"
    item.write_bytes(b"pinned")
    digest = MODULE.sha256(item)
    assert MODULE.find_checkpoint(item, digest, tmp_path) == item.resolve()
    with __import__("pytest").raises(RuntimeError, match="found 0"):
        MODULE.find_checkpoint(item, "0" * 64, tmp_path)


def test_report_validation_rejects_incomplete_and_confirmatory(tmp_path):
    path = tmp_path / "report.json"
    report = {"benchmark": MODULE.BENCHMARK, "checkpoint_sha256": "a" * 64,
              "requested_samples": 557, "evaluated_samples": 557, "total_samples": 557,
              "coverage_complete": True, "evaluation_role": "development",
              "confirmatory": False, "gate_eligible": False,
              "skipped_count": 0, "skipped_samples": []}
    path.write_text(json.dumps(report), encoding="utf-8")
    MODULE.validate(path, "a" * 64)
    report["evaluated_samples"] = 556
    path.write_text(json.dumps(report), encoding="utf-8")
    import pytest
    with pytest.raises(RuntimeError, match="validation failed"):
        MODULE.validate(path, "a" * 64)


def test_source_mount_requires_both_evaluation_helpers(tmp_path):
    mount = tmp_path / "input"
    source = mount / "avcs_source" / "kaggle"
    source.mkdir(parents=True)
    (source / "eval_gui_actor_showdown.py").write_text("# evaluator\n", encoding="utf-8")
    with __import__("pytest").raises(RuntimeError, match="pinned full-557"):
        MODULE.source_root(mount, tmp_path / "work")
    (source / "eval_step4_checkpoint_full557.py").write_text("# pinned wrapper\n", encoding="utf-8")
    assert MODULE.source_root(mount, tmp_path / "work") == mount / "avcs_source"
