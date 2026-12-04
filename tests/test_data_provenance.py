"""Tests for configs/DATA_PROVENANCE.yaml and DataProvenanceGate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from avcs.data.prepare_vla_dataset import VLADataEngine
from avcs.data.provenance import DataProvenanceGate, ProvenanceError


def test_commercial_safe_sources_pass() -> None:
    gate = DataProvenanceGate("configs/DATA_PROVENANCE.yaml")
    decisions = gate.assert_training_allowed([
        "os-atlas",
        "showui-desktop",
        "agentnet",
        "figmatrace",
        "proprietary-recorded-demos",
    ])
    assert len(decisions) == 5
    assert all(d.allowed_for_training for d in decisions)
    figma = next(d for d in decisions if d.dataset_id == "figmatrace")
    assert figma.attribution_required is True
    assert figma.license == "CC-BY-4.0"


@pytest.mark.parametrize(
    "blocked_source",
    [
        "weblinx",                      # CC-BY-NC-SA-4.0
        "scalecua-data",                # UNSTATED / hold
        "open-vla-rlds",                # Llama-2-Community
        "showdown-clicks-dev",          # held-out eval only
        "osworld-verified",             # held-out eval only
        "osworld-verified-trajectories",
        "screenspot-pro",
        "unregistered-web-scrape",      # unknown fail-closed
    ],
)
def test_blocked_and_heldout_sources_fail_closed(blocked_source: str) -> None:
    gate = DataProvenanceGate("configs/DATA_PROVENANCE.yaml")
    dec = gate.check_source(blocked_source)
    assert dec.allowed_for_training is False
    with pytest.raises(ProvenanceError):
        gate.assert_training_allowed([blocked_source])


def test_prepare_vla_dataset_enforces_provenance_gate(tmp_path: Path) -> None:
    engine = VLADataEngine(output_dir=str(tmp_path / "ds"), held_out_csv=None)
    with pytest.raises(ProvenanceError):
        engine.authorize_source("weblinx")
    with pytest.raises(ProvenanceError):
        engine.authorize_source("showdown-clicks-dev")

    count = engine.ingest_synthetic_desktop_workflows(count=5)
    assert count == 5
    train_n, val_n = engine.export_splits(train_ratio=0.8)
    assert train_n + val_n == 5
    train_rows = [json.loads(line) for line in (tmp_path / "ds" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val_rows = [json.loads(line) for line in (tmp_path / "ds" / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["image"] for row in train_rows}.isdisjoint({row["image"] for row in val_rows})

    manifest = json.loads((tmp_path / "ds" / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["provenance_gate"]["status"] == "PASSED"
    assert "synthetic-desktop-workflows" in manifest["provenance_gate"]["approved_sources"]


def test_contamination_firewall_requires_configured_manifest(tmp_path: Path) -> None:
    from avcs.data.prepare_vla_dataset import ContaminationFirewall

    with pytest.raises(FileNotFoundError, match="required for the contamination firewall"):
        ContaminationFirewall(str(tmp_path / "missing-heldout.csv"))
