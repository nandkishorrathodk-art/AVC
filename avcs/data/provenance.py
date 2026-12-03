"""Automated Data Provenance & License Gate for Pure-RGB VLA Training Corpora.

Validates dataset source IDs against ``configs/DATA_PROVENANCE.yaml`` in fail-closed mode:
- Blocks unknown datasets not declared in the manifest.
- Blocks non-commercial, unstated-license, or held datasets (e.g. WebLINX, ScaleCUA-Data).
- Blocks strictly held-out evaluation benchmarks (e.g. showdown-clicks-dev, osworld-verified).
- Enforces license membership in the manifest's approved commercial allow-list.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Union

import yaml

DEFAULT_PROVENANCE_MANIFEST = "configs/DATA_PROVENANCE.yaml"


class ProvenanceError(RuntimeError):
    """Raised when a training dataset fails provenance, license, or held-out checks."""


@dataclass(frozen=True)
class ProvenanceDecision:
    """Result of validating a single dataset source ID for training eligibility."""

    dataset_id: str
    allowed_for_training: bool
    license: str
    status: str
    eval_only: bool
    attribution_required: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "allowed_for_training": self.allowed_for_training,
            "license": self.license,
            "status": self.status,
            "eval_only": self.eval_only,
            "attribution_required": self.attribution_required,
            "reason": self.reason,
        }


class DataProvenanceGate:
    """Fail-closed verifier enforcing commercial-safe Pure-RGB training provenance."""

    def __init__(self, manifest_path: Union[str, Path] = DEFAULT_PROVENANCE_MANIFEST) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise ProvenanceError(f"DATA_PROVENANCE manifest not found: {self.manifest_path}")

        raw = yaml.safe_load(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ProvenanceError(f"DATA_PROVENANCE manifest must be a YAML mapping: {self.manifest_path}")

        policy = raw.get("policy")
        datasets = raw.get("datasets")
        if not isinstance(policy, dict) or not isinstance(datasets, dict) or not datasets:
            raise ProvenanceError(f"DATA_PROVENANCE manifest missing 'policy' or 'datasets' entries: {self.manifest_path}")

        self.fail_closed: bool = bool(policy.get("fail_closed", True))
        allowed_raw = policy.get("allowed_commercial_licenses") or []
        if not isinstance(allowed_raw, list) or not allowed_raw:
            raise ProvenanceError("DATA_PROVENANCE policy.allowed_commercial_licenses must be a non-empty list")
        self.allowed_licenses: Set[str] = {str(x).strip() for x in allowed_raw if str(x).strip()}
        self.datasets: Dict[str, Dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in datasets.items()
            if isinstance(v, dict)
        }

    @staticmethod
    def _normalize_id(dataset_id: str) -> str:
        return (dataset_id or "").strip().lower().replace("_", "-")

    def check_source(self, dataset_id: str) -> ProvenanceDecision:
        """Evaluates whether `dataset_id` is authorized for Pure-RGB VLA training."""
        norm = self._normalize_id(dataset_id)
        entry = self.datasets.get(norm)
        if entry is None:
            return ProvenanceDecision(
                dataset_id=dataset_id,
                allowed_for_training=False,
                license="UNKNOWN",
                status="unknown",
                eval_only=False,
                attribution_required=False,
                reason=f"Dataset '{dataset_id}' is not registered in {self.manifest_path.as_posix()}",
            )

        lic = str(entry.get("license") or "UNSTATED").strip()
        status = str(entry.get("status") or "unknown").strip().lower()
        allow_train = bool(entry.get("allow_train", False))
        eval_only = bool(entry.get("eval_only", False))
        pure_rgb = bool(entry.get("pure_rgb_compatible", False))
        attribution_required = bool(entry.get("attribution_required", False))

        reasons: List[str] = []
        if eval_only:
            reasons.append("strictly held-out evaluation benchmark")
        if status != "approved":
            reasons.append(f"status={status!r} is not 'approved'")
        if not allow_train:
            reasons.append("allow_train is false")
        if lic not in self.allowed_licenses:
            reasons.append(f"license {lic!r} is outside approved commercial licenses")
        if not pure_rgb:
            reasons.append("pure_rgb_compatible is false")

        allowed = len(reasons) == 0
        reason = "approved commercial pure-RGB training source" if allowed else "; ".join(reasons)
        return ProvenanceDecision(
            dataset_id=norm,
            allowed_for_training=allowed,
            license=lic,
            status=status,
            eval_only=eval_only,
            attribution_required=attribution_required,
            reason=reason,
        )

    def assert_training_allowed(self, dataset_ids: Sequence[str]) -> List[ProvenanceDecision]:
        """Raises `ProvenanceError` if any source fails provenance checks."""
        if not dataset_ids:
            raise ProvenanceError("No dataset sources provided to DataProvenanceGate")
        decisions: List[ProvenanceDecision] = []
        failures: List[str] = []
        for raw_id in dataset_ids:
            decision = self.check_source(raw_id)
            decisions.append(decision)
            if not decision.allowed_for_training:
                failures.append(f"{decision.dataset_id}: {decision.reason}")
        if failures:
            raise ProvenanceError("Data provenance gate blocked training sources: " + " | ".join(failures))
        return decisions

    def audit_manifest(self) -> Dict[str, Any]:
        """Summarizes all declared datasets into approved, held/excluded, and eval-only buckets."""
        approved: List[str] = []
        blocked: Dict[str, str] = {}
        eval_only: List[str] = []
        for ds_id in sorted(self.datasets.keys()):
            dec = self.check_source(ds_id)
            if dec.allowed_for_training:
                approved.append(ds_id)
            else:
                blocked[ds_id] = dec.reason
                if dec.eval_only:
                    eval_only.append(ds_id)
        return {
            "manifest_path": self.manifest_path.as_posix(),
            "allowed_commercial_licenses": sorted(self.allowed_licenses),
            "approved_training_sources": approved,
            "held_out_eval_sources": eval_only,
            "blocked_training_sources": blocked,
        }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Validate training dataset provenance against DATA_PROVENANCE.yaml")
    parser.add_argument("--manifest", type=str, default=DEFAULT_PROVENANCE_MANIFEST, help="Path to DATA_PROVENANCE.yaml")
    parser.add_argument("--sources", nargs="*", default=None, help="Dataset IDs to verify for training eligibility")
    args = parser.parse_args(argv)

    gate = DataProvenanceGate(args.manifest)
    if args.sources:
        decisions = gate.assert_training_allowed(args.sources)
        print(json.dumps({"passed": True, "decisions": [d.to_dict() for d in decisions]}, indent=2))
    else:
        print(json.dumps(gate.audit_manifest(), indent=2))


if __name__ == "__main__":
    main()
