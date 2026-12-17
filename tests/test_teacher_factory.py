"""Tests for Zero-Human-Video Automated Teacher Data Factory + Pointer-Freeze Wiring."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch

from avcs.data.lerobot_v3 import QADoctor, load_lerobot_v3_shards
from avcs.data.provenance import DataProvenanceGate
from avcs.data.teacher_factory import TEACHER_DATASET_ID, generate_teacher_corpus
from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
from scripts.generate_teacher_episodes import main as generate_cli_main


def test_teacher_factory_provenance_and_lerobot_v3_roundtrip(tmp_path: Path) -> None:
    gate = DataProvenanceGate()
    dec = gate.check_source(TEACHER_DATASET_ID)
    assert dec.allowed_for_training is True
    assert dec.license == "First-Party-Owned"

    out_dir = tmp_path / "teacher_shards"
    summary = generate_teacher_corpus(
        output_dir=out_dir,
        num_episodes=8,
        backend="desktop_sandbox",
        seed=11,
        width=640,
        height=400,
    )
    assert summary["dataset_id"] == TEACHER_DATASET_ID
    assert summary["backend"] == "desktop_sandbox"
    assert summary["episode_count"] == 8
    assert summary["recovery_steps"] >= 2
    assert (out_dir / "teacher_manifest.json").is_file()

    episodes = load_lerobot_v3_shards(out_dir, decode_video_frames=True)
    assert len(episodes) == 8

    seen_actions = set()
    seen_recovery = 0
    seen_diffs = 0
    for ep in episodes:
        qa = QADoctor.validate_episode(ep, max_p95_sync_error_ms=5.0)
        assert qa["valid"] is True, qa["issues"]
        assert qa["sync_within_5ms"] is True
        for step in ep:
            seen_actions.add(step.action_kind)
            if step.is_recovery_step:
                seen_recovery += 1
            if step.pixel_diff_ratio > 0.0:
                seen_diffs += 1
            assert len(step.image_bytes) > 0

    assert seen_recovery >= 2
    assert seen_diffs > 0
    assert {0, 2, 5, 6, 7, 9}.issubset(seen_actions)


def test_teacher_corpus_ingests_cleanly_into_trainer_dataset(tmp_path: Path) -> None:
    out_dir = tmp_path / "teacher_for_trainer"
    rc = generate_cli_main(
        [
            "--output-dir",
            str(out_dir),
            "--num-episodes",
            "4",
            "--backend",
            "desktop_sandbox",
            "--width",
            "640",
            "--height",
            "400",
        ]
    )
    assert rc == 0

    train_path = Path("kaggle/train_vla_gui_actor.py").resolve()
    spec = importlib.util.spec_from_file_location("avcs_test_train_vla", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    ds = mod.GroundingDataset(
        dataset_paths=[str(out_dir)],
        dataset_source="lerobot_v3",
        max_samples=100,
        allow_synthetic_fallback=False,
    )
    assert len(ds) >= 12
    assert ds.sync_filtered_episode_count == 0
    assert ds.leakage_filtered_count == 0


def test_freeze_pointer_head_locks_gui_actor_pointer_weights() -> None:
    model = MSGUIActorSinglePassVLA(
        max_pixels=214032,
        train_pointer_head=False,
        dry_run=True,
    )
    assert hasattr(model.backbone, "multi_patch_pointer_head")
    for p in model.backbone.multi_patch_pointer_head.parameters():
        assert p.requires_grad is False
    assert any(p.requires_grad for p in model.action_heads.parameters())
    assert any(p.requires_grad for p in model.query_proj.parameters())
