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
            if step.action_kind == 6:
                assert step.hotkey_ids and 0 <= int(step.hotkey_ids[0]) < 128
            if step.is_recovery_step:
                seen_recovery += 1
            if step.pixel_diff_ratio > 0.0:
                seen_diffs += 1
            assert len(step.image_bytes) > 0

    assert seen_recovery >= 2
    assert seen_diffs > 0
    assert set(range(10)).issubset(seen_actions)

    # Stratified episode split on 12 episodes keeps all 10 primitives in BOTH train and held-out val
    train_path_strat = Path("kaggle/train_vla_gui_actor.py").resolve()
    spec_s = importlib.util.spec_from_file_location("avcs_test_train_vla_strat", train_path_strat)
    assert spec_s is not None and spec_s.loader is not None
    mod_s = importlib.util.module_from_spec(spec_s)
    spec_s.loader.exec_module(mod_s)

    strat_dir = tmp_path / "teacher_strat_12"
    generate_teacher_corpus(
        output_dir=strat_dir,
        num_episodes=12,
        backend="desktop_sandbox",
        seed=17,
        width=640,
        height=400,
    )
    ds_strat = mod_s.GroundingDataset(
        dataset_paths=[str(strat_dir)],
        dataset_source="lerobot_v3",
        max_samples=200,
        allow_synthetic_fallback=False,
    )
    train_s, val_s = mod_s._split_sequential_episode_samples(ds_strat.samples, val_ratio=0.45, seed=7)
    train_cls = {int(s["action_idx"]) for s in train_s}
    val_cls = {int(s["action_idx"]) for s in val_s}
    assert train_cls == set(range(10))
    assert val_cls == set(range(10))
    assert not ({s["episode_id"] for s in train_s} & {s["episode_id"] for s in val_s})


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
