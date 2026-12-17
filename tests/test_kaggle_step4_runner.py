import importlib.util
import json
from pathlib import Path

import pytest


def _load_runner():
    runner_path = Path(__file__).resolve().parents[1] / "kaggle" / "run_step4_windows_stage2.py"
    spec = importlib.util.spec_from_file_location("avcs_test_step4_runner", runner_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _demo_dir(root: Path, name: str, episode_id: str) -> str:
    manifest_dir = root / name / "meta"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "recording_manifest.json").write_text(
        json.dumps({"episode_id": episode_id}), encoding="utf-8"
    )
    return str(manifest_dir.parent)


def test_step4_runner_selects_only_checkpoint_held_out_episodes(tmp_path):
    runner = _load_runner()
    train_dir = _demo_dir(tmp_path, "demo_train", "ep_train")
    val_dir = _demo_dir(tmp_path, "demo_val", "ep_val")
    metadata = {
        "windows_train_episode_ids": ["ep_train"],
        "windows_val_episode_ids": ["ep_val"],
        "windows_episode_split_disjoint": True,
    }

    assert runner.select_validation_demo_dirs([train_dir, val_dir], metadata) == [val_dir]


def test_step4_runner_fails_closed_on_missing_or_overlapping_validation_provenance(tmp_path):
    runner = _load_runner()
    demo_dir = _demo_dir(tmp_path, "demo", "ep_train")

    with pytest.raises(RuntimeError, match="no held-out Windows episode IDs"):
        runner.select_validation_demo_dirs([demo_dir], {
            "windows_train_episode_ids": ["ep_train"],
            "windows_val_episode_ids": [],
            "windows_episode_split_disjoint": True,
        })

    with pytest.raises(RuntimeError, match="no recorded Windows training episode IDs"):
        runner.select_validation_demo_dirs([demo_dir], {
            "windows_train_episode_ids": [],
            "windows_val_episode_ids": ["ep_val"],
            "windows_episode_split_disjoint": True,
        })

    duplicate_dir = _demo_dir(tmp_path, "demo_duplicate", "ep_train")
    with pytest.raises(RuntimeError, match="duplicate episode_id"):
        runner.select_validation_demo_dirs([demo_dir, duplicate_dir], {
            "windows_train_episode_ids": ["ep_train"],
            "windows_val_episode_ids": ["ep_val"],
            "windows_episode_split_disjoint": True,
        })

    with pytest.raises(RuntimeError, match="duplicate Windows episode IDs"):
        runner.select_validation_demo_dirs([demo_dir], {
            "windows_train_episode_ids": ["ep_train", "ep_train"],
            "windows_val_episode_ids": ["ep_val"],
            "windows_episode_split_disjoint": True,
        })

    with pytest.raises(RuntimeError, match="IDs overlap"):
        runner.select_validation_demo_dirs([demo_dir], {
            "windows_train_episode_ids": ["ep_train"],
            "windows_val_episode_ids": ["ep_train"],
            "windows_episode_split_disjoint": False,
        })

    with pytest.raises(RuntimeError, match="missing from mounted demos"):
        runner.select_validation_demo_dirs([demo_dir], {
            "windows_train_episode_ids": ["ep_train"],
            "windows_val_episode_ids": ["ep_missing"],
            "windows_episode_split_disjoint": True,
        })


def test_step4_training_options_default_to_lora_and_trainable_pointer():
    config, options = _load_runner().build_step4_training_options({})

    assert config == {
        "lora_layers": 8,
        "lora_r": 16,
        "learning_rate": 3e-4,
        "backbone_lr": 3e-5,
        "head_warmup_steps": 50,
        "freeze_pointer_head": False,
    }
    assert options == [
        "--lora-layers", "8", "--lora-r", "16", "--lr", "0.0003",
        "--head-warmup-steps", "50", "--backbone-lr", "3e-05",
    ]
    assert "--freeze-pointer-head" not in options


def test_step4_training_options_allow_explicit_warmup_and_backbone_lr_override():
    config, options = _load_runner().build_step4_training_options({
        "AVCS_STEP4_HEAD_WARMUP_STEPS": "80",
        "AVCS_STEP4_BACKBONE_LR": "1e-5",
    })

    assert config["head_warmup_steps"] == 80
    assert config["backbone_lr"] == 1e-5
    assert options[-4:] == [
        "--head-warmup-steps", "80", "--backbone-lr", "1e-05",
    ]


def test_step4_training_options_reject_frozen_lora_and_zero_backbone_lr():
    runner = _load_runner()
    with pytest.raises(ValueError, match="LoRA cannot be enabled"):
        runner.build_step4_training_options({
            "AVCS_STEP4_FREEZE_POINTER_HEAD": "1",
            "AVCS_STEP4_LORA_LAYERS": "8",
        })
    with pytest.raises(ValueError, match="not positive"):
        runner.build_step4_training_options({
            "AVCS_STEP4_LORA_LAYERS": "8",
            "AVCS_STEP4_BACKBONE_LR": "0",
        })


def test_step4_data_options_enable_grounding_replay_by_default_and_allow_opt_out():
    runner = _load_runner()
    config, options = runner.build_step4_data_options({})
    assert config == {
        "dataset_source": "mixed",
        "grounding_replay_samples": 1200,
        "windows_mix_ratio": 0.4,
        "min_grounding_replay_samples": 600,
    }
    assert options == [
        "--hf-samples", "1200", "--windows-mix-ratio", "0.4",
        "--min-grounding-replay-samples", "600",
    ]

    no_replay, no_replay_options = runner.build_step4_data_options({
        "AVCS_STEP4_GROUNDING_REPLAY_SAMPLES": "0",
    })
    assert no_replay["dataset_source"] == "lerobot_v3"
    assert no_replay["min_grounding_replay_samples"] == 0
    assert no_replay_options == []


def test_step4_prepare_teacher_demo_dirs_and_val_selection(tmp_path):
    runner = _load_runner()
    ep_dirs = runner.prepare_teacher_demo_dirs(str(tmp_path / "teacher_stage2"), num_episodes=4, seed=11)
    assert len(ep_dirs) == 4
    first_manifest = json.loads((Path(ep_dirs[0]) / "meta" / "recording_manifest.json").read_text(encoding="utf-8"))
    last_manifest = json.loads((Path(ep_dirs[-1]) / "meta" / "recording_manifest.json").read_text(encoding="utf-8"))
    selected = runner.select_validation_demo_dirs(
        ep_dirs,
        {
            "windows_train_episode_ids": [first_manifest["episode_id"]],
            "windows_val_episode_ids": [last_manifest["episode_id"]],
            "windows_episode_split_disjoint": True,
        },
    )
    assert selected == [ep_dirs[-1]]
