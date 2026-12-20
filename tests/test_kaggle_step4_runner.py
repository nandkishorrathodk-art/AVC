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


def test_step4_hides_action_payload_suffix_for_training_and_heldout_eval():
    assert _load_runner().build_step4_action_prompt_options() == ["--no-action-suffix"]


def test_step4_private_git_auth_is_configured_without_token_in_git_arguments(monkeypatch):
    import base64

    runner = _load_runner()
    monkeypatch.setattr(runner, "_resolve_github_token", lambda: "dummy-read-token")
    env = runner._git_env("https://github.com/org/private.git", {"KEEP": "yes"})
    expected = base64.b64encode(b"x-access-token:dummy-read-token").decode("ascii")
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert env["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {expected}"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["KEEP"] == "yes"


def test_step4_private_git_auth_fails_closed_without_token(monkeypatch):
    runner = _load_runner()
    monkeypatch.setattr(runner, "_resolve_github_token", lambda: None)
    env = runner._git_env("https://github.com/org/private.git", {})
    assert "GIT_CONFIG_VALUE_0" not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0"


def test_kaggle_step4_kernel_uses_verified_corpus_and_disables_teacher_fallback():
    root = Path(__file__).resolve().parents[1] / "kaggle" / "kernels" / "step4_windows_stage2"
    metadata = json.loads((root / "kernel-metadata.json").read_text(encoding="utf-8"))
    launcher = (root / "run_kernel.py").read_text(encoding="utf-8")
    assert metadata["dataset_sources"] == [
        "nandkishorrathod/avcs-win11-100-verified",
        "nandkishorrathod/avcs-step4-v9-source",
    ]
    assert '"AVCS_STEP4_USE_TEACHER_FACTORY": "0"' in launcher
    assert '"AVCS_STEP4_ALLOW_TEACHER_FALLBACK": "0"' in launcher
    assert '"AVCS_SOURCE_BUNDLE_DIR": str(source_root)' in launcher
    assert 'Path("/kaggle/input/avcs-step4-v9-source")' in launcher


def test_step4_data_options_enable_grounding_replay_by_default_and_allow_opt_out():
    runner = _load_runner()
    config, options = runner.build_step4_data_options({})
    assert config == {
        "dataset_source": "mixed",
        "grounding_replay_samples": 1200,
        "windows_mix_ratio": 0.4,
        "min_grounding_replay_samples": 600,
        "cache_dir": "/kaggle/working/avcs_step4_cache",
    }
    assert options == [
        "--cache-dir", "/kaggle/working/avcs_step4_cache",
        "--hf-samples", "1200", "--windows-mix-ratio", "0.4",
        "--min-grounding-replay-samples", "600",
    ]

    no_replay, no_replay_options = runner.build_step4_data_options({
        "AVCS_STEP4_GROUNDING_REPLAY_SAMPLES": "0",
    })
    assert no_replay["dataset_source"] == "lerobot_v3"
    assert no_replay["min_grounding_replay_samples"] == 0
    assert no_replay["cache_dir"] == "/kaggle/working/avcs_step4_cache"
    assert no_replay_options == ["--cache-dir", "/kaggle/working/avcs_step4_cache"]

    custom_cache, custom_cache_options = runner.build_step4_data_options({
        "AVCS_STEP4_CACHE_DIR": "/tmp/avcs-cache",
    })
    assert custom_cache["cache_dir"] == "/tmp/avcs-cache"
    assert custom_cache_options[:2] == ["--cache-dir", "/tmp/avcs-cache"]


def test_step4_data_options_reject_empty_cache_directory():
    with pytest.raises(ValueError, match="cache directory"):
        _load_runner().build_step4_data_options({"AVCS_STEP4_CACHE_DIR": "  "})


def test_step4_output_paths_keep_all_mutable_results_in_writable_root(tmp_path):
    runner = _load_runner()
    paths = runner.build_step4_output_paths({"AVCS_STEP4_OUTPUT_DIR": str(tmp_path / "out")})
    assert paths["save_dir"] == str(tmp_path / "out" / "checkpoints_step4_windows")
    assert paths["teacher_dir"] == str(tmp_path / "out" / "teacher_stage2")
    assert paths["overlay_dir"] == str(tmp_path / "out" / "overlays_step4")
    assert paths["windows_result"] == str(tmp_path / "out" / "results" / "windows_step4_stage2.json")
    assert paths["showdown_result"] == str(tmp_path / "out" / "results" / "showdown_step4_parity_100.json")
    assert paths["zip_path"] == "/kaggle/working/avcs_step4_windows_stage2_results.zip"


def test_step4_output_paths_reject_read_only_kaggle_input_mount():
    with pytest.raises(ValueError, match="read-only /kaggle/input"):
        _load_runner().build_step4_output_paths({
            "AVCS_STEP4_OUTPUT_DIR": "/kaggle/input/avcs-step4-v9-source/avcs_source/runs",
        })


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


def test_step4_discovers_multi_episode_corpus_dir(tmp_path):
    runner = _load_runner()
    corpus = tmp_path / "avcs-win11-100-verified"
    (corpus / "data" / "chunk-000").mkdir(parents=True)
    (corpus / "manifest.json").write_text(
        json.dumps({"episodes": [{"episode_id": "ep_1"}, {"episode_id": "ep_2"}]}),
        encoding="utf-8",
    )
    assert runner.find_verified_corpus_dirs(str(tmp_path), env={}) == [str(corpus)]
    assert runner.find_verified_corpus_dirs(str(tmp_path), env={"AVCS_STEP4_CORPUS_DIR": str(corpus)}) == [str(corpus)]


def test_step4_materialize_validation_demo_dirs_from_multi_episode_corpus(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    runner = _load_runner()
    corpus = tmp_path / "corpus"
    data_dir = corpus / "data" / "chunk-000"
    vid_dir = corpus / "videos" / "chunk-000"
    data_dir.mkdir(parents=True)
    vid_dir.mkdir(parents=True)
    (vid_dir / "ep_val.mp4").write_bytes(b"fake-mp4-val")
    (vid_dir / "ep_train.mp4").write_bytes(b"fake-mp4-train")

    table = pa.table({
        "episode_id": ["ep_train", "ep_train", "ep_val"],
        "step_index": [0, 1, 0],
        "video_relpath": [
            "videos/chunk-000/ep_train.mp4",
            "videos/chunk-000/ep_train.mp4",
            "videos/chunk-000/ep_val.mp4",
        ],
    })
    pq.write_table(table, data_dir / "file-000.parquet")

    out_root = tmp_path / "val_out"
    val_dirs = runner.materialize_validation_demo_dirs(
        [str(corpus)],
        {
            "windows_train_episode_ids": ["ep_train"],
            "windows_val_episode_ids": ["ep_val"],
            "windows_episode_split_disjoint": True,
        },
        out_root=str(out_root),
    )
    assert len(val_dirs) == 1
    val_dir = Path(val_dirs[0])
    manifest = json.loads((val_dir / "meta" / "recording_manifest.json").read_text(encoding="utf-8"))
    assert manifest["episode_id"] == "ep_val"
    assert (val_dir / "videos" / "chunk-000" / "ep_val.mp4").exists()
    assert not (val_dir / "videos" / "chunk-000" / "ep_train.mp4").exists()
    loaded = pq.read_table(val_dir / "data" / "chunk-000" / "file-000.parquet")
    assert loaded["episode_id"].to_pylist() == ["ep_val"]


def test_trainer_routes_lerobot_dir_with_golden_in_name_to_lerobot_loader(tmp_path, monkeypatch):
    import importlib.util
    import sys

    trainer_path = Path(__file__).resolve().parents[1] / "kaggle" / "train_vla_gui_actor.py"
    module_name = "avcs_test_step4_trainer"
    spec = importlib.util.spec_from_file_location(module_name, trainer_path)
    assert spec is not None and spec.loader is not None
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = trainer
    spec.loader.exec_module(trainer)

    corpus = tmp_path / "golden_corpus_verified"
    (corpus / "data").mkdir(parents=True)
    called: list[str] = []

    def fake_ingest_lerobot(self, root_dir, max_samples):
        called.append(f"lerobot:{root_dir.name}")
        self.samples.append({"stub": True})

    def fake_ingest_golden(self, golden_dir):
        called.append(f"golden:{golden_dir.name}")
        self.samples.append({"stub": True})

    monkeypatch.setattr(trainer.GroundingDataset, "_ingest_lerobot_v3_root", fake_ingest_lerobot)
    monkeypatch.setattr(trainer.GroundingDataset, "_ingest_golden_directory", fake_ingest_golden)

    trainer.GroundingDataset(
        dataset_paths=[str(corpus)],
        dataset_source="mixed",
        stream_hf=False,
        allow_synthetic_fallback=False,
    )
    assert called == ["lerobot:golden_corpus_verified"]
