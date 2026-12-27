"""Pre-Flight Verification Tests for Step 6.2 GUI-Actor Training Script.

Validates the 5 essential pre-flight requirements for kaggle/train_vla_gui_actor.py:
1. Auto-torchrun launcher self-spawning logic and environment checks.
2. Dynamic image_grid_thw non-square aspect ratio alignment across diverse screen resolutions.
3. 512-dim widened projections and parameter accounting (~3.98M trainable parameters).
4. Fail-closed dataset ingestion and metadata-marker filtering for held-out benchmarks.
5. Multi-resolution overfit sanity verification mode.
6. Verification that token pruning and rolling KV memory are strictly paused by default.
"""
from __future__ import annotations

import json
import os
import importlib.util
from pathlib import Path
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from avcs.models.vla_cortex import ACTION_VOCAB_10

train_vla_path = Path(repo_root) / "kaggle" / "train_vla_gui_actor.py"
spec = importlib.util.spec_from_file_location("train_vla_gui_actor", train_vla_path)
train_vla_module = importlib.util.module_from_spec(spec)
sys.modules["train_vla_gui_actor"] = train_vla_module
spec.loader.exec_module(train_vla_module)

GroundingDataset = train_vla_module.GroundingDataset
MockQwenBackbone = train_vla_module.MockQwenBackbone
QwenGUIActorModel = train_vla_module.QwenGUIActorModel
maybe_auto_spawn_torchrun = train_vla_module.maybe_auto_spawn_torchrun
setup_distributed = train_vla_module.setup_distributed
run_overfit_sanity = train_vla_module.run_overfit_sanity


def test_windows_guard_evaluates_all_held_out_steps_in_temporal_order():
    samples = [
        {"is_windows": True, "episode_id": "ep_b", "step_index": 1},
        {"is_windows": True, "episode_id": "ep_a", "step_index": 2},
        {"is_windows": False, "episode_id": "ground", "step_index": 0},
        {"is_windows": True, "episode_id": "ep_a", "step_index": 1},
        {"is_windows": True, "episode_id": "ep_b", "step_index": 0},
    ]

    selected = train_vla_module._select_windows_guard_indices(samples)

    assert selected == [3, 1, 4, 0]
    assert len(selected) == 4  # no episode-order-dependent 64-step truncation


def test_pinned_split_survives_corpus_growth_and_sampling_changes():
    split = train_vla_module._split_sequential_episode_samples
    rows = [
        {"episode_id": eid, "step_index": i, "action_idx": action}
        for eid in ("train", "held")
        for i, action in enumerate((3, 0, 8, 9))
    ]
    extra = [{"episode_id": "new", "step_index": 0, "action_idx": 3}]
    for samples in (rows, list(reversed(rows + extra)), rows + rows[:1]):
        train, val = split(samples, val_ratio=0.1, seed=42, validation_episode_ids=["held"])
        assert {s["episode_id"] for s in val} == {"held"}
        assert all(s["episode_id"] != "held" for s in train)
        assert [s["step_index"] for s in val] == [0, 1, 2, 3]
    for invalid in ([], ["missing"], ["held", "held"], ["train", "held"]):
        with pytest.raises(ValueError):
            split(rows, val_ratio=0.1, seed=42, validation_episode_ids=invalid)


def test_pinned_ids_reach_sequential_dataset_and_resist_replay_leakage():
    dataset = GroundingDataset.__new__(GroundingDataset)
    dataset.samples = [
        dict(is_windows=True, episode_id=eid, step_index=i, action_idx=action)
        for eid in ("training", "held", "added")
        for i, action in enumerate((0, 1, 8, 9))
    ]
    train, val, _ = train_vla_module.build_mixed_train_val(
        dataset, sequential_episodes=True, validation_episode_ids=["held"],
    )
    assert train_vla_module._windows_episode_ids(train.samples) == ["added", "training"]
    assert train_vla_module._windows_episode_ids(val.samples) == ["held"]
    assert len(val.samples) == 4
    with pytest.raises(ValueError, match="sequential"):
        train_vla_module.build_mixed_train_val(dataset, validation_episode_ids=["held"])


def test_duplicate_waits_require_same_observation_and_consecutive_raw_steps():
    wait = dict(is_windows=True, action_idx=8, episode_id="a", frame_present_ns=100,
                cursor_pre_xy=[0.2, 0.4], prev_action_idx=0, instruction="open menu")
    rows = [dict(wait, step_index=i) for i in range(15)]
    rows[3]["action_idx"] = 0
    rows[5]["instruction"] = "close menu"
    rows[6]["frame_present_ns"] = 101
    rows[8]["cursor_pre_xy"] = [0.1, 0.4]
    rows[9]["prev_action_idx"] = 3
    rows[10]["episode_id"] = "b"
    rows[11]["step_index"] = 10
    rows[13].pop("frame_present_ns")
    kept = train_vla_module._deduplicate_training_waits(rows)
    assert kept == [rows[0], *rows[3:]]


def test_grounding_replay_coverage_gate_fails_closed_on_missing_or_narrow_data():
    rows = [
        {"is_windows": True, "image_id": f"win_{i}"}
        for i in range(10)
    ]
    with pytest.raises(RuntimeError, match="silently running Windows-only"):
        train_vla_module._validate_grounding_replay_coverage(rows, 5, 2)

    narrow_grounding = [{"is_windows": False, "image_id": "one.jpg"} for _ in range(5)]
    with pytest.raises(RuntimeError, match="across 2 screenshots"):
        train_vla_module._validate_grounding_replay_coverage(narrow_grounding, 5, 2)

    diverse_grounding = [
        {"is_windows": False, "image_id": f"ground_{i}.jpg"}
        for i in range(5)
    ]
    assert train_vla_module._validate_grounding_replay_coverage(diverse_grounding, 5, 2) == (5, 5)


def test_image_overlap_report_detects_exact_and_near_duplicates_and_partial_coverage():
    from io import BytesIO
    from PIL import Image, ImageDraw

    def jpeg(with_dot: bool = False) -> bytes:
        image = Image.new("RGB", (90, 80), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 70, 65), outline="black", width=3)
        if with_dot:
            draw.ellipse((40, 35, 43, 38), fill="black")
        output = BytesIO()
        image.save(output, format="JPEG", quality=90)
        return output.getvalue()

    original = jpeg()
    near_duplicate = jpeg(with_dot=True)
    report = train_vla_module.check_image_level_overlap(
        [{"image_bytes": original}, {"image_bytes": b"unreadable"}],
        [{"image_bytes": original}, {"image_bytes": near_duplicate}],
    )
    assert report["status"] == "PARTIAL"
    assert report["scope"] == "internal_train_validation_only"
    assert report["exact_sha256_overlap"] == 1
    assert report["dhash_exact_overlap"] == 1
    # Both the exact copy and the edited copy are within the configured
    # diagnostic distance of the one train image.
    assert report["dhash_near_overlap_val_unique"] == 2
    assert report["train_unfingerprinted_samples"] == 1


def test_lerobot_action_normalization_matches_vla_class_order():
    from avcs.data.lerobot_v3 import ACTION_NAME_TO_INDEX, normalize_open_source_action
    from avcs.models.vla_cortex import ACTION_VOCAB_10

    for class_id, class_name in enumerate(ACTION_VOCAB_10):
        assert ACTION_NAME_TO_INDEX[class_name] == class_id
        assert normalize_open_source_action(class_name) == class_id

    import pytest
    for invalid in (None, "unknown_gibberish_action", 999, -1, True, 2.5):
        with pytest.raises(ValueError):
            normalize_open_source_action(invalid)


def test_jsonl_ingestion_rejects_explicit_unknown_action_instead_of_relabeling_click(tmp_path):
    dataset = GroundingDataset.__new__(GroundingDataset)
    dataset.samples = []
    dataset.leakage_filtered_count = 0
    dataset.unknown_action_label_count = 0
    path = tmp_path / "actions.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"instruction": "scroll page", "conversations": [
                {"from": "assistant", "value": '{"action":"scrolling","coordinate":[40,50]}'}
            ]}),
            json.dumps({"instruction": "click button", "conversations": [
                {"from": "assistant", "value": '{"action":"click","coordinate":[40,50]}'}
            ]}),
        ]),
        encoding="utf-8",
    )
    dataset._ingest_jsonl(path, max_samples=10)
    assert dataset.unknown_action_label_count == 1
    assert len(dataset.samples) == 1
    assert dataset.samples[0]["action_idx"] == 0


def test_lerobot_ingestion_skips_manifest_excluded_episodes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import avcs.data.lerobot_v3 as lerobot

    root = tmp_path / "corpus"
    (root / "data").mkdir(parents=True)
    (root / "manifest.json").write_text(
        json.dumps({"excluded_uipi_wait_only": ["excluded_ep"]}), encoding="utf-8"
    )

    def step(episode_id: str, index=0, action=8):
        return SimpleNamespace(
            episode_id=episode_id, action_kind=action, task_instruction="wait", subgoal_instruction="",
            typed_text="", target_xy=(0.5, 0.5), cursor_pre_xy=(0.5, 0.5), scroll_delta=(0, 0),
            drag_trajectory_xy=(), hotkey_ids=(), image_bytes=b"", step_index=index,
        )

    def load_shards(_root, *, decode_video_frames, require_decoded_frames):
        assert decode_video_frames and require_decoded_frames
        included = [step("included_ep", i, act) for i, act in enumerate((0, 8, 8, 9))]
        return [included, [step("excluded_ep")]]

    monkeypatch.setattr(lerobot, "load_lerobot_v3_shards", load_shards)
    monkeypatch.setattr(lerobot.QADoctor, "validate_episode", lambda *_args, **_kwargs: {"valid": True, "sync_within_5ms": True})

    dataset = GroundingDataset.__new__(GroundingDataset)
    dataset.samples = []
    dataset.allow_synthetic_fallback = False
    dataset.manifest_excluded_episode_count = 0
    dataset.sync_filtered_episode_count = 0
    dataset.mouse_move_cap_per_ep = 3
    dataset.include_action_suffix = False
    dataset.exclude_mouse_move_spatial_loss = False
    dataset.leakage_filtered_count = 0
    dataset._ingest_lerobot_v3_root(root, max_samples=10)

    assert [row["episode_id"] for row in dataset.samples] == ["included_ep"] * 4
    assert [row["prev_action_idx"] for row in dataset.samples] == [10, 0, 0, 0]
    assert dataset.manifest_excluded_episode_count == 1


# --------------------------------------------------------------------------- #
# 1. Auto-Torchrun Launcher Tests
# --------------------------------------------------------------------------- #

def test_auto_torchrun_spawns_when_multigpu_unranked():
    """Verifies that maybe_auto_spawn_torchrun invokes subprocess.run with torch.distributed.run when 2+ GPUs."""
    with patch.dict(os.environ, {}, clear=True):
        # Ensure RANK and LOCAL_RANK are absent
        os.environ.pop("RANK", None)
        os.environ.pop("LOCAL_RANK", None)

        with patch("torch.cuda.device_count", return_value=2), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("subprocess.run") as mock_run, \
             patch("sys.exit") as mock_exit:
            mock_run.return_value = MagicMock(returncode=0)

            maybe_auto_spawn_torchrun()

            mock_run.assert_called_once()
            called_cmd = mock_run.call_args[0][0]
            assert "-m" in called_cmd
            assert "torch.distributed.run" in called_cmd
            assert "--nproc_per_node=2" in called_cmd
            assert "--no-auto-spawn" in called_cmd
            mock_exit.assert_called_once_with(0)


def test_auto_torchrun_skips_when_ranked_or_single_gpu():
    """Verifies that maybe_auto_spawn_torchrun does nothing when LOCAL_RANK is set, only 1 GPU, or --no-auto-spawn."""
    # Case 1: LOCAL_RANK is already set
    with patch.dict(os.environ, {"LOCAL_RANK": "0", "RANK": "0"}):
        with patch("torch.cuda.device_count", return_value=2):
            assert maybe_auto_spawn_torchrun() is False

    # Case 2: Only 1 GPU without force
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("RANK", None)
        os.environ.pop("LOCAL_RANK", None)
        with patch("torch.cuda.device_count", return_value=1), \
             patch("torch.cuda.is_available", return_value=True):
            assert maybe_auto_spawn_torchrun() is False

    # Case 3: --no-auto-spawn explicitly in sys.argv
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("RANK", None)
        os.environ.pop("LOCAL_RANK", None)
        with patch.object(sys, "argv", ["train_vla_gui_actor.py", "--no-auto-spawn"]), \
             patch("torch.cuda.device_count", return_value=2), \
             patch("torch.cuda.is_available", return_value=True):
            assert maybe_auto_spawn_torchrun() is False


# --------------------------------------------------------------------------- #
# 2. Dynamic image_grid_thw Alignment Across Diverse Resolutions
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "height,width,expected_gh,expected_gw",
    [
        (400, 640, 14, 22),     # 16:10 canonical
        (800, 1280, 28, 45),    # 16:10 desktop
        (600, 800, 21, 28),     # 4:3 classic
        (540, 960, 19, 34),     # 16:9 widescreen
        (720, 1280, 25, 45),    # 720p widescreen
        (256, 256, 9, 9),       # square small
    ],
)
def test_dynamic_image_grid_thw_alignment_resolutions(height, width, expected_gh, expected_gw):
    """Verifies that dynamic image_grid_thw derives exact patch grid dimensions matching screen aspect ratio."""
    model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
    images = torch.randn(2, 3, height, width)

    # Calling without explicit grid_thw should derive dynamically
    out = model(images)

    assert out["grid_hw"] == (expected_gh, expected_gw)
    expected_k = expected_gh * expected_gw
    assert out["patch_coords"].shape == (expected_k, 2)
    assert out["target_coords"].shape == (2, 2)
    assert out["action_logits"].shape == (2, len(ACTION_VOCAB_10))
    assert torch.all(out["target_coords"] >= 0.0) and torch.all(out["target_coords"] <= 1.0)


# --------------------------------------------------------------------------- #
# 3. 512-dim Widened Projections & Parameter Invariants
# --------------------------------------------------------------------------- #

def test_512_dim_projections_trainable_param_exact():
    """Verifies that 512-dim projections result in exactly 3,978,386 trainable parameters."""
    model = QwenGUIActorModel(
        dry_run=True,
        backbone_hidden_dim=2048,
        pointer_hidden_dim=512,
        query_dim=512,
        use_token_pruning=False,
        use_rolling_kv=False,
    )
    stats = model.get_parameter_summary()

    # Exact trainable parameter invariant
    assert stats["trainable_params"] == 3_978_386
    assert stats["frozen_params"] > 0
    # Against 3.74B parameter Qwen2.5-VL-3B backbone
    trainable_pct_real_backbone = (stats["trainable_params"] / 3.74e9) * 100.0
    assert trainable_pct_real_backbone < 0.15  # <0.15% of entire 3.74B model

    # Check projection layer dimensions
    assert model.patch_proj[0].in_features == 2048
    assert model.patch_proj[0].out_features == 512
    assert model.query_proj[0].in_features == 2048
    assert model.query_proj[0].out_features == 512


# --------------------------------------------------------------------------- #
# 4. Fail-Closed Dataset Ingestion & Metadata-Marker Filter
# --------------------------------------------------------------------------- #

def test_fail_closed_dataset_ingestion_empty_raises(tmp_path: Path):
    """Verifies that empty dataset paths raise RuntimeError when allow_synthetic_fallback=False."""
    with pytest.raises(RuntimeError, match="Fail-closed dataset gate"):
        GroundingDataset(
            dataset_paths=[str(tmp_path / "nonexistent.jsonl")],
            allow_synthetic_fallback=False,
        )


def test_production_step3_launcher_fails_closed_and_checkpoint_marks_image_check_limit():
    launcher = (Path(repo_root) / "kaggle" / "run_step3_account2.py").read_text(encoding="utf-8")
    trainer = (Path(repo_root) / "kaggle" / "train_vla_gui_actor.py").read_text(encoding="utf-8")
    assert '"--fail-closed"' in launcher
    assert '"internal_split_image_fingerprint_check": overlap_report' in trainer
    assert '"heldout_image_fingerprint_check": showdown_overlap_report' in trainer
    assert '"ingested_source_counts": dict(full_dataset.source_counts)' in trainer


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ({"source": "showlab/ShowUI-desktop", "img_key": "opaque"}, "showlab/ShowUI-desktop"),
        ({"img_key": "showlab/ShowUI-desktop:screen-1"}, "showlab/ShowUI-desktop"),
        ({"img_key": "OS-Copilot/OS-Atlas-data:macos:screen-2"}, "OS-Copilot/OS-Atlas-data"),
        ({"is_windows": True}, "windows_lerobot"),
        ({"img_key": "unattributed-local-record"}, "unknown_local"),
    ],
)
def test_source_name_preserves_hf_origin_and_does_not_guess_arbitrary_local_data(sample, expected):
    assert GroundingDataset._source_name(sample) == expected


def test_metadata_marker_filter_blocks_known_heldout_names(tmp_path: Path):
    """Verifies metadata-marker filtering; this does not claim image-level deduplication."""
    sample_jsonl = tmp_path / "leakage_test.jsonl"
    records = [
        # Valid training samples
        {"id": "os_atlas_valid_1", "instruction": "Click File", "conversations": [{"from": "gpt", "value": '{"action": "left_click", "coordinate": [100, 200]}'}]},
        {"id": "showui_desktop_valid_2", "source": "showui_train", "instruction": "Click OK", "conversations": [{"from": "gpt", "value": '{"action": "left_click", "coordinate": [0.5, 0.5]}'}]},
        # Leaked held-out samples that MUST be filtered
        {"id": "showdown-clicks-dev-001", "instruction": "Leaked sample 1"},
        {"id": "valid_id", "image": "showdown_dev/shot1.png", "instruction": "Leaked sample 2"},
        {"id": "valid_id_2", "source": "eval_dev_benchmark", "instruction": "Leaked sample 3"},
        {"id": "valid_id_3", "dataset": "showdown_clicks_eval", "instruction": "Leaked sample 4"},
        {"id": "valid_id_4", "custom_meta": {"benchmark": "showdown-clicks-dev"}, "instruction": "Leaked sample 5"},
    ]
    with open(sample_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    ds = GroundingDataset(dataset_paths=[str(sample_jsonl)], allow_synthetic_fallback=False)
    assert len(ds) == 2
    assert ds.leakage_filtered_count == 5


def test_golden_directory_clean_skip_and_normalization(tmp_path: Path):
    """Verifies missing golden trajectory directories cleanly skip, and ingested coordinates are normalized."""
    # 1. Missing directory cleanly skips
    missing_dir = tmp_path / "missing_golden"
    ds = GroundingDataset(dataset_paths=[str(missing_dir)], allow_synthetic_fallback=True)
    assert len(ds) == 1000  # Fallback triggered cleanly without crash
    assert ds.source_counts["synthetic"] == 1000

    # 2. Existing golden directory with mixed pixel and normalized coords + leakage
    golden_dir = tmp_path / "golden"
    golden_dir.mkdir()
    sample_traj = {
        "goal": "Test Golden Trajectory",
        "steps": [
            {"action": {"kind": "left_click", "coordinate": [640, 400]}},  # pixel coords
            {"action": {"kind": "right_click", "coordinate": [0.25, 0.75]}},  # normalized coords
        ],
    }
    with open(golden_dir / "sample_traj.json", "w", encoding="utf-8") as f:
        json.dump(sample_traj, f)

    # Leaked golden trajectory file must be filtered
    leaked_traj = {
        "goal": "Held-out showdown-clicks-dev trajectory",
        "steps": [{"action": {"kind": "left_click", "coordinate": [100, 100]}}],
    }
    with open(golden_dir / "showdown-clicks-dev_test.json", "w", encoding="utf-8") as f:
        json.dump(leaked_traj, f)

    ds_golden = GroundingDataset(dataset_paths=[str(golden_dir)], allow_synthetic_fallback=False)
    assert len(ds_golden) == 2
    assert ds_golden.leakage_filtered_count == 1
    # First step: 640/1280 = 0.5, 400/800 = 0.5
    assert ds_golden.samples[0]["target_xy"] == [0.5, 0.5]
    # Second step: already normalized
    assert ds_golden.samples[1]["target_xy"] == [0.25, 0.75]


def test_openai_and_sharegpt_format_ingestion_and_normalization(tmp_path: Path):
    """Verifies that OpenAI/HF (role/content) and ShareGPT (from/value) formats are ingested with dynamic resolution scaling."""
    sample_jsonl = tmp_path / "mixed_format.jsonl"
    dummy_img = tmp_path / "test_frame.png"
    from PIL import Image
    Image.new("RGB", (128, 128), color=(255, 0, 0)).save(dummy_img)

    records = [
        # OpenAI/HF format with 128x128 resolution specified in user prompt
        {
            "id": "hf_sample_1",
            "image": str(dummy_img),
            "conversations": [
                {
                    "role": "user",
                    "content": "<image>\nInstruction: Click the tab at (16, 64)\nScreen Resolution: 128x128\nCoordinate Space: absolute screen pixels [0 to 128, 0 to 128]\nOutput the physical action:"
                },
                {
                    "role": "assistant",
                    "content": '{"action": "left_click", "coordinate": [16, 64]}'
                }
            ]
        },
        # ShareGPT format with 1280x800 resolution
        {
            "id": "sharegpt_sample_2",
            "image": str(dummy_img),
            "width": 1280,
            "height": 800,
            "conversations": [
                {"from": "human", "value": "Click Submit button"},
                {"from": "gpt", "value": '{"action": "double_click", "coordinate": [640, 400]}'}
            ]
        },
        # Root-level bbox format
        {
            "id": "root_bbox_sample_3",
            "instruction": "Click Search Icon",
            "width": 1000,
            "height": 500,
            "bbox": [100, 200, 200, 300],
        }
    ]
    with open(sample_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    ds = GroundingDataset(dataset_paths=[str(sample_jsonl)], allow_synthetic_fallback=False)
    assert len(ds) == 3

    # Sample 1: 16/128 = 0.125, 64/128 = 0.5
    assert ds.samples[0]["instruction"] == "Click the tab at (16, 64)"
    assert ds.samples[0]["action_idx"] == ACTION_VOCAB_10.index("left_click")
    assert ds.samples[0]["target_xy"] == [0.125, 0.5]

    # Sample 2: 640/1280 = 0.5, 400/800 = 0.5
    assert ds.samples[1]["instruction"] == "Click Submit button"
    assert ds.samples[1]["action_idx"] == ACTION_VOCAB_10.index("double_click")
    assert ds.samples[1]["target_xy"] == [0.5, 0.5]

    # Sample 3: center of [100, 200, 200, 300] is [150, 250] -> 150/1000 = 0.15, 250/500 = 0.5
    assert ds.samples[2]["instruction"] == "Click Search Icon"
    assert ds.samples[2]["target_xy"][0] == pytest.approx(0.15)
    assert ds.samples[2]["target_xy"][1] == pytest.approx(0.5)

    # Verify __getitem__ loads real image pixels rather than zeros
    item = ds[0]
    assert item["image"].shape == (3, 800, 1280)
    assert (item["image"] > 0).sum() > 0


# --------------------------------------------------------------------------- #
# 5. Token Pruning and KV Memory Pause Verification
# --------------------------------------------------------------------------- #

def test_token_pruning_and_kv_memory_strictly_paused():
    """Verifies that token pruning and rolling KV memory are strictly disabled by default."""
    model = QwenGUIActorModel(dry_run=True)
    assert model.use_token_pruning is False
    assert model.use_rolling_kv is False
    assert model.pruner is None
    assert model.memory is None

    # Forward pass should not invoke pruner or memory
    images = torch.randn(1, 3, 400, 640)
    out = model(images)
    assert out["memory_state"] is None


def test_grid_hw_and_image_grid_thw_mutual_derivation():
    """Verifies mutual derivation: grid_hw from image_grid_thw, and image_grid_thw from grid_hw."""
    model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
    images = torch.randn(2, 3, 400, 640)

    # 1. Provide only grid_hw
    out1 = model(images, grid_hw=(14, 22))
    assert out1["grid_hw"] == (14, 22)

    # 2. Provide 2D image_grid_thw (B, 3)
    thw_2d = torch.tensor([[1, 28, 44]], dtype=torch.long)
    out2 = model(images, image_grid_thw=thw_2d)
    assert out2["grid_hw"] == (14, 22)

    # 3. Provide 1D image_grid_thw (3,)
    thw_1d = torch.tensor([1, 28, 44], dtype=torch.long)
    out3 = model(images, image_grid_thw=thw_1d)
    assert out3["grid_hw"] == (14, 22)


def test_ddp_multi_step_backward_with_unused_parameters(tmp_path: Path):
    """Verifies that DDP operates across multiple backward steps with find_unused_parameters=True."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
    store_file = tmp_path / "ddp_store"
    store = dist.FileStore(str(store_file), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    try:
        ddp_model = DDP(model, find_unused_parameters=True)
        optimizer = torch.optim.AdamW([p for p in ddp_model.parameters() if p.requires_grad], lr=1e-3)
        images = torch.randn(2, 3, 400, 640)
        target_actions = torch.tensor([0, 1], dtype=torch.long)

        # Must run multiple iterations without throwing "reduction in prior iteration" error
        for step in range(3):
            optimizer.zero_grad()
            out = ddp_model(images)
            loss = torch.nn.functional.cross_entropy(out["action_logits"], target_actions)
            loss.backward()
            optimizer.step()
            assert loss.item() > 0.0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_setup_distributed_reentry_when_initialized(tmp_path: Path):
    """Verifies that setup_distributed cleanly reuses an existing initialized process group."""
    import torch.distributed as dist

    store_file = tmp_path / "reentry_store"
    store = dist.FileStore(str(store_file), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    try:
        rank, world_size, local_rank, is_dist = setup_distributed()
        assert rank == 0
        assert world_size == 1
        assert is_dist is True
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# --------------------------------------------------------------------------- #
# 6. Multi-Resolution Overfit Sanity Clean Convergence
# --------------------------------------------------------------------------- #

def test_overfit_sanity_clean_convergence():
    """Verifies that run_overfit_sanity converges cleanly across all target resolutions."""
    test_resolutions = [(400, 640), (600, 800)]
    res = run_overfit_sanity(resolutions=test_resolutions, steps_per_res=25, lr=1e-3)

    assert len(res) == 2
    for r_key in ("400x640", "600x800"):
        assert r_key in res
        assert res[r_key]["converged"] is True
        assert res[r_key]["loss_drop"] > 0.0
        assert res[r_key]["final_loss"] < res[r_key]["initial_loss"]


def test_extract_features_and_precomputed_forwarding():
    """Verifies extract_features works with PIL images and precomputed feats forward correctly."""
    from PIL import Image
    model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
    pil_img = Image.new("RGB", (640, 400), color=(100, 150, 200))

    # Extract features
    feats = model.extract_features(images=[pil_img], queries=["Click the file menu"])
    assert "patch_feats" in feats
    assert "pooled_feats" in feats
    assert "grid_hw" in feats
    gh, gw = feats["grid_hw"]
    assert gh * gw == feats["patch_feats"].shape[1]

    # Forward with precomputed features
    out = model(
        patch_feats=feats["patch_feats"],
        pooled_feats=feats["pooled_feats"],
        grid_hw=(gh, gw),
    )
    assert "action_logits" in out
    assert "target_coords" in out
    assert out["target_coords"].shape == (1, 2)
    assert 0.0 <= out["target_coords"][0, 0].item() <= 1.0
    assert 0.0 <= out["target_coords"][0, 1].item() <= 1.0


def test_overfit_sanity_with_hf_sample_structure():
    """Verifies run_overfit_sanity with mock HF desktop samples achieving >=95% strict accuracy."""
    from PIL import Image
    model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
    samples = [
        {
            "id": f"test_sample_{i}",
            "image": Image.new("RGB", (640, 400), color=(i * 20, 100, 150)),
            "width": 640,
            "height": 400,
            "source": "showlab/ShowUI-desktop",
            "instruction": f"Click icon {i}",
            "target_action": 0,
            "target_coord": [0.35 + i * 0.05, 0.45],
            "target_bbox": [0.30 + i * 0.05, 0.40, 0.40 + i * 0.05, 0.50],
        }
        for i in range(4)
    ]

    res = run_overfit_sanity(model=model, samples=samples, steps_per_res=35, lr=1e-3)
    assert "hf_preflight" in res
    assert res["hf_preflight"]["converged"] is True
    assert res["hf_preflight"]["strict_accuracy"] >= 0.95
    assert res["hf_preflight"]["hits"] == 4


def test_split_train_val_prevents_inversion_on_skewed_screenshots():
    """Verifies bin-packed unique-screenshot split yields ~90% train / ~10% val even with oversized single-image groups."""
    ds = GroundingDataset(dataset_source="synthetic", max_samples=10, allow_synthetic_fallback=True)
    skewed_samples = []
    # 1 oversized image with 2,714 rows (mirrors synth_desktop_canvas.jpg in local dataset)
    for i in range(2714):
        skewed_samples.append({
            "instruction": f"Click {i}",
            "action_idx": 0,
            "target_xy": [0.5, 0.5],
            "target_bbox": [0.45, 0.45, 0.55, 0.55],
            "image_id": "synth_desktop_canvas.jpg",
        })
    # 150 normal screenshots with 10 elements each
    for s_idx in range(150):
        for e_idx in range(10):
            skewed_samples.append({
                "instruction": f"Click {s_idx}_{e_idx}",
                "action_idx": 0,
                "target_xy": [0.2, 0.3],
                "target_bbox": [0.15, 0.25, 0.25, 0.35],
                "image_id": f"win11_frame_{s_idx:04d}.jpg",
            })
    ds.samples = skewed_samples

    train_ds, val_ds = ds.split_train_val(val_ratio=0.10, seed=42)
    total = len(ds)
    train_pct = len(train_ds) / total
    val_pct = len(val_ds) / total

    assert 0.88 <= train_pct <= 0.92, f"Expected ~90% train, got {train_pct:.3f}"
    assert 0.08 <= val_pct <= 0.12, f"Expected ~10% val, got {val_pct:.3f}"

    # Verify zero screenshot overlap between train and val
    train_ids = {s["image_id"] for s in train_ds.samples}
    val_ids = {s["image_id"] for s in val_ds.samples}
    assert len(train_ids.intersection(val_ids)) == 0
    assert "synth_desktop_canvas.jpg" in train_ids


def test_split_train_val_never_splits_a_screenshot_for_validation_fallback():
    ds = GroundingDataset(dataset_source="synthetic", max_samples=10, allow_synthetic_fallback=True)

    ds.samples = [{"image_id": "only.jpg", "step": i} for i in range(6)]
    train_ds, val_ds = ds.split_train_val(val_ratio=0.1, seed=7)
    assert len(train_ds) == 6
    assert len(val_ds) == 0

    ds.samples = [
        {"image_id": image_id, "step": step}
        for image_id in ("large_a.jpg", "large_b.jpg")
        for step in range(6)
    ]
    train_ds, val_ds = ds.split_train_val(val_ratio=0.1, seed=7)
    train_ids = {sample["image_id"] for sample in train_ds.samples}
    val_ids = {sample["image_id"] for sample in val_ds.samples}
    assert train_ids and val_ids
    assert train_ids.isdisjoint(val_ids)
    assert len(val_ds) == 6  # holds out a whole image despite target budget=1


def test_unified_multitask_loss_multi_positive_bbox_and_components_sum():
    """Verifies weighted loss components sum cleanly to total_loss, Patch CE >= 60%, and multi-positive bbox supervision."""
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    criterion = UnifiedMultiTaskLoss(
        weight_action=0.5,
        weight_coord_l1=10.0,
        weight_coord_l2=10.0,
        weight_patch_ce=5.0,
    )

    # 2x2 grid of patches at centers [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]
    patch_coords = torch.tensor([
        [0.25, 0.25],
        [0.75, 0.25],
        [0.25, 0.75],
        [0.75, 0.75],
    ], dtype=torch.float32)

    # Batch size 2; item 0 target bbox covers top two patches (0 and 1)
    target_bboxes = torch.tensor([
        [0.10, 0.10, 0.90, 0.40],  # Contains patch 0 and patch 1
        [0.60, 0.60, 0.90, 0.90],  # Contains patch 3
    ], dtype=torch.float32)
    target_coords = torch.tensor([[0.50, 0.25], [0.75, 0.75]], dtype=torch.float32)
    target_actions = torch.tensor([0, 0], dtype=torch.long)

    # Model predicts patch 1 for item 0 (inside top bbox!) and patch 3 for item 1
    attn_logits = torch.tensor([
        [1.0, 5.0, 0.1, 0.1],
        [0.1, 0.1, 0.1, 5.0],
    ], dtype=torch.float32).unsqueeze(1)
    model_out = {
        "action_logits": torch.randn(2, 10),
        "target_coords": torch.tensor([[0.40, 0.30], [0.70, 0.70]], dtype=torch.float32),
        "attn_logits": attn_logits,
        "patch_coords": patch_coords,
    }

    loss_dict = criterion(
        model_out=model_out,
        target_actions=target_actions,
        target_coords=target_coords,
        target_bboxes=target_bboxes,
    )

    # Multi-positive hit check: patch 1 is inside item 0's bbox and patch 3 is inside item 1's bbox -> 100% hit
    assert loss_dict["patch_top1_acc"].item() == pytest.approx(1.0)

    # Exact summation check
    reconstructed = (
        loss_dict["weighted_patch_ce"]
        + loss_dict["weighted_coord_l1"]
        + loss_dict["weighted_coord_l2"]
        + loss_dict["weighted_action"]
    )
    assert loss_dict["total_loss"].item() == pytest.approx(reconstructed.item(), rel=1e-5)

    # Dominance check on realistic random-init logits
    rand_out = {
        "action_logits": torch.zeros(2, 10),
        "target_coords": torch.tensor([[0.40, 0.30], [0.70, 0.70]], dtype=torch.float32),
        "attn_logits": torch.zeros(2, 1, 100),
        "patch_coords": torch.rand(100, 2),
    }
    rand_loss = criterion(
        model_out=rand_out,
        target_actions=target_actions,
        target_coords=target_coords,
        target_bboxes=target_bboxes,
    )
    patch_share = rand_loss["weighted_patch_ce"].item() / rand_loss["total_loss"].item()
    assert patch_share >= 0.60, f"Expected Patch CE >= 60% of total loss, got {patch_share:.3f}"


def test_dataset_source_hf_showui_streaming_and_caching(tmp_path: Path):
    """Verifies hf_showui streaming, visual thumbnail capping, unreadable image skip, and disk caching."""
    from PIL import Image
    import sys
    import types

    img_a = Image.new("RGB", (800, 600), color=(10, 20, 30))
    img_b = Image.new("RGB", (1024, 768), color=(200, 210, 220))

    fake_rows = [
        # 3 elements on img_a -> capped at max_elements_per_image=2
        {"image": img_a, "point": [100, 100], "instruction": "Click A1"},
        {"image": img_a, "point": [200, 200], "instruction": "Click A2"},
        {"image": img_a, "point": [300, 300], "instruction": "Click A3"},
        # Unreadable/corrupted image -> skipped safely
        {"image": None, "point": [100, 100], "instruction": "Bad image"},
        # Held-out leakage -> filtered
        {"image": img_b, "point": [100, 100], "instruction": "showdown-clicks-dev test"},
        # 2 elements on img_b -> kept
        {"image": img_b, "bbox": [100, 100, 300, 200], "instruction": "Click B1"},
        {"image": img_b, "bbox": [400, 400, 500, 450], "instruction": "Click B2"},
    ]

    img_c = Image.new("RGB", (1280, 720), color=(50, 60, 70))
    img_mobile = Image.new("RGB", (810, 1555), color=(80, 90, 100))

    wave_rows = [
        # Generic DOM tag -> replaced by clean 'name'; clamped bbox [0.0, -10.0, 128.0, 72.0]
        {"image": img_c, "bbox": [0.0, -10.0, 128.0, 72.0], "instruction": "StaticText, link", "name": "about us button", "platform": "web", "language": "English"},
        # Mobile portrait -> filtered out
        {"image": img_mobile, "bbox": [10.0, 10.0, 100.0, 100.0], "instruction": "Tap", "name": "close button", "platform": "mobile", "language": "English"},
    ]

    class FakeStreamDS(list):
        def shuffle(self, seed=42, buffer_size=2000):
            return self

    fake_datasets_mod = types.ModuleType("datasets")
    call_count = {"n": 0}

    def fake_load_dataset(repo_name, *args, **kwargs):
        call_count["n"] += 1
        if repo_name == "showlab/ShowUI-desktop":
            return FakeStreamDS(fake_rows)
        if repo_name == "agentsea/wave-ui":
            return FakeStreamDS(wave_rows)
        return FakeStreamDS([])

    fake_datasets_mod.load_dataset = fake_load_dataset

    with patch.dict(sys.modules, {"datasets": fake_datasets_mod}):
        ds = GroundingDataset(
            dataset_source="hf_showui",
            hf_samples=10,
            max_elements_per_image=2,
            cache_dir=str(tmp_path),
            allow_synthetic_fallback=False,
        )
        calls_initial = call_count["n"]
        assert calls_initial == 2
        # Expected: 4 from ShowUI-desktop + 1 landscape web from wave-ui (mobile filtered) = 5 samples
        assert len(ds) == 5
        assert ds.leakage_filtered_count == 1
        assert "image_bytes" in ds.samples[0]
        assert any(s["instruction"] == "Click about us button" for s in ds.samples)
        for s in ds.samples:
            assert all(0.0 <= v <= 1.0 for v in s["target_bbox"])

        # Verify __getitem__ JPEG decode shape & range
        item = ds[0]
        assert item["image"].shape == (3, 800, 1280)
        assert item["image"].dtype == torch.float32
        assert 0.0 <= item["image"].min().item() <= item["image"].max().item() <= 1.0

        # Second load should hit disk cache without invoking load_dataset again
        ds_cached = GroundingDataset(
            dataset_source="hf_showui",
            hf_samples=10,
            max_elements_per_image=2,
            cache_dir=str(tmp_path),
            allow_synthetic_fallback=False,
        )
        assert call_count["n"] == calls_initial
        assert len(ds_cached) == 5


def test_run_ddp_training_loss_breakdown_and_val_logging(tmp_path: Path, capsys):
    """Verifies run_ddp_training logs weighted loss breakdown and capped epoch-end Val Strict Acc."""
    run_ddp_training = train_vla_module.run_ddp_training

    with patch.object(train_vla_module, "QwenGUIActorModel") as mock_model_cls:
        # Force dry_run=True inside QwenGUIActorModel while letting run_ddp_training run validation
        real_cls = QwenGUIActorModel
        mock_model_cls.side_effect = lambda **kwargs: real_cls(**{**kwargs, "dry_run": True})

        with patch.object(train_vla_module.torch.cuda, "is_available", return_value=False):
            run_ddp_training(
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                save_dir=str(tmp_path / "ckpts"),
                dry_run=False,
                max_samples=24,
                dataset_source="synthetic",
                max_val_samples=2,
                no_early_abort=True,
            )

    captured = capsys.readouterr().out
    assert "Dataset Partitioning (synthetic):" in captured
    assert "Epoch-End Eval Capped at 2 samples" in captured
    assert "Total Loss:" in captured
    assert "Weighted: [Patch CE (w=5.0):" in captured
    assert "[VAL] Epoch [1/1] Val Strict (0px) Acc:" in captured
    assert "Val Patch Acc:" in captured
    assert (tmp_path / "ckpts" / "gui_actor_step6_2_epoch_1.pt").exists()


def test_fp16_overflow_and_nan_guard_prevents_weight_poisoning():
    """Verifies QwenGUIActorModel catches non-finite backbone features and flags backbone_overflow cleanly."""
    model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
    patch_feats = torch.randn(2, 16, 2048)
    pooled_feats = torch.randn(2, 2048)
    # Inject FP16 overflow Inf / NaN values
    patch_feats[0, 3, 10] = float("inf")
    pooled_feats[1, 5] = float("nan")

    out = model(patch_feats=patch_feats, pooled_feats=pooled_feats, grid_hw=(4, 4))
    assert out["backbone_overflow"] is True
    assert torch.isfinite(out["attn_logits"]).all()
    assert torch.isfinite(out["target_coords"]).all()
    assert torch.isfinite(out["action_logits"]).all()


def test_ddp_zero_loss_fallback_no_double_ready_hook(tmp_path: Path):
    """Verifies DDP zero-loss fallback backward through connected outputs never double-marks unused parameters."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    store_file = tmp_path / "ddp_zero_fallback_store"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file:///{store_file.as_posix()}",
        rank=0,
        world_size=1,
    )
    try:
        model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)
        ddp_model = DDP(model, find_unused_parameters=True)
        opt = torch.optim.AdamW([p for p in ddp_model.parameters() if p.requires_grad], lr=1e-3)

        for step_ok in (False, True):
            opt.zero_grad()
            imgs = torch.randn(2, 3, 256, 256)
            out = ddp_model(imgs)
            if step_ok:
                loss = (
                    out["action_logits"].sum()
                    + out["target_coords"].sum()
                    + out["attn_logits"].sum()
                )
            else:
                loss = (
                    out["action_logits"].sum() * 0.0
                    + out["target_coords"].sum() * 0.0
                    + out["attn_logits"].sum() * 0.0
                )
            loss.backward()
            if step_ok:
                opt.step()
    finally:
        dist.destroy_process_group()


def test_fp16_overflow_guard_hooks_prevent_rmsnorm_nan():
    """Verifies _install_fp16_overflow_guards prevents >65504 MLP overflow from turning into RMSNorm Inf*0=NaN."""
    _install_fp16_overflow_guards = train_vla_module._install_fp16_overflow_guards

    class ToyRMSNorm(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim, dtype=torch.float16))

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            in_dtype = hidden_states.dtype
            x = hidden_states.to(torch.float32)
            var = x.pow(2).mean(-1, keepdim=True)
            normed = x * torch.rsqrt(var + 1e-6)
            return self.weight * normed.to(in_dtype)

    class ToyMLP(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            # Simulates SwiGLU spike exceeding float16 max (65,504 -> +inf)
            return hidden_states * 1000.0

    class ToyBlock(torch.nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.mlp = ToyMLP()
            self.post_norm = ToyRMSNorm(dim)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            out = self.mlp(hidden_states)
            return self.post_norm(hidden_states + out)

    block_unguarded = ToyBlock().eval()
    x = torch.full((1, 4, 8), 100.0, dtype=torch.float16)
    with torch.no_grad():
        raw_out = block_unguarded(x)
    assert torch.isnan(raw_out).any(), "Expected unguarded FP16 +inf -> RMSNorm to produce NaN"

    block_guarded = ToyBlock().eval()
    n_hooks = _install_fp16_overflow_guards(block_guarded)
    assert n_hooks == 3  # ToyBlock + ToyMLP + ToyRMSNorm
    assert _install_fp16_overflow_guards(block_guarded) == 0  # Idempotent

    with torch.no_grad():
        safe_out = block_guarded(x)
    assert torch.isfinite(safe_out).all(), f"Expected finite output with FP16 guards, got {safe_out}"


def test_resolve_backbone_dtype_and_down_proj_fp16_guard():
    """Verifies _resolve_backbone_dtype(auto) on Turing vs Ampere and down_proj pre-hook Inf*0=NaN guard."""
    _resolve_backbone_dtype = train_vla_module._resolve_backbone_dtype
    _install_fp16_overflow_guards = train_vla_module._install_fp16_overflow_guards

    assert _resolve_backbone_dtype("fp16") == torch.float16
    assert _resolve_backbone_dtype("bf16") == torch.bfloat16

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(7, 5)
    ):
        assert _resolve_backbone_dtype("auto") == torch.float16

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(8, 0)
    ):
        assert _resolve_backbone_dtype("auto") == torch.bfloat16

    class ToyQwenMLP(torch.nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)
            self.up_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)
            self.down_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)
            with torch.no_grad():
                torch.nn.init.eye_(self.gate_proj.weight)
                torch.nn.init.eye_(self.up_proj.weight)
                # Zero column/row in down_proj triggers Inf * 0.0 -> NaN when unguarded
                self.down_proj.weight.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    x = torch.full((1, 2, 8), 300.0, dtype=torch.float16)
    unguarded = ToyQwenMLP().eval()
    with torch.no_grad():
        raw = unguarded(x)
    assert torch.isnan(raw).any(), "Expected silu(300)*300 -> Inf * 0 = NaN inside down_proj when unguarded"

    guarded = ToyQwenMLP().eval()
    n_hooks = _install_fp16_overflow_guards(guarded)
    assert n_hooks == 2  # ToyQwenMLP (post) + down_proj (pre)
    with torch.no_grad():
        safe = guarded(x)
    assert torch.isfinite(safe).all(), f"Expected finite output from guarded down_proj, got {safe}"


def test_subpixel_coords_loss_supervision_and_component_sum():
    """Verifies UnifiedMultiTaskLoss supervises subpixel_coords directly while keeping exact component sum."""
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    criterion = UnifiedMultiTaskLoss(
        weight_action=0.5,
        weight_coord_l1=10.0,
        weight_coord_l2=10.0,
        weight_patch_ce=5.0,
    )
    b, k = 2, 16
    xs = (torch.arange(4, dtype=torch.float32) + 0.5) / 4.0
    ys = (torch.arange(4, dtype=torch.float32) + 0.5) / 4.0
    my, mx = torch.meshgrid(ys, xs, indexing="ij")
    patch_coords = torch.stack([mx.flatten(), my.flatten()], dim=-1)

    target_coords = torch.tensor([[0.125, 0.125], [0.875, 0.875]], dtype=torch.float32)
    target_actions = torch.tensor([0, 0], dtype=torch.long)

    attn_logits = torch.zeros(b, k, requires_grad=True)
    soft_xy = torch.tensor([[0.50, 0.50], [0.50, 0.50]], dtype=torch.float32, requires_grad=True)
    sub_xy = torch.tensor([[0.125, 0.125], [0.875, 0.875]], dtype=torch.float32, requires_grad=True)
    action_logits = torch.zeros(b, 10, requires_grad=True)

    loss_dict = criterion(
        {
            "attn_logits": attn_logits,
            "target_coords": soft_xy,
            "subpixel_coords": sub_xy,
            "patch_coords": patch_coords.unsqueeze(0).expand(b, -1, -1),
            "action_logits": action_logits,
        },
        target_coords=target_coords,
        target_actions=target_actions,
    )

    component_sum = (
        loss_dict["weighted_patch_ce"]
        + loss_dict["weighted_coord_l1"]
        + loss_dict["weighted_coord_l2"]
        + loss_dict["weighted_action"]
    )
    assert torch.allclose(loss_dict["total_loss"], component_sum, atol=1e-6)
    # Direct subpixel error is zero here, so L1 must be 0.35 * mean(|0.5 - target|) = 0.35 * 0.375
    assert abs(loss_dict["loss_coord_l1"].item() - (0.35 * 0.375)) < 1e-5

    loss_dict["total_loss"].backward()
    assert sub_xy.grad is not None and torch.isfinite(sub_xy.grad).all()
    assert soft_xy.grad is not None and torch.isfinite(soft_xy.grad).all()


def test_lora_linear_enable_and_out_of_place_fp16_backward():
    """Verifies LoRALinear wraps only top N decoder layers and supports finite FP16 out-of-place backward."""
    LoRALinear = train_vla_module.LoRALinear
    _install_fp16_overflow_guards = train_vla_module._install_fp16_overflow_guards

    class ToyAttn(torch.nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)
            self.k_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)
            self.v_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)
            self.o_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.self_attn = ToyAttn(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.self_attn(x)

    class ToyBackbone(torch.nn.Module):
        def __init__(self, num_layers: int = 4, dim: int = 16) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList(
                [ToyDecoderLayer(dim) for _ in range(num_layers)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.model.language_model.layers:
                x = layer(x)
            return x

    model = QwenGUIActorModel(dry_run=True, backbone_hidden_dim=16, pointer_hidden_dim=16, query_dim=16)
    toy_bb = ToyBackbone(num_layers=4, dim=16).eval()
    for p in toy_bb.parameters():
        p.requires_grad = False
    _install_fp16_overflow_guards(toy_bb)
    model.backbone = toy_bb

    wrapped = model.enable_lora(lora_layers=2, r=4, lora_alpha=8.0)
    assert wrapped == 8  # 2 layers * (q, k, v, o)
    assert model.lora_config == {"lora_layers": 2, "r": 4, "lora_alpha": 8.0}

    # Lower 2 layers remain frozen plain Linear; upper 2 use LoRALinear
    layers = toy_bb.model.language_model.layers
    assert not isinstance(layers[0].self_attn.q_proj, LoRALinear)
    assert isinstance(layers[2].self_attn.q_proj, LoRALinear)
    assert isinstance(layers[3].self_attn.o_proj, LoRALinear)

    model.train(True)
    assert layers[2].self_attn.q_proj.base_layer.training is False
    assert layers[2].self_attn.q_proj.training is True

    # Simulate FP16 overflow spike (70000 -> +inf) entering LoRA-wrapped o_proj; must backprop finite grads
    x = torch.full((2, 4, 16), 2.0, dtype=torch.float16, requires_grad=True)
    out = toy_bb(x).float().pow(2).mean()
    out.backward()
    lora_grads = [
        p.grad for n, p in toy_bb.named_parameters() if "lora_" in n and p.requires_grad
    ]
    assert len(lora_grads) == 16  # 8 projections * (lora_A + lora_B)
    assert all(g is not None and torch.isfinite(g).all() for g in lora_grads)
    saved_keys = [k for k in model.state_dict() if (not k.startswith("backbone.") or ".lora_" in k)]
    assert any(".lora_A." in k for k in saved_keys)
    assert any(".lora_B." in k for k in saved_keys)
    assert not any("layers.0." in k for k in saved_keys)


def test_frozen_prefix_and_visual_zero_activation_waste():
    """Verifies visual tower & frozen prefix run in torch.no_grad() and boundary detaches cleanly."""
    grad_flags = {"visual": [], "layers": []}

    class ToyVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(16, 16, bias=False)

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            grad_flags["visual"].append(torch.is_grad_enabled())
            return self.proj(img)

    class ToyAttn(torch.nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(dim, dim, bias=False)
            self.k_proj = torch.nn.Linear(dim, dim, bias=False)
            self.v_proj = torch.nn.Linear(dim, dim, bias=False)
            self.o_proj = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class ToyLayer(torch.nn.Module):
        def __init__(self, idx: int, dim: int = 16) -> None:
            super().__init__()
            self.idx = idx
            self.self_attn = ToyAttn(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            grad_flags["layers"].append((self.idx, torch.is_grad_enabled(), x.requires_grad, x.grad_fn is not None))
            return x + self.self_attn(x)

    class ToyVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.visual = ToyVisual()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([ToyLayer(i, 16) for i in range(4)])

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            x = self.model.visual(img)
            for layer in self.model.language_model.layers:
                x = layer(x)
            return x

    vlm = ToyVLM().eval()
    for p in vlm.parameters():
        p.requires_grad = False

    model = QwenGUIActorModel(dry_run=True, backbone_hidden_dim=16, pointer_hidden_dim=16, query_dim=16)
    model.backbone = vlm
    wrapped = model.enable_lora(lora_layers=2, r=4, lora_alpha=8.0)
    assert wrapped == 8
    model.train(True)

    # Even when outer context has enable_grad(), visual & layers 0..1 must execute inside no_grad()
    inp = torch.randn(1, 5, 16, requires_grad=True)
    with torch.enable_grad():
        out = vlm(inp)
    loss = out.pow(2).sum()
    loss.backward()

    assert grad_flags["visual"] == [False]
    # Layers 0 & 1 had grad disabled; boundary layer 2 & layer 3 ran under enable_grad()
    # and detached entering layer 2 (grad_fn=False while requires_grad=True during forward, checkpoint replays during backward)
    first_pass_layers = grad_flags["layers"][:4]
    assert first_pass_layers[0][0] == 0 and first_pass_layers[0][1] is False
    assert first_pass_layers[1][0] == 1 and first_pass_layers[1][1] is False
    assert first_pass_layers[2][0] == 2 and first_pass_layers[2][1] is True
    assert first_pass_layers[2][2] is True and first_pass_layers[2][3] is False
    assert first_pass_layers[3][0] == 3 and first_pass_layers[3][1] is True
    # Input image gradient must be zero/None because frozen prefix detached cleanly
    assert inp.grad is None
    assert vlm.model.visual.proj.weight.grad is None


def test_extract_features_reraises_oom_without_heavy_fallback():
    """Verifies extract_features re-raises torch.OutOfMemoryError instead of calling output_hidden_states=True."""
    model = QwenGUIActorModel(dry_run=True, backbone_hidden_dim=16, pointer_hidden_dim=16, query_dim=16)

    class OOMBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            self.config = type("Cfg", (), {"image_token_id": 99})()
            self.dtype = torch.float16
            self.fallback_called = False
            self.model = self._Inner()

        class _Inner(torch.nn.Module):
            def forward(self, **kwargs):
                raise torch.OutOfMemoryError("Simulated CUDA OOM")

        def forward(self, **kwargs):
            self.fallback_called = True
            raise AssertionError("Heavy fallback must not run after torch.OutOfMemoryError")

    class DummyProcessor:
        def __init__(self) -> None:
            self.tokenizer = type("Tok", (), {"convert_tokens_to_ids": lambda self, s: 99})()

        def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True) -> str:
            return "<|image_pad|>"

        def __call__(self, text=None, images=None, padding=True, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([[99, 10]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
            }

    oom_bb = OOMBackbone()
    model.backbone = oom_bb
    model.processor = DummyProcessor()

    with pytest.raises(torch.OutOfMemoryError, match="Simulated CUDA OOM"):
        model.extract_features(images=torch.zeros(1, 3, 64, 64), queries=["Click"])
    assert oom_bb.fallback_called is False


def test_eval_script_fail_closed_on_missing_checkpoint(tmp_path):
    """Verifies eval_gui_actor_showdown refuses to evaluate missing checkpoint unless allow_untrained=True."""
    eval_path = Path(repo_root) / "kaggle" / "eval_gui_actor_showdown.py"
    eval_spec = importlib.util.spec_from_file_location("eval_gui_actor_showdown", eval_path)
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)

    missing_ckpt = str(tmp_path / "does_not_exist.pt")
    with pytest.raises(FileNotFoundError, match="Fail-closed eval gate"):
        eval_mod.run_evaluation(
            checkpoint_path=missing_ckpt,
            cache_dir=str(tmp_path / "cache"),
            output_path=str(tmp_path / "out.json"),
        )


def test_gui_actor_pointer_offset_zero_init_and_gelu_skew_stability():
    """Verifies offset_mlp starts centered at zero under GELU-skewed features and keeps 3,978,386 params."""
    from avcs.models.vla_cortex import GUIActorPatchPointer

    ptr = GUIActorPatchPointer(patch_dim=512, query_dim=512, hidden_dim=512)
    xs = (torch.arange(4, dtype=torch.float32) + 0.5) / 4.0
    ys = (torch.arange(4, dtype=torch.float32) + 0.5) / 4.0
    my, mx = torch.meshgrid(ys, xs, indexing="ij")
    patch_coords = torch.stack([mx.flatten(), my.flatten()], dim=-1)

    skewed_patches = torch.full((2, 16, 512), 12.0)
    skewed_query = torch.full((2, 512), 12.0)
    out = ptr(
        query_input=skewed_query,
        patch_tokens=skewed_patches,
        patch_coords=patch_coords,
        patch_stride=(0.25, 0.25),
    )
    assert torch.isfinite(out.delta).all()
    assert torch.allclose(out.delta, torch.zeros_like(out.delta), atol=1e-6)
    assert torch.allclose(out.subpixel_coords, patch_coords[out.patch_index], atol=1e-6)

    dry_model = QwenGUIActorModel(dry_run=True, lora_layers=0)
    assert dry_model.get_parameter_summary()["trainable_params"] == 3_978_386


def test_unified_loss_subpixel_pos_mask_gating():
    """Verifies subpixel Smooth-L1 loss is supervised ONLY when argmax hits positive target bbox."""
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    criterion = UnifiedMultiTaskLoss(
        weight_action=0.5,
        weight_coord_l1=10.0,
        weight_coord_l2=10.0,
        weight_patch_ce=5.0,
    )
    b, k = 2, 4
    patch_coords = torch.tensor([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]])
    target_coords = torch.tensor([[0.25, 0.25], [0.75, 0.75]])
    target_bboxes = torch.tensor([[0.10, 0.10, 0.40, 0.40], [0.60, 0.60, 0.90, 0.90]])
    target_actions = torch.tensor([0, 0], dtype=torch.long)

    # Sample 0 argmax hits patch 0 (inside bbox 0); Sample 1 argmax hits patch 0 (OUTSIDE bbox 1)
    attn_logits = torch.tensor([[10.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]], requires_grad=True)
    soft_xy = torch.tensor([[0.25, 0.25], [0.25, 0.25]], requires_grad=True)
    sub_xy = torch.tensor([[0.30, 0.30], [0.99, 0.99]], requires_grad=True)
    action_logits = torch.zeros(b, 10, requires_grad=True)

    loss_dict = criterion(
        {
            "attn_logits": attn_logits,
            "target_coords": soft_xy,
            "subpixel_coords": sub_xy,
            "patch_coords": patch_coords.unsqueeze(0).expand(b, -1, -1),
            "action_logits": action_logits,
        },
        target_actions=target_actions,
        target_coords=target_coords,
        target_bboxes=target_bboxes,
    )
    assert abs(loss_dict["subpixel_pos_frac"].item() - 0.5) < 1e-6
    component_sum = (
        loss_dict["weighted_patch_ce"]
        + loss_dict["weighted_coord_l1"]
        + loss_dict["weighted_coord_l2"]
        + loss_dict["weighted_action"]
    )
    assert torch.allclose(loss_dict["total_loss"], component_sum, atol=1e-6)
    loss_dict["total_loss"].backward()
    assert sub_xy.grad is not None
    assert sub_xy.grad[0].abs().sum().item() > 0.0
    assert torch.allclose(sub_xy.grad[1], torch.zeros_like(sub_xy.grad[1]), atol=1e-7)

    # All-miss batch must keep zero gradient on sub_xy without NaNs
    sub_xy_miss = torch.tensor([[0.99, 0.99], [0.10, 0.10]], requires_grad=True)
    attn_miss = torch.tensor([[0.0, 0.0, 0.0, 10.0], [10.0, 0.0, 0.0, 0.0]])
    loss_miss = criterion(
        {
            "attn_logits": attn_miss,
            "target_coords": torch.zeros(b, 2),
            "subpixel_coords": sub_xy_miss,
            "patch_coords": patch_coords.unsqueeze(0).expand(b, -1, -1),
            "action_logits": torch.zeros(b, 10),
        },
        target_actions=target_actions,
        target_coords=target_coords,
        target_bboxes=target_bboxes,
    )
    assert loss_miss["subpixel_pos_frac"].item() == 0.0
    loss_miss["total_loss"].backward()
    assert torch.isfinite(sub_xy_miss.grad).all()
    assert torch.allclose(sub_xy_miss.grad, torch.zeros_like(sub_xy_miss.grad), atol=1e-7)


def test_clean_provenance_and_os_atlas_archive_ingestion(tmp_path):
    """Verifies DATA_PROVENANCE.yaml enforcement and OS-Atlas desktop zip+json ingestion."""
    import io
    import zipfile
    from collections import defaultdict
    from PIL import Image

    GroundingDataset._validate_clean_provenance(("showlab/ShowUI-desktop", "OS-Copilot/OS-Atlas-data"))
    with pytest.raises(ValueError, match="blocked"):
        GroundingDataset._validate_clean_provenance(("agentsea/wave-ui",))
    with pytest.raises(ValueError, match="not listed"):
        GroundingDataset._validate_clean_provenance(("unknown/dataset",))

    json_path = tmp_path / "macos_splited.json"
    zip_path = tmp_path / "macos_images.zip"
    records = [
        {
            "img_filename": "macos_app/window_01.png",
            "elements": [
                {"instruction": "Click Save button", "bbox": [0.1, 0.2, 0.3, 0.4], "data_type": "button"},
                {"instruction": "Leakage showdown-clicks-dev item", "bbox": [0.5, 0.5, 0.6, 0.6], "data_type": "button"},
            ],
        }
    ]
    json_path.write_text(json.dumps(records), encoding="utf-8")

    img_buf = io.BytesIO()
    Image.new("RGB", (160, 100), color=(32, 64, 128)).save(img_buf, format="PNG")
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("macos_app/window_01.png", img_buf.getvalue())

    ds = GroundingDataset(dataset_source="synthetic", max_samples=2, allow_synthetic_fallback=True)
    added = ds._ingest_os_atlas_desktop_archive(
        json_path=json_path,
        zip_path=zip_path,
        split_name="macos",
        max_to_add=10,
        max_elements_per_image=5,
        elements_per_img=defaultdict(int),
    )
    assert len(added) == 1
    assert added[0]["instruction"] == "Click Save button"
    assert added[0]["source"] == "OS-Copilot/OS-Atlas-data"
    assert added[0]["source_split"] == "macos"
    assert abs(added[0]["target_xy"][0] - 0.2) < 1e-6
    assert abs(added[0]["target_xy"][1] - 0.3) < 1e-6
    assert added[0]["target_bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert ds.leakage_filtered_count >= 1


def test_resume_checkpoint_restores_head_tensors(tmp_path):
    """Verifies load_checkpoint_into_model restores head tensors and fails closed on missing files."""
    load_ckpt = train_vla_module.load_checkpoint_into_model
    with pytest.raises(FileNotFoundError, match="Resume checkpoint not found"):
        load_ckpt(QwenGUIActorModel(dry_run=True), tmp_path / "missing.pt")

    src_model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=64, query_dim=64, backbone_hidden_dim=64)
    with torch.no_grad():
        src_model.patch_proj[0].bias.fill_(0.42)
    ckpt_path = tmp_path / "ckpt_epoch_3.pt"
    torch.save(
        {
            "epoch": 3,
            "model_state_dict": {k: v for k, v in src_model.state_dict().items() if not k.startswith("backbone.")},
            "lora_config": None,
        },
        ckpt_path,
    )

    dst_model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=64, query_dim=64, backbone_hidden_dim=64)
    meta = load_ckpt(dst_model, ckpt_path)
    assert meta["epoch"] == 3
    assert len(meta["head_missing"]) == 0
    assert torch.allclose(dst_model.patch_proj[0].bias, torch.full_like(dst_model.patch_proj[0].bias, 0.42))

    state = src_model.state_dict()
    trainable_names = {name for name, param in src_model.named_parameters() if param.requires_grad}
    pointer_keys = [name for name in trainable_names if name.startswith("pointer.")]
    assert pointer_keys, "dry-run fixture must expose a trainable spatial pointer"
    missing_pointer_path = tmp_path / "missing_pointer.pt"
    missing_pointer_state = dict(state)
    missing_pointer_state.pop(pointer_keys[0])
    torch.save({"model_state_dict": missing_pointer_state}, missing_pointer_path)
    with pytest.raises(ValueError, match="missing trainable/head tensors"):
        load_ckpt(
            QwenGUIActorModel(dry_run=True, pointer_hidden_dim=64, query_dim=64, backbone_hidden_dim=64),
            missing_pointer_path,
        )

    frozen_base_keys = [name for name in state if name.startswith("backbone.") and name not in trainable_names]
    if frozen_base_keys:
        base_path = tmp_path / "missing_frozen_base.pt"
        base_state = dict(state)
        base_state.pop(frozen_base_keys[0])
        torch.save({"model_state_dict": base_state}, base_path)
        assert load_ckpt(QwenGUIActorModel(dry_run=True, pointer_hidden_dim=64, query_dim=64, backbone_hidden_dim=64), base_path)["head_missing"] == []

    incomplete_path = tmp_path / "incomplete.pt"
    torch.save({"model_state_dict": {}}, incomplete_path)
    with pytest.raises(ValueError, match="Empty model_state_dict"):
        load_ckpt(QwenGUIActorModel(dry_run=True, pointer_hidden_dim=64, query_dim=64, backbone_hidden_dim=64), incomplete_path)

    malformed_path = tmp_path / "malformed.pt"
    malformed_state = {k: v for k, v in src_model.state_dict().items() if not k.startswith("backbone.")}
    malformed_state["not_a_model_tensor"] = torch.zeros(1)
    torch.save({"model_state_dict": malformed_state}, malformed_path)
    with pytest.raises(ValueError, match="unexpected tensors"):
        load_ckpt(QwenGUIActorModel(dry_run=True, pointer_hidden_dim=64, query_dim=64, backbone_hidden_dim=64), malformed_path)


def test_discover_verified_demo_dirs_fast_walk_and_safety_filter(tmp_path: Path):
    import importlib.util
    from avcs.data.lerobot_v3 import discover_verified_demo_dirs

    root = tmp_path / "kaggle_input" / "dataset"
    # Unaudited demo_01..09 and invalid missing-data dir must be excluded
    (root / "demo_01" / "data").mkdir(parents=True)
    (root / "demo_09" / "data").mkdir(parents=True)
    (root / "demo_15").mkdir(parents=True)  # missing data/ subdir
    # Valid verified dirs in scrambled order
    for idx in (60, 17, 20, 10):
        (root / f"demo_{idx}" / "data").mkdir(parents=True)
        (root / f"demo_{idx}" / "videos").mkdir(parents=True)

    found = discover_verified_demo_dirs(tmp_path / "kaggle_input")
    assert [Path(p).name for p in found] == ["demo_10", "demo_17", "demo_20", "demo_60"]

    runner_path = Path(__file__).resolve().parent.parent / "kaggle" / "run_step4_windows_stage2.py"
    spec = importlib.util.spec_from_file_location("avcs_step4_runner_test", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.find_verified_demo_dirs(str(tmp_path / "kaggle_input")) == found


def test_contiguous_episode_shard_sampler_keeps_episodes_intact():
    from avcs.data.lerobot_v3 import ContiguousEpisodeShardSampler

    class _DummyDS:
        def __init__(self) -> None:
            self.samples = (
                [{"episode_id": "ep_a", "step": i} for i in range(5)]
                + [{"episode_id": "ep_b", "step": i} for i in range(3)]
                + [{"episode_id": "ep_c", "step": i} for i in range(4)]
                + [{"episode_id": "ep_d", "step": i} for i in range(2)]
            )

        def __len__(self) -> int:
            return len(self.samples)

    ds = _DummyDS()
    s0 = list(ContiguousEpisodeShardSampler(ds, num_replicas=2, rank=0))
    s1 = list(ContiguousEpisodeShardSampler(ds, num_replicas=2, rank=1))
    assert len(s0) == len(s1) == 7

    # Rank 0 gets ep_a (0..4) + ep_d (12..13); Rank 1 gets ep_b (5..7) + ep_c (8..11)
    assert s0 == [0, 1, 2, 3, 4, 12, 13]
    assert s1 == [5, 6, 7, 8, 9, 10, 11]



