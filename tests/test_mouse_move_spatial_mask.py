"""Unit tests for excluding mid-air mouse_move from pointer spatial_loss_mask and Showdown region center diagnostics."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_step(action_kind: int, step_index: int = 0):
    return types.SimpleNamespace(
        episode_id="ep_unit_01",
        step_index=step_index,
        action_kind=action_kind,
        task_instruction="click save button",
        subgoal_instruction="",
        typed_text="",
        target_xy=(0.5, 0.5),
        cursor_pre_xy=(0.2, 0.2),
        drag_trajectory_xy=(),
        scroll_delta=(0.0, 0.0),
        hotkey_ids=(),
        image_bytes=b"",
        screen_width=1920,
        screen_height=1200,
        dpi_scale=1.5,
    )


def test_exclude_mouse_move_spatial_loss_flag_and_masking():
    train_mod = _load_module("train_vla_gui_actor_test_mm", REPO_ROOT / "kaggle" / "train_vla_gui_actor.py")
    ds_on = train_mod.GroundingDataset(
        dataset_paths=None,
        dataset_source="synthetic",
        max_samples=2,
        allow_synthetic_fallback=True,
        stream_hf=False,
        exclude_mouse_move_spatial_loss=True,
    )
    ds_off = train_mod.GroundingDataset(
        dataset_paths=None,
        dataset_source="synthetic",
        max_samples=2,
        allow_synthetic_fallback=True,
        stream_hf=False,
        exclude_mouse_move_spatial_loss=False,
    )
    assert ds_on.exclude_mouse_move_spatial_loss is True
    assert ds_off.exclude_mouse_move_spatial_loss is False

    src = (REPO_ROOT / "kaggle" / "train_vla_gui_actor.py").read_text(encoding="utf-8")
    assert "spatial_kinds = (0, 1, 2, 4) if self.exclude_mouse_move_spatial_loss else (0, 1, 2, 3, 4)" in src
    assert '"exclude_mouse_move_spatial_loss": bool(exclude_mouse_move_spatial_loss)' in src
    assert '"--exclude-mouse-move-spatial-loss"' in src


def test_step4_runner_wires_exclude_mouse_move_spatial_loss():
    runner_mod = _load_module("run_step4_test_mm", REPO_ROOT / "kaggle" / "run_step4_windows_stage2.py")
    cfg_default, opts_default = runner_mod.build_step4_training_options({})
    assert cfg_default["exclude_mouse_move_spatial_loss"] is False
    assert "--exclude-mouse-move-spatial-loss" not in opts_default

    cfg_on, opts_on = runner_mod.build_step4_training_options(
        {"AVCS_STEP4_EXCLUDE_MOUSE_MOVE_SPATIAL_LOSS": "1"}
    )
    assert cfg_on["exclude_mouse_move_spatial_loss"] is True
    assert "--exclude-mouse-move-spatial-loss" in opts_on


def test_eval_showdown_exposes_ms_region_center_metric():
    src = (REPO_ROOT / "kaggle" / "eval_gui_actor_showdown.py").read_text(encoding="utf-8")
    assert '"ms_region_center":' in src
    assert "ms_region_point_from_attn" in src
    assert 'PRIMARY_POINTER_STRATEGY = "subpixel_argmax"' in src
