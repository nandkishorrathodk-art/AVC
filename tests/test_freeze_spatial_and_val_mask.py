"""Tests for --freeze-spatial-keep-lora, sp_mask validation gating, and provenance keys."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import torch
import torch.nn as nn


def _load_trainer():
    trainer_path = Path(__file__).resolve().parents[1] / "kaggle" / "train_vla_gui_actor.py"
    name = "avcs_test_freeze_spatial_trainer"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, trainer_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_overfit_check_retains_new_run_metadata_keys():
    path = Path(__file__).resolve().parents[1] / "avcs" / "train" / "overfit_check.py"
    src = path.read_text(encoding="utf-8")
    for key in (
        "exclude_mouse_move_spatial_loss",
        "guard_score_mode",
        "guard_windows_wilson_lb_pct",
        "freeze_spatial_keep_lora",
        "pointer_frozen",
    ):
        assert f'"{key}"' in src


def test_freeze_spatial_keep_lora_flags_and_dry_run(tmp_path: Path):
    trainer = _load_trainer()
    save_dir = tmp_path / "ckpts"
    trainer.run_ddp_training(
        epochs=1,
        batch_size=1,
        learning_rate=3e-4,
        save_dir=str(save_dir),
        dry_run=True,
        dataset_source="synthetic",
        model_backend="gui_actor_3b",
        enable_action_context_fusion=True,
        detach_action_from_backbone=True,
        freeze_spatial_keep_lora=True,
        guard_score_mode="balanced_wilson",
        exclude_mouse_move_spatial_loss=True,
    )
    ckpt = save_dir / "gui_actor_step6_2_best.pt"
    assert ckpt.is_file()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert payload["freeze_spatial_keep_lora"] is True
    assert payload["exclude_mouse_move_spatial_loss"] is True
    assert payload["guard_score_mode"] == "balanced_wilson"
    assert payload["pointer_frozen"] is False
    assert payload["subpixel_offset_weights_loaded"] is False
    assert not any(k.startswith("subpixel_offset_head.") for k in payload["model_state_dict"])


def test_freeze_spatial_prefix_freezes_lora_pointer_subpixel_temporal():
    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.multi_patch_pointer_head = nn.Linear(4, 4)
            self.backbone.lora_a = nn.Linear(4, 2)
            self.subpixel_offset_head = nn.Linear(4, 2)
            self.temporal_residual_head = nn.Linear(4, 4)
            self.query_proj = nn.Linear(4, 4)
            self.action_heads = nn.Linear(4, 10)
            self.action_context_fusion = nn.Linear(4, 4)

    # Mirror the exact prefix rule from train_vla_gui_actor.py
    model = FakeModel()
    frozen_spatial_prefixes = (
        "backbone.multi_patch_pointer_head.",
        "subpixel_offset_head.",
        "temporal_residual_head.",
    )
    for name, p in model.named_parameters():
        if ".lora_" in name or name.startswith(frozen_spatial_prefixes):
            p.requires_grad = False
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert any("multi_patch_pointer_head" in n for n in frozen)
    assert any("lora_a" in n for n in frozen)
    assert any("subpixel_offset_head" in n for n in frozen)
    assert any("temporal_residual_head" in n for n in frozen)
    assert any("action_heads" in n for n in trainable)
    assert any("query_proj" in n for n in trainable)
    assert any("action_context_fusion" in n for n in trainable)


def test_step4_temporal_residual_decay_and_normalize_masked_loss_wiring(tmp_path) -> None:
    import pytest
    import torch
    from kaggle.run_step4_windows_stage2 import build_step4_training_options
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    # Default off / 1.0 preserves existing behavior.
    cfg_def, opts_def = build_step4_training_options({})
    assert cfg_def["temporal_residual_decay"] == 1.0
    assert cfg_def["normalize_masked_loss"] is False
    assert "--temporal-residual-decay" not in opts_def
    assert "--normalize-masked-loss" not in opts_def

    # Opt-in values pass through cleanly.
    cfg_on, opts_on = build_step4_training_options({
        "AVCS_STEP4_TEMPORAL_RESIDUAL_DECAY": "0.6",
        "AVCS_STEP4_NORMALIZE_MASKED_LOSS": "1",
    })
    assert cfg_on["temporal_residual_decay"] == 0.6
    assert cfg_on["normalize_masked_loss"] is True
    assert "--temporal-residual-decay" in opts_on and "0.6" in opts_on
    assert "--normalize-masked-loss" in opts_on

    # Invalid decay fails closed.
    with pytest.raises(ValueError, match="TEMPORAL_RESIDUAL_DECAY"):
        build_step4_training_options({"AVCS_STEP4_TEMPORAL_RESIDUAL_DECAY": "0.0"})

    # FastVLAInferenceEngine restores temporal_residual_decay from checkpoint
    # and rejects openvino_3b parity mismatch.
    m = MSGUIActorSinglePassVLA(
        dry_run=True, query_dim=64, backbone_hidden_dim=128,
        enable_rolling_kv=True, temporal_residual_decay=0.6,
    )
    ckpt = tmp_path / "res_decay.pt"
    torch.save({
        "model_backend": "gui_actor_3b",
        "rolling_kv_enabled": True,
        "temporal_residual_decay": 0.6,
        "model_state_dict": m.state_dict(),
    }, ckpt)
    eng = FastVLAInferenceEngine.from_checkpoint(str(ckpt), dry_run=True, device="cpu")
    assert eng.model.temporal_residual_decay == pytest.approx(0.6)
    with pytest.raises(ValueError, match="gui_actor_3b backend"):
        FastVLAInferenceEngine.from_checkpoint(
            str(ckpt), model_backend="openvino_3b", openvino_dir=str(tmp_path), dry_run=True, device="cpu",
        )
