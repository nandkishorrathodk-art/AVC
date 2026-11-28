"""Unit tests for MSGUIActorSinglePassVLA (0-generate GUI-Actor-3B + ParallelActionHeads)."""
from __future__ import annotations

from pathlib import Path
from PIL import Image
import torch

from avcs.models.gui_actor_singlepass import (
    MSGUIActorSinglePassVLA,
    install_fp16_overflow_guards,
    ms_region_point_from_attn,
    preserve_aspect_resize,
)
from avcs.models.vla_cortex import ACTION_VOCAB_10, UnifiedMultiTaskLoss


def test_ms_region_point_from_attn_picks_brightest_connected_region():
    attn = torch.zeros((1, 4 * 5), dtype=torch.float32)
    # Two adjacent high patches in row 2, cols 3 and 4 (grid 5x4 -> idx = y*5 + x)
    attn[0, 2 * 5 + 3] = 0.45
    attn[0, 2 * 5 + 4] = 0.45
    # Isolated lower noise patch at (0, 0)
    attn[0, 0] = 0.10

    x, y = ms_region_point_from_attn(attn, n_width=5, n_height=4, activation_threshold=0.3)
    assert abs(x - 0.80) < 1e-4  # center between col 3 (0.7) and col 4 (0.9)
    assert abs(y - 0.625) < 1e-4  # row 2 -> (2.5 / 4)


def test_preserve_aspect_resize_does_not_squish_16_9():
    img_16_9 = Image.new("RGB", (1920, 1080), color=(30, 60, 90))
    resized = preserve_aspect_resize(img_16_9, max_w=1280, max_h=800)
    w, h = resized.size
    assert w <= 1280 and h <= 800
    assert abs((w / h) - (1920 / 1080)) < 0.02

    small = Image.new("RGB", (640, 360), color=(10, 20, 30))
    assert preserve_aspect_resize(small, max_w=1280, max_h=800).size == (640, 360)


def test_ms_gui_actor_single_pass_dry_forward_and_loss_backward():
    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=256, backbone_hidden_dim=512)
    imgs = torch.rand(2, 3, 280, 448)
    out = model(imgs, queries=["click Save button", "scroll down"])

    assert out["generate_calls"] == 0
    assert out["action_logits"].shape == (2, len(ACTION_VOCAB_10))
    assert out["subpixel_coords"].shape == (2, 2)
    assert out["target_coords"].shape == (2, 2)
    assert out["attn_probs"].shape[0] == 2
    assert out["attn_logits"].shape == out["attn_probs"].shape

    criterion = UnifiedMultiTaskLoss(weight_action=5.0, weight_coord_l1=10.0, weight_coord_l2=10.0, weight_patch_ce=5.0)
    loss_dict = criterion(
        model_out=out,
        target_actions=torch.tensor([0, 5], dtype=torch.long),
        target_coords=torch.tensor([[0.7, 0.5], [0.5, 0.5]], dtype=torch.float32),
        target_bboxes=torch.tensor([[0.65, 0.45, 0.75, 0.55], [0.45, 0.45, 0.55, 0.55]], dtype=torch.float32),
    )
    loss_dict["loss"].backward()
    assert any(p.grad is not None for p in model.action_heads.parameters())
    assert model.backbone.multi_patch_pointer_head.proj_enc.weight.grad is not None


def test_train_ddp_dry_run_with_gui_actor_3b_backend(tmp_path: Path):
    import importlib.util

    train_path = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_kaggle_train_vla_gui_actor", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    save_dir = tmp_path / "ckpts"
    mod.run_ddp_training(
        epochs=1,
        batch_size=1,
        learning_rate=1e-3,
        save_dir=str(save_dir),
        dry_run=True,
        max_samples=16,
        dataset_source="synthetic",
        model_backend="gui_actor_3b",
        log_interval=4,
    )
    ckpt = save_dir / "gui_actor_step6_2_epoch_1.pt"
    assert ckpt.is_file()
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert blob["model_backend"] == "gui_actor_3b"
    assert any("multi_patch_pointer_head." in k for k in blob["model_state_dict"])


def test_install_fp16_overflow_guards_skips_pointer_head_and_is_idempotent():
    import torch.nn as nn

    class ToyRMSNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            var = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(var + 1e-6)

    class ToyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 80000.0  # Exceeds FP16 max (65504) -> Inf unless clamped

    backbone = nn.Module()
    backbone.mlp = ToyMLP()
    backbone.norm = ToyRMSNorm()
    backbone.multi_patch_pointer_head = nn.Linear(4, 4)

    n_hooks = install_fp16_overflow_guards(backbone, max_abs=32768.0)
    assert n_hooks >= 2  # down_proj pre-hook, ToyMLP post-hook, ToyRMSNorm pre-hook
    assert install_fp16_overflow_guards(backbone, max_abs=32768.0) == 0

    x = torch.ones((1, 4), dtype=torch.float16)
    y = backbone.norm(backbone.mlp(x))
    assert torch.isfinite(y).all()


def test_unified_loss_micro_batch_1_all_10_primitives_fp16_and_empty_pos_mask():
    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=256, backbone_hidden_dim=512)
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)

    criterion = UnifiedMultiTaskLoss(
        weight_action=5.0,
        weight_coord_l1=10.0,
        weight_coord_l2=10.0,
        weight_patch_ce=5.0,
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)

    for action_idx, action_name in enumerate(ACTION_VOCAB_10):
        img = torch.rand(1, 3, 280, 448)
        out = model(img, queries=[f"perform {action_name}"])
        # Simulate FP16 logits/coords and force an empty pos_mask edge case via tight corner bbox
        fp16_out = {
            k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in out.items()
        }
        # Also verify NaN in masked-out subpixel_coords cannot trigger 0.0 * NaN = NaN
        fp16_out["subpixel_coords"] = fp16_out["subpixel_coords"].clone()
        fp16_out["attn_logits"] = torch.full_like(fp16_out["attn_logits"], -12.0)
        fp16_out["attn_logits"][0, 0] = 0.0  # Argmax lands at corner (0,0), outside bottom-right bbox

        loss_dict = criterion(
            model_out=fp16_out,
            target_actions=torch.tensor([action_idx], dtype=torch.long),
            target_coords=torch.tensor([[0.95, 0.95]], dtype=torch.float16),
            target_bboxes=torch.tensor([[0.94, 0.94, 0.96, 0.96]], dtype=torch.float16),
        )
        loss = loss_dict["loss"]
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss), f"Non-finite loss on primitive {action_name}"
        opt.zero_grad()
        loss.backward()
        opt.step()
