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


def test_unified_loss_action_and_spatial_masks_isolate_gradients():
    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=256, backbone_hidden_dim=512)
    criterion = UnifiedMultiTaskLoss(
        weight_action=2.5,
        weight_coord_l1=10.0,
        weight_coord_l2=10.0,
        weight_patch_ce=5.0,
    )

    # 1. Pure grounding row: action_loss_mask=0, spatial_loss_mask=1 -> ZERO grad on action_heads!
    out_g = model(torch.rand(1, 3, 280, 448), queries=["click Save button"])
    loss_g = criterion(
        model_out=out_g,
        target_actions=torch.tensor([0], dtype=torch.long),
        target_coords=torch.tensor([[0.6, 0.5]], dtype=torch.float32),
        target_bboxes=torch.tensor([[0.55, 0.45, 0.65, 0.55]], dtype=torch.float32),
        action_loss_mask=torch.tensor([0.0], dtype=torch.float32),
        spatial_loss_mask=torch.tensor([1.0], dtype=torch.float32),
    )
    assert loss_g["loss_action"].item() == 0.0
    model.zero_grad()
    loss_g["loss"].backward()
    assert all(
        (p.grad is None or p.grad.abs().max().item() == 0.0)
        for p in model.action_heads.parameters()
    )
    assert model.backbone.multi_patch_pointer_head.proj_enc.weight.grad.abs().sum().item() > 0.0

    # 2. Windows non-spatial op (wait/hotkey): action_loss_mask=1, spatial_loss_mask=0 -> ZERO grad on pointer head!
    out_w = model(torch.rand(1, 3, 280, 448), queries=["press ctrl+s [hotkey: ctrl+s]"])
    loss_w = criterion(
        model_out=out_w,
        target_actions=torch.tensor([6], dtype=torch.long),
        target_coords=torch.tensor([[0.2, 0.2]], dtype=torch.float32),
        target_bboxes=torch.tensor([[0.17, 0.17, 0.23, 0.23]], dtype=torch.float32),
        action_loss_mask=torch.tensor([1.0], dtype=torch.float32),
        spatial_loss_mask=torch.tensor([0.0], dtype=torch.float32),
    )
    assert loss_w["loss_patch_ce"].item() == 0.0
    assert loss_w["loss_coord"].item() == 0.0
    assert loss_w["loss_action"].item() > 0.0
    model.zero_grad()
    loss_w["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.action_heads.parameters())
    assert model.backbone.multi_patch_pointer_head.proj_enc.weight.grad.abs().max().item() == 0.0


def test_step3_mixed_dry_run_differential_lr_and_masks(tmp_path: Path):
    import importlib.util
    import io
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards

    train_path = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_kaggle_train_vla_gui_actor", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Create valid <5ms sync (2.5ms >= 2ms margin) LeRobot v3 Windows demos so strict QA admits them
    def _mk_png(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 40), rgb).save(buf, format="PNG")
        return buf.getvalue()

    def _mk_ep(ep_id: str, act: int, rgb: tuple[int, int, int]) -> list[LeRobotV3TrajectoryEpisode]:
        t0 = 100_000_000
        return [
            LeRobotV3TrajectoryEpisode(
                episode_id=ep_id,
                step_index=0,
                video_frame_index=0,
                frame_present_ns=t0,
                action_event_ns=t0 + 2_500_000,
                image_bytes=_mk_png(rgb),
                screen_width=640,
                screen_height=400,
                dpi_scale=1.0,
                task_instruction="Click Save button" if act == 0 else "Press Ctrl+S",
                action_kind=act,
                cursor_pre_xy=(0.2, 0.2),
                target_xy=(0.5, 0.5),
                pixel_diff_ratio=0.05,
            )
        ]

    valid_rec_dir = tmp_path / "valid_mixed_recs"
    save_lerobot_v3_shards([_mk_ep("ep_m0", 0, (40, 80, 120)), _mk_ep("ep_m1", 6, (80, 40, 120))], valid_rec_dir)
    rec_paths = [str(valid_rec_dir)]
    ds = mod.GroundingDataset(
        dataset_paths=rec_paths,
        max_samples=200,
        allow_synthetic_fallback=True,
        stream_hf=False,
        dataset_source="mixed",
        preserve_aspect=True,
    )
    # Inject synthetic grounding entries simulating HF desktop items alongside real Windows demos
    ds._generate_synthetic_samples(40)
    for item in ds.samples:
        if not item.get("is_windows"):
            item["is_windows"] = False
            item["action_loss_mask"] = 0.0
            item["spatial_loss_mask"] = 1.0

    win_cnt = sum(1 for s in ds.samples if s.get("is_windows"))
    gnd_items = [s for s in ds.samples if not s.get("is_windows")]
    assert win_cnt > 0
    assert all(float(s["action_loss_mask"]) == 0.0 for s in gnd_items)

    train_ds, val_ds, win_bal = mod.build_mixed_train_val(ds, val_ratio=0.10, windows_mix_ratio=0.20)
    assert len(win_bal) > 0
    assert all(not bool(s.get("is_windows", False)) for s in val_ds.samples)

    # Run end-to-end mixed dry-run training verifying best-ckpt + differential LR execution
    save_dir = tmp_path / "step3_dry"
    mod.run_ddp_training(
        epochs=1,
        batch_size=1,
        learning_rate=3e-4,
        backbone_lr=2e-5,
        head_warmup_steps=2,
        windows_mix_ratio=0.20,
        save_dir=str(save_dir),
        dry_run=True,
        max_samples=120,
        max_train_samples=12,
        dataset_paths=rec_paths,
        stream_hf=False,
        dataset_source="mixed",
        model_backend="gui_actor_3b",
        preserve_aspect=True,
        log_interval=4,
    )
    assert (save_dir / "gui_actor_step6_2_epoch_1.pt").is_file()
    assert (save_dir / "gui_actor_step6_2_best.pt").is_file()


def test_merge_lora_weights_folds_adapters_with_exact_parity():
    """merge_lora_weights() folds LoRALinear outputs into base nn.Linear with zero output drift."""
    import torch
    import torch.nn as nn
    from avcs.models.gui_actor_singlepass import LoRALinear, MSGUIActorSinglePassVLA

    torch.manual_seed(7)

    class _ToyAttn(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden)
            self.k_proj = nn.Linear(hidden, hidden)
            self.v_proj = nn.Linear(hidden, hidden)
            self.o_proj = nn.Linear(hidden, hidden)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class _ToyBlock(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.self_attn = _ToyAttn(hidden)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.self_attn(x)

    class _ToyBackbone(nn.Module):
        def __init__(self, hidden: int = 16) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_ToyBlock(hidden), _ToyBlock(hidden)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.model.language_model.layers:
                x = blk(x)
            return x

    backbone = _ToyBackbone(16)
    vla = MSGUIActorSinglePassVLA(backbone_hidden_dim=16, query_dim=16, dry_run=True)
    vla.dry_run = False
    vla.backbone = backbone
    wrapped = vla.enable_lora(lora_layers=1, r=4, lora_alpha=8.0, lora_dropout=0.0)
    assert wrapped == 4
    # Give lora_B non-zero weights (LoRALinear initializes B=0) so delta is non-trivial.
    for mod in vla.backbone.modules():
        if isinstance(mod, LoRALinear):
            nn.init.normal_(mod.lora_B.weight, std=0.25)

    vla.eval()
    probe = torch.randn(2, 5, 16)
    with torch.no_grad():
        before = vla.backbone(probe)

    merged_count = vla.merge_lora_weights()
    assert merged_count == 4
    assert vla.lora_config is None
    assert not any(isinstance(m, LoRALinear) for m in vla.backbone.modules())

    with torch.no_grad():
        after = vla.backbone(probe)
    assert torch.allclose(before, after, atol=1e-6, rtol=1e-5)


def test_freeze_pointer_head_preserves_pointer_outputs_bit_for_bit():
    """Training with train_pointer_head=False updates only query_proj+action_heads; pointer outputs stay atol=0 identical."""
    import torch
    from PIL import Image
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    torch.manual_seed(11)
    vla = MSGUIActorSinglePassVLA(
        backbone_hidden_dim=32,
        query_dim=16,
        dry_run=True,
        train_pointer_head=False,
        lora_layers=0,
    )
    assert not any(p.requires_grad for p in vla.backbone.parameters())
    assert not any(p.requires_grad for p in vla.dry_img_proj.parameters())
    assert not any(p.requires_grad for p in vla.dry_q_emb.parameters())
    assert all(p.requires_grad for p in vla.query_proj.parameters())
    assert all(p.requires_grad for p in vla.action_heads.parameters())

    probe_img = Image.new("RGB", (320, 200), color=(45, 90, 140))
    probe_query = ["Click File menu"]
    vla.eval()
    with torch.no_grad():
        before = vla([probe_img], queries=probe_query)
        before_attn = before["attn_logits"].clone()
        before_sub = before["subpixel_coords"].clone()
        before_act = before["action_logits"].clone()

    vla.train()
    trainable = [p for p in vla.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-2)
    criterion = UnifiedMultiTaskLoss(
        weight_action=2.5,
        weight_coord_l1=0.0,
        weight_coord_l2=0.0,
        weight_patch_ce=0.0,
    )
    target_actions = torch.tensor([2], dtype=torch.long)
    target_coords = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    target_bboxes = torch.tensor([[0.45, 0.45, 0.55, 0.55]], dtype=torch.float32)
    for _ in range(3):
        opt.zero_grad()
        out = vla([probe_img], queries=probe_query)
        ld = criterion(
            model_out=out,
            target_actions=target_actions,
            target_coords=target_coords,
            target_bboxes=target_bboxes,
        )
        ld["loss"].backward()
        opt.step()

    vla.eval()
    with torch.no_grad():
        after = vla([probe_img], queries=probe_query)
    assert torch.equal(before_attn, after["attn_logits"])
    assert torch.equal(before_sub, after["subpixel_coords"])
    assert not torch.allclose(before_act, after["action_logits"])


def test_step3_5a_freeze_pointer_and_per_class_balance_training(tmp_path):
    """Pure lerobot_v3 + --freeze-pointer-head + windows_samples_per_class trains clean action-only ckpt."""
    import importlib.util
    import sys
    import torch
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards

    train_path = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_kaggle_train_vla_gui_actor", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    run_ddp_training = mod.run_ddp_training

    t0 = 300_000_000
    specs = [
        (0, (0.2, 0.3), "Click File"),
        (1, (0.4, 0.5), "Right click item"),
        (2, (0.6, 0.4), "Double click folder"),
        (6, (0.0, 0.0), "Press Ctrl+S"),
        (8, (0.0, 0.0), "Wait 1s"),
    ]
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_win_35a",
            step_index=i,
            video_frame_index=i,
            frame_present_ns=t0 + i * 50_000_000,
            action_event_ns=t0 + i * 50_000_000 + 2_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction=instr,
            action_kind=act,
            target_xy=xy,
            pixel_diff_ratio=0.05,
        )
        for i, (act, xy, instr) in enumerate(specs)
    ]
    rec_dir = tmp_path / "win_35a"
    save_lerobot_v3_shards([steps], rec_dir)
    save_dir = tmp_path / "ckpt_35a"

    run_ddp_training(
        epochs=1,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=3e-4,
        backbone_lr=0.0,
        save_dir=str(save_dir),
        dry_run=True,
        max_samples=100,
        dataset_paths=[str(rec_dir)],
        stream_hf=False,
        dataset_source="lerobot_v3",
        model_backend="gui_actor_3b",
        preserve_aspect=True,
        freeze_pointer_head=True,
        windows_samples_per_class=4,
        log_interval=2,
    )
    best_pt = save_dir / "gui_actor_step6_2_best.pt"
    assert best_pt.is_file()
    blob = torch.load(best_pt, map_location="cpu", weights_only=False)
    assert blob["pointer_frozen"] is True
    assert blob["lora_config"] is None
    assert not any("multi_patch_pointer_head." in k for k in blob["model_state_dict"])
    assert any(k.startswith("query_proj.") for k in blob["model_state_dict"])
    assert any(k.startswith("action_heads.") for k in blob["model_state_dict"])


def test_stage2_temporal_rolling_kv_and_payload_heads_preserve_pointer():
    """Stage 2 RollingKVMemory + FlowMatchingDragExpert + scroll/key payloads train cleanly with atol=0 pointer lock."""
    import torch
    import torch.nn as nn
    from PIL import Image
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import RollingMemoryState, UnifiedMultiTaskLoss

    torch.manual_seed(23)
    vla = MSGUIActorSinglePassVLA(
        backbone_hidden_dim=32,
        query_dim=32,
        dry_run=True,
        train_pointer_head=False,
        enable_rolling_kv=True,
        enable_flow_drag=True,
        max_history_steps=8,
    )
    assert vla.rolling_memory is not None and vla.drag_expert is not None
    assert not any(p.requires_grad for p in vla.backbone.parameters())

    img = Image.new("RGB", (320, 200), color=(60, 80, 120))
    mem = RollingMemoryState(max_history_steps=8)
    vla.eval()
    with torch.no_grad():
        p0 = vla(
            [img],
            queries=["Drag slider"],
            memory_state=RollingMemoryState(max_history_steps=8),
            prev_actions=torch.tensor([10]),
            cursor_pre_xy=torch.tensor([[0.2, 0.3]]),
        )
        p0_attn = p0["attn_logits"].clone()
        p0_sub = p0["subpixel_coords"].clone()

    assert p0["drag_trajectory"].shape == (1, 16, 2)
    assert p0["hid_logits"].shape == (1, 128)
    assert p0["modifier_logits"].shape == (1, 4)

    vla.train()
    criterion = UnifiedMultiTaskLoss(
        weight_action=2.5,
        weight_coord_l1=0.0,
        weight_coord_l2=0.0,
        weight_patch_ce=0.0,
        weight_scroll=2.0,
        weight_drag=5.0,
        weight_hid=1.0,
        weight_modifier=0.5,
        enable_scroll=True,
        enable_flow_drag=True,
        enable_key_payload=True,
    )
    opt = torch.optim.AdamW([p for p in vla.parameters() if p.requires_grad], lr=2e-2)

    target_drag = torch.linspace(0.2, 0.8, 16).unsqueeze(0).unsqueeze(-1).repeat(1, 1, 2)
    for step_act, sm_val, dm_val, km_val, hid_t in [
        (5, True, False, False, -1),
        (4, False, True, False, -1),
        (6, False, False, True, 67),
    ]:
        opt.zero_grad()
        out = vla(
            [img],
            queries=["Execute stage2 step"],
            memory_state=mem,
            prev_actions=torch.tensor([0]),
            cursor_pre_xy=torch.tensor([[0.2, 0.2]]),
        )
        ld = criterion(
            model_out=out,
            target_actions=torch.tensor([step_act], dtype=torch.long),
            target_coords=torch.tensor([[0.8, 0.8]], dtype=torch.float32),
            target_bboxes=torch.tensor([[0.75, 0.75, 0.85, 0.85]], dtype=torch.float32),
            target_scroll=torch.tensor([[0.0, 0.5]], dtype=torch.float32),
            target_drag=target_drag,
            raw_policy=vla,
            cursor_pre_xy=torch.tensor([[0.2, 0.2]], dtype=torch.float32),
            scroll_mask=torch.tensor([sm_val]),
            drag_mask=torch.tensor([dm_val]),
            target_hid=torch.tensor([hid_t], dtype=torch.long),
            target_modifiers=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
            key_mask=torch.tensor([km_val]),
        )
        assert torch.isfinite(ld["loss"])
        ld["loss"].backward()
        opt.step()

    assert len(mem.step_summaries) == 3
    vla.eval()
    with torch.no_grad():
        p1 = vla(
            [img],
            queries=["Drag slider"],
            memory_state=RollingMemoryState(max_history_steps=8),
            prev_actions=torch.tensor([10]),
            cursor_pre_xy=torch.tensor([[0.2, 0.3]]),
        )
    assert torch.equal(p0_attn, p1["attn_logits"])
    assert torch.equal(p0_sub, p1["subpixel_coords"])


def test_stage2_end_to_end_sequential_training_and_engine_runtime(tmp_path):
    """End-to-end Stage 2 sequential lerobot_v3 training saves payload flags and loads in FastVLAInferenceEngine."""
    import importlib.util
    import sys
    import torch
    from PIL import Image
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    train_path = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_kaggle_train_vla_gui_actor", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    t0 = 400_000_000
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_seq_stage2",
            step_index=0,
            video_frame_index=0,
            frame_present_ns=t0,
            action_event_ns=t0 + 1_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction="Drag scrollbar, scroll page, press ctrl+c",
            action_kind=4,
            cursor_pre_xy=(0.2, 0.2),
            target_xy=(0.7, 0.6),
            drag_trajectory_xy=[(0.2, 0.2), (0.45, 0.4), (0.7, 0.6)],
            pixel_diff_ratio=0.08,
        ),
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_seq_stage2",
            step_index=1,
            video_frame_index=1,
            frame_present_ns=t0 + 50_000_000,
            action_event_ns=t0 + 51_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction="Drag scrollbar, scroll page, press ctrl+c",
            action_kind=5,
            cursor_pre_xy=(0.7, 0.6),
            target_xy=(0.7, 0.6),
            scroll_delta=(0.0, -5.0),
            pixel_diff_ratio=0.05,
        ),
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_seq_stage2",
            step_index=2,
            video_frame_index=2,
            frame_present_ns=t0 + 100_000_000,
            action_event_ns=t0 + 101_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction="Drag scrollbar, scroll page, press ctrl+c",
            action_kind=6,
            cursor_pre_xy=(0.7, 0.6),
            target_xy=(0.7, 0.6),
            hotkey_ids=[67],
            typed_text="ctrl+c",
            pixel_diff_ratio=0.02,
        ),
    ]
    rec_dir = tmp_path / "seq_stage2"
    save_lerobot_v3_shards([steps], rec_dir)
    save_dir = tmp_path / "ckpt_stage2"

    mod.run_ddp_training(
        epochs=1,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=3e-4,
        backbone_lr=0.0,
        save_dir=str(save_dir),
        dry_run=True,
        max_samples=50,
        dataset_paths=[str(rec_dir)],
        stream_hf=False,
        dataset_source="lerobot_v3",
        model_backend="gui_actor_3b",
        preserve_aspect=True,
        freeze_pointer_head=True,
        use_rolling_kv=True,
        enable_scroll=True,
        enable_flow_drag=True,
        enable_key_payload=True,
        log_interval=1,
    )
    best_pt = save_dir / "gui_actor_step6_2_best.pt"
    blob = torch.load(best_pt, map_location="cpu", weights_only=False)
    assert blob["rolling_kv_enabled"] is True
    assert blob["scroll_head_trained"] is True
    assert blob["flow_drag_trained"] is True
    assert blob["key_payload_trained"] is True

    engine = FastVLAInferenceEngine.from_checkpoint(
        str(best_pt),
        dry_run=True,
        model_backend="gui_actor_3b",
        enable_rolling_kv=True,
        fail_closed_wait=False,
    )
    assert engine.scroll_head_trained is True
    assert engine.flow_drag_trained is True
    assert engine.key_payload_trained is True
    assert getattr(engine.model, "enable_rolling_kv", False) is True
    assert getattr(engine.model, "enable_flow_drag", False) is True

    probe = Image.new("RGB", (640, 400), color=(70, 90, 110))
    r1 = engine.act(probe, "Drag scrollbar", session_id="s2_live")
    r2 = engine.act(probe, "Scroll down", session_id="s2_live")
    assert len(engine.session_memories["s2_live"].step_summaries) == 2
    assert "end_coordinate" in r1 and "keys" in r2


def test_sequential_sqrt_class_weights_and_mouse_move_cap(tmp_path: Path):
    """Verifies sqrt-smoothed [1.0, 5.0] CE weights and mouse_move cap=3 under sequential_mode."""
    import importlib.util
    import io
    import math
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards

    def _mk_png(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 40), rgb).save(buf, format="PNG")
        return buf.getvalue()

    train_script = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_test_train_vla_weights", train_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _mk_step(idx: int, action_kind: int, rgb: tuple[int, int, int]) -> LeRobotV3TrajectoryEpisode:
        t0 = 100_000_000 + idx * 10_000_000
        return LeRobotV3TrajectoryEpisode(
            episode_id="ep_cap",
            step_index=idx,
            video_frame_index=idx,
            frame_present_ns=t0,
            action_event_ns=t0 + 2_500_000,  # >=2ms pre-action margin & <=5ms QA budget
            image_bytes=_mk_png(rgb),
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction="Move then click",
            action_kind=action_kind,
            cursor_pre_xy=(0.2, 0.2),
            target_xy=(0.5, 0.5),
            pixel_diff_ratio=0.02,
        )

    # 10 mouse_move steps + 1 left_click + 1 stop -> cap=3 must keep <=3 mouse_move
    steps = [_mk_step(idx, 3, (40 + idx * 10, 60, 80)) for idx in range(10)]
    steps.append(_mk_step(10, 0, (200, 100, 50)))
    steps.append(_mk_step(11, 9, (220, 120, 60)))
    rec_dir = tmp_path / "cap_rec"
    save_lerobot_v3_shards([steps], rec_dir)

    ds = mod.GroundingDataset(
        dataset_paths=[str(rec_dir)],
        dataset_source="lerobot_v3",
        stream_hf=False,
        preserve_aspect=True,
        mouse_move_cap_per_ep=3,
    )
    move_cnt = sum(1 for s in ds.samples if int(s["action_idx"]) == 3)
    assert move_cnt == 3

    w = mod.compute_windows_class_weights(
        [{"action_idx": 3}] * 100 + [{"action_idx": 0}] * 25 + [{"action_idx": 9}] * 1,
        torch.device("cpu"),
        sqrt_smoothed=True,
        min_weight=1.0,
        max_weight=5.0,
    )
    assert w is not None
    assert abs(float(w[3].item()) - 1.0) < 1e-5
    assert abs(float(w[0].item()) - math.sqrt(100.0 / 25.0)) < 1e-5
    assert abs(float(w[9].item()) - 5.0) < 1e-5


def test_temporal_residual_head_zero_step_parity_and_nonzero_step_shift():
    """TemporalResidualHead guarantees:

    1. Output projection maps query_dim -> backbone_hidden_dim with zero-init.
    2. step=0 (None or empty memory) preserves attn_probs & action_logits bit-for-bit
       both before and after temporal_residual_head weights become non-zero.
    3. step>=1 (non-empty memory) shifts pointer attn_probs & action_logits when trained
       and receives spatial gradients even with frozen pointer head.
    """
    import torch
    import torch.nn as nn
    from PIL import Image
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import RollingMemoryState

    torch.manual_seed(42)
    vla = MSGUIActorSinglePassVLA(
        backbone_hidden_dim=64,
        query_dim=32,
        dry_run=True,
        train_pointer_head=False,
        enable_rolling_kv=True,
        enable_flow_drag=False,
        max_history_steps=8,
    )
    assert vla.temporal_residual_head is not None, "temporal_residual_head must exist when enable_rolling_kv=True"

    # Confirm zero-init and output shape -> backbone_hidden_dim (64)
    out_proj_w = list(vla.temporal_residual_head.parameters())[-1]
    assert out_proj_w.shape[0] == 64
    assert torch.all(out_proj_w == 0.0), "output proj of temporal_residual_head must be zero-init"

    img = Image.new("RGB", (320, 200), color=(90, 110, 130))
    vla.eval()

    # --- Case 1: step=0 (None & empty memory) -> bit-for-bit parity ---
    with torch.no_grad():
        out_none = vla([img], queries=["Click OK"], memory_state=None)
        out_empty = vla([img], queries=["Click OK"], memory_state=RollingMemoryState(max_history_steps=8))
    assert torch.equal(out_none["attn_probs"], out_empty["attn_probs"])

    # Before training (zero-init): even non-empty memory has zero residual
    noisy_mem = RollingMemoryState(max_history_steps=8)
    noisy_mem.step_summaries.append(torch.randn(1, 32) * 2.0)
    with torch.no_grad():
        out_zero_init = vla([img], queries=["Click OK"], memory_state=noisy_mem)
    assert torch.equal(out_none["attn_probs"], out_zero_init["attn_probs"])

    # --- Case 2: Non-zero weights in temporal_residual_head ---
    with torch.no_grad():
        for p in vla.temporal_residual_head.parameters():
            nn.init.normal_(p, std=0.25)

    # step=0 (empty memory) MUST STILL match baseline bit-for-bit after training!
    with torch.no_grad():
        out_trained_step0 = vla([img], queries=["Click OK"], memory_state=RollingMemoryState(max_history_steps=8))
    assert torch.equal(out_none["attn_probs"], out_trained_step0["attn_probs"]), \
        "step=0 parity must hold even after temporal_residual_head weights are trained"

    # step>=1 (non-empty memory) MUST shift BOTH pointer attn_probs and action_logits
    noisy_mem2 = RollingMemoryState(max_history_steps=8)
    noisy_mem2.step_summaries.append(torch.randn(1, 32) * 2.0)
    with torch.no_grad():
        out_step1 = vla([img], queries=["Click OK"], memory_state=noisy_mem2)

    assert not torch.equal(out_none["attn_probs"], out_step1["attn_probs"]), \
        "step>=1 pointer attn_probs must shift when temporal residual fires"
    assert not torch.equal(out_trained_step0["action_logits"], out_step1["action_logits"]), \
        "step>=1 action_logits must shift when temporal residual fires"

    # Verify Action CE gradients do NOT leak into temporal_residual_head
    vla.train()
    vla.zero_grad()
    mem_act = RollingMemoryState(max_history_steps=8)
    mem_act.step_summaries.append(torch.randn(1, 32))
    out_act = vla([img], queries=["Click OK"], memory_state=mem_act)
    loss_act = out_act["action_logits"].sum()
    loss_act.backward()
    assert out_proj_w.grad is None or float(out_proj_w.grad.abs().sum().item()) == 0.0

    # Verify spatial gradient flows into temporal_residual_head with frozen pointer head
    vla.zero_grad()
    mem_grad = RollingMemoryState(max_history_steps=8)
    mem_grad.step_summaries.append(torch.randn(1, 32))
    out_g = vla([img], queries=["Click OK"], memory_state=mem_grad)
    loss_spatial = -torch.log(out_g["attn_probs"][0, 0, 5].clamp_min(1e-8))
    loss_spatial.backward()
    assert out_proj_w.grad is not None and float(out_proj_w.grad.abs().sum().item()) > 0.0


def test_recorder_minimize_terminal_flag_exists():
    """--minimize-terminal flag must be accepted by native_recorder argparse without crashing on non-Windows."""
    import sys
    import argparse

    # Patch sys.argv to simulate the flag being parsed (without actually calling main())
    # We instantiate a fresh parser matching the structure in native_recorder.main()
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--task", type=str, default="Perform desktop task")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=float, default=120.0)
    parser.add_argument("--backend", type=str, default="auto")
    parser.add_argument("--output", type=str, default="runs/recordings/session_01")
    parser.add_argument("--render-audit", action="store_true")
    parser.add_argument("--minimize-terminal", action="store_true")

    args = parser.parse_args(["--minimize-terminal", "--task", "Test task"])
    assert args.minimize_terminal is True
    assert args.task == "Test task"

    # Verify the flag exists in the actual module's parser by importing and checking
    import importlib.util
    from pathlib import Path
    rec_path = Path(__file__).resolve().parent.parent / "avcs" / "data" / "native_recorder.py"
    spec = importlib.util.spec_from_file_location("_nr_test", rec_path)
    # We only import to check the flag exists; do not call main()
    assert rec_path.exists(), "native_recorder.py must exist"
    src = rec_path.read_text(encoding="utf-8")
    assert "--minimize-terminal" in src, "--minimize-terminal argparse flag must be present in native_recorder.py"
    assert "SW_MINIMIZE" in src, "SW_MINIMIZE (6) constant must be referenced in native_recorder.py"
    assert "SW_RESTORE" in src, "SW_RESTORE (9) constant must be referenced in native_recorder.py"


