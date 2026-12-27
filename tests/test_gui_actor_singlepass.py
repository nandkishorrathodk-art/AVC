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


def test_processor_indices_keep_first_pointer_variable_grids_and_overflow(monkeypatch):
    from types import SimpleNamespace
    from avcs.models import gui_actor_singlepass as module

    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=32, backbone_hidden_dim=32).eval()
    model.dry_run = False  # exercise production token indexing with a tiny tower
    model.subpixel_offset_weights_loaded = True
    model.backbone.config = SimpleNamespace(image_token_id=1, pointer_pad_token_id=2)
    ids = torch.tensor([[3, 1, 1, 2, 2, 4], [1, 1, 1, 1, 3, 4]])
    embeds = torch.randn(2, 6, 32)
    monkeypatch.setattr(module, "prepare_qwen25vl_inputs", lambda *a, **kw: {
        "input_ids": ids, "image_grid_thw": torch.tensor([[1, 2, 4], [1, 4, 4]]),
    })
    model.backbone.get_rope_index = lambda *a, **kw: (None, None)

    class Tower(torch.nn.Module):
        def embed_tokens(self, tokens):
            return embeds

        def forward(self, **kw):
            return SimpleNamespace(last_hidden_state=kw["inputs_embeds"] + 1)

    model.backbone.model = Tower()
    seen = []
    model.backbone.multi_patch_pointer_head.register_forward_pre_hook(lambda _, args: seen.append(args))
    images = [Image.new("RGB", (56, 56))] * 2
    out = model(images, queries=["first", "second"])
    assert not out["backbone_overflow"] and out["original_visual_token_count"] == 4
    torch.testing.assert_close(seen[0][0], embeds[0, 1:3])
    torch.testing.assert_close(seen[1][0], embeds[1, :4])
    torch.testing.assert_close(seen[0][1], embeds[0, 3:4] + 1)
    torch.testing.assert_close(seen[1][1], embeds[1, -1:] + 1)
    torch.testing.assert_close(out["patch_stride"], torch.tensor([[0.5, 1.], [0.5, 0.5]]))
    embeds[0, 3, 0] = float("nan")
    invalid = model(images, queries=["first", "second"])
    assert invalid["backbone_overflow"] and torch.isfinite(invalid["action_logits"]).all()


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
    assert out["subpixel_offsets"].shape == (out["attn_probs"].shape[0], out["attn_probs"].shape[-1], 2)
    assert out["patch_stride"].shape == (2, 2)

    criterion = UnifiedMultiTaskLoss(weight_action=5.0, weight_coord_l1=10.0, weight_coord_l2=10.0, weight_patch_ce=5.0)
    loss_dict = criterion(
        model_out=out,
        target_actions=torch.tensor([0, 5], dtype=torch.long),
        target_coords=torch.tensor([[0.7, 0.5], [0.5, 0.5]], dtype=torch.float32),
        target_bboxes=torch.tensor([[0.699, 0.499, 0.701, 0.501], [0.499, 0.499, 0.501, 0.501]], dtype=torch.float32),
    )
    loss_dict["loss"].backward()
    assert loss_dict["subpixel_local_supervision_frac"].item() == 1.0
    assert any(p.grad is not None for p in model.action_heads.parameters())
    assert model.subpixel_offset_head.proj[-1].weight.grad is not None
    assert model.subpixel_offset_head.proj[-1].weight.grad.abs().sum().item() > 0.0
    assert model.backbone.multi_patch_pointer_head.proj_enc.weight.grad is not None


def test_type_text_burst_runs_only_for_typing_rows_in_dry_and_batched_forward():
    decoder_calls = []

    def local_decoder(pointer_state, instruction):
        decoder_calls.append((pointer_state.clone(), instruction))
        return f"typed:{instruction}"

    model = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=32,
        backbone_hidden_dim=64,
        type_text_burst_decoder=local_decoder,
    )
    original_decode = model._decode_temporal_and_actions

    def choose_actions(*args, **kwargs):
        out = original_decode(*args, **kwargs)
        out["action_names"] = ["click", "type_text"]
        return out

    model._decode_temporal_and_actions = choose_actions
    out = model(
        torch.rand(2, 3, 64, 96),
        queries=["click Save", "enter project title"],
    )

    assert len(decoder_calls) == 1
    assert decoder_calls[0][1] == "enter project title"
    assert decoder_calls[0][0].dtype == torch.float32
    assert out["type_text_payloads"] == [None, "typed:enter project title"]
    assert out["type_text_statuses"] == ["not_requested", "ok"]
    assert out["type_text_payload"] is None  # scalar compatibility is first row
    assert out["type_text_decoder_calls"] == 1
    assert out["generate_calls"] == 0

    decoder_calls.clear()
    def choose_non_typing(*args, **kwargs):
        out = original_decode(*args, **kwargs)
        out["action_names"] = ["click"]
        return out

    model._decode_temporal_and_actions = choose_non_typing
    non_typing = model(torch.rand(1, 3, 64, 96), queries=["click Save"])
    assert decoder_calls == []
    assert non_typing["type_text_payload"] is None
    assert non_typing["type_text_status"] == "not_requested"
    assert non_typing["type_text_decoder_calls"] == 0
    assert non_typing["generate_calls"] == 0


def test_local_type_text_burst_uses_same_backbone_generator_only_when_selected():
    from types import SimpleNamespace
    import torch.nn as nn

    class Tokenizer:
        def __call__(self, _prompt, return_tensors="pt"):
            assert return_tensors == "pt"
            return {"input_ids": torch.tensor([[11, 12]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}

        def decode(self, tokens, skip_special_tokens=True):
            assert skip_special_tokens is True
            return "Quarterly plan"

    class LocalBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))
            self.generation_calls = 0

        def generate(self, input_ids, attention_mask, **kwargs):
            self.generation_calls += 1
            assert input_ids.device.type == "cpu"
            assert kwargs == {"max_new_tokens": 64, "do_sample": False, "use_cache": True}
            return torch.cat([input_ids, torch.tensor([[21, 22]])], dim=-1)

    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    model.backbone = LocalBackbone()
    model.processor = SimpleNamespace(tokenizer=Tokenizer())
    model.type_text_burst.decoder = model._decode_local_type_text_burst

    non_typing = model._attach_type_text_burst(
        {"action_names": ["click"]}, torch.zeros(1, 32), ["click Save"]
    )
    assert model.backbone.generation_calls == 0
    assert non_typing["type_text_payload"] is None

    typing = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, torch.zeros(1, 32), ['type the title "Quarterly plan"']
    )
    assert model.backbone.generation_calls == 1
    assert typing["type_text_payload"] == "Quarterly plan"
    assert typing["type_text_status"] == "ok"
    assert typing["type_text_decoder_calls"] == 1
    assert typing["generate_calls"] == 1


def test_type_text_burst_fails_closed_for_invalid_payloads_and_context():
    attempts = []

    def invalid_decoder(_context, instruction):
        attempts.append(instruction)
        return "  "

    model = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=16,
        backbone_hidden_dim=32,
        type_text_burst_decoder=invalid_decoder,
    )
    context = torch.zeros(2, 32)
    invalid = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, context, ["type \"hello\""]
    )
    assert invalid["type_text_payload"] is None
    assert invalid["type_text_status"] == "empty_output"
    assert invalid["type_text_decoder_calls"] == 1

    no_instruction = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, context, [""]
    )
    assert no_instruction["type_text_payload"] is None
    assert no_instruction["type_text_status"] == "invalid_instruction"
    assert no_instruction["type_text_decoder_calls"] == 0

    no_context = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, torch.zeros(0, 32), ["type \"hello\""]
    )
    assert no_context["type_text_payload"] is None
    assert no_context["type_text_status"] == "invalid_context"
    assert no_context["type_text_decoder_calls"] == 0
    assert attempts == ['type "hello"']


def test_type_text_burst_rejects_nonfinite_or_non_cpu_pointer_context():
    calls = []
    model = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=16,
        backbone_hidden_dim=32,
        type_text_burst_decoder=lambda context, instruction: calls.append((context, instruction)) or "ok",
    )
    for context in (torch.tensor([[float("nan"), 0.0]]), torch.empty((1, 0)), torch.empty((1, 2), device="meta")):
        result = model._attach_type_text_burst(
            {"action_names": ["type_text"]}, context, ['type "ok"']
        )
        assert result["type_text_payload"] is None
        assert result["type_text_status"] == "invalid_context"
        assert result["type_text_decoder_calls"] == 0
    assert calls == []


def test_local_type_text_burst_rejects_malformed_generation_prefix():
    from types import SimpleNamespace
    import torch.nn as nn

    class Tokenizer:
        def __call__(self, _prompt, return_tensors="pt"):
            return {"input_ids": torch.tensor([[11, 12]])}

        def decode(self, tokens, skip_special_tokens=True):
            return "hello"

    class MalformedBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def generate(self, input_ids, **_kwargs):
            # A generator must return the original prompt followed by new ids.
            return torch.tensor([[99, 12, 21]])

    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    model.backbone = MalformedBackbone()
    model.processor = SimpleNamespace(tokenizer=Tokenizer())
    model.type_text_burst.decoder = model._decode_local_type_text_burst

    result = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, torch.zeros(1, 32), ['type "hello"']
    )
    assert result["type_text_payload"] is None
    assert result["type_text_status"] == "decoder_error"
    assert result["type_text_decoder_calls"] == 1


def test_local_type_text_burst_fails_closed_without_literal_or_on_non_cpu():
    from types import SimpleNamespace
    import torch.nn as nn

    class Tokenizer:
        def __call__(self, _prompt, return_tensors="pt"):
            return {"input_ids": torch.tensor([[11, 12]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}

        def decode(self, _tokens, skip_special_tokens=True):
            return "unrequested text"

    class LocalBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))
            self.generation_calls = 0

        def generate(self, input_ids, attention_mask, **kwargs):
            self.generation_calls += 1
            return torch.cat([input_ids, torch.tensor([[21]])], dim=-1)

    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    model.backbone = LocalBackbone()
    model.processor = SimpleNamespace(tokenizer=Tokenizer())
    model.type_text_burst.decoder = model._decode_local_type_text_burst

    missing_literal = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, torch.zeros(1, 32), ["type the title from the screen"]
    )
    assert model.backbone.generation_calls == 0
    assert missing_literal["type_text_payload"] is None
    assert missing_literal["type_text_status"] == "empty_output"

    mismatched = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, torch.zeros(1, 32), ['type "safe literal"']
    )
    assert model.backbone.generation_calls == 1
    assert mismatched["type_text_payload"] is None
    assert mismatched["type_text_status"] == "empty_output"

    # The local decoder refuses a non-CPU backbone before invoking generation.
    model.backbone.to("meta")
    non_cpu = model._attach_type_text_burst(
        {"action_names": ["type_text"]}, torch.zeros(1, 32), ['type "safe literal"']
    )
    assert model.backbone.generation_calls == 1
    assert non_cpu["type_text_payload"] is None
    assert non_cpu["type_text_status"] == "decoder_error"


def test_local_type_text_literal_requires_explicit_typing_verb_and_full_short_literal():
    extract = MSGUIActorSinglePassVLA._explicit_type_text_literal
    assert extract('Please type "Quarterly plan" into the title field') == "Quarterly plan"
    assert extract("Enter 'O'Reilly'") is None  # unmatched delimiter is ambiguous
    assert extract('Open the folder named "Quarterly plan"') is None
    assert extract('Type "x" and then paste "y"') == "x"
    assert extract('type "' + ("x" * 257) + '"') is None
    assert extract('type "   "') is None
    assert extract(None) is None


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
    assert any(k.startswith("subpixel_offset_head.") for k in blob["model_state_dict"])


def test_checkpoint_loader_enables_local_offsets_only_when_weights_are_present(tmp_path: Path):
    import importlib.util

    train_path = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_offset_checkpoint_loader", train_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    trained = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    trained_state = trained.state_dict()
    trained_checkpoint = tmp_path / "with_local_offset.pt"
    torch.save({"model_state_dict": trained_state}, trained_checkpoint)
    restored = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    mod.load_checkpoint_into_model(restored, trained_checkpoint)
    assert restored.subpixel_offset_weights_loaded is True

    legacy_state = {key: value for key, value in trained_state.items() if not key.startswith("subpixel_offset_head.")}
    legacy_checkpoint = tmp_path / "legacy_no_local_offset.pt"
    torch.save({"model_state_dict": legacy_state}, legacy_checkpoint)
    legacy = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    mod.load_checkpoint_into_model(legacy, legacy_checkpoint)
    assert legacy.subpixel_offset_weights_loaded is False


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


def test_patch_local_offset_gets_teacher_forced_target_patch_supervision():
    criterion = UnifiedMultiTaskLoss(
        weight_action=0.0,
        weight_coord_l1=0.0,
        weight_coord_l2=0.0,
        weight_patch_ce=0.0,
        weight_subpixel_offset=1.0,
    )
    patch_coords = torch.tensor([[[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]])
    local_offsets = torch.zeros((1, 4, 2), requires_grad=True)
    target_xy = torch.tensor([[0.36, 0.34]])
    wrong_patch_xy = patch_coords[:, 3] + local_offsets[:, 3] * torch.tensor([0.5, 0.5])
    result = criterion(
        model_out={
            "action_logits": torch.zeros((1, len(ACTION_VOCAB_10)), requires_grad=True),
            "target_coords": patch_coords[:, 3],
            "subpixel_coords": wrong_patch_xy,
            "subpixel_offsets": local_offsets,
            "patch_stride": torch.tensor([[0.5, 0.5]]),
            "attn_logits": torch.tensor([[0.0, 0.0, 0.0, 5.0]]),
            "patch_coords": patch_coords,
        },
        target_actions=torch.tensor([0]),
        target_coords=target_xy,
        target_bboxes=torch.tensor([[0.35, 0.33, 0.37, 0.35]]),
        spatial_loss_mask=torch.tensor([True]),
    )
    assert result["subpixel_pos_frac"].item() == 0.0  # model argmax is the wrong patch
    assert result["subpixel_local_supervision_frac"].item() == 1.0
    assert result["loss_subpixel_offset"].item() > 0.0
    result["loss"].backward()
    assert local_offsets.grad is not None
    assert local_offsets.grad[0, 0].abs().sum().item() > 0.0  # nearest labeled patch learns
    assert local_offsets.grad[0, 3].abs().sum().item() == 0.0  # predicted wrong patch is not teacher target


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
    assert blob["windows_train_episode_ids"] == ["ep_win_35a"]
    assert blob["windows_val_episode_ids"] == []
    assert blob["windows_episode_split_disjoint"] is True
    assert not any("multi_patch_pointer_head." in k for k in blob["model_state_dict"])
    assert any(k.startswith("query_proj.") for k in blob["model_state_dict"])
    assert any(k.startswith("action_heads.") for k in blob["model_state_dict"])


def test_serving_skips_unused_decoders_and_keeps_exact_pointer_and_drag(monkeypatch):
    from unittest.mock import Mock
    import avcs.models.gui_actor_singlepass as singlepass

    model = singlepass.MSGUIActorSinglePassVLA(
        dry_run=True, backbone_hidden_dim=32, query_dim=32, enable_flow_drag=True,
    ).eval()
    model.subpixel_offset_weights_loaded = True
    image = Image.new("RGB", (128, 80), (20, 150, 210))
    region = Mock(side_effect=AssertionError("learned offset must bypass the CPU region decoder"))
    monkeypatch.setattr(singlepass, "ms_region_point_from_attn", region)
    integration = Mock(wraps=model.drag_expert.generate_trajectory)
    monkeypatch.setattr(model.drag_expert, "generate_trajectory", integration)
    with torch.no_grad():
        model.action_heads.action_head[-1].weight.zero_()
        bias = model.action_heads.action_head[-1].bias
        bias.zero_()
        bias[0] = 1.0
        diagnostic = model([image], queries=["click"])
        model.conditional_drag_inference = True
        click = model([image], queries=["click"])
        assert "drag_trajectory" not in click
        assert integration.call_count == 1
        for key in ("subpixel_coords", "target_coords", "attn_probs", "action_logits"):
            assert torch.equal(click[key], diagnostic[key])
        bias[4] = 2.0
        drag = model([image], queries=["click"])
        assert torch.equal(drag["drag_trajectory"], diagnostic["drag_trajectory"])
        assert integration.call_count == 2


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


def test_sequential_windows_split_holds_out_whole_episodes_without_losing_singleton_class():
    import importlib.util
    from types import SimpleNamespace

    train_script = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_test_train_episode_split", train_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    samples = []
    for ep_idx in range(5):
        actions = [0, 3, 7, 8, 9]
        if ep_idx == 0:
            actions.append(5)  # singleton primitive must remain in training
        for step_idx, action in enumerate(actions):
            samples.append({
                "episode_id": f"ep_{ep_idx}",
                "image_id": f"lerobot_v3:ep_{ep_idx}",
                "step_index": step_idx,
                "action_idx": action,
                "is_windows": True,
            })

    train_ds, val_ds, sampled_train = mod.build_mixed_train_val(
        SimpleNamespace(samples=samples),
        sequential_episodes=True,
        val_ratio=0.15,
        seed=42,
    )

    train_ids = {sample["episode_id"] for sample in train_ds.samples}
    val_ids = {sample["episode_id"] for sample in val_ds.samples}
    assert val_ids
    assert train_ids.isdisjoint(val_ids)
    assert {sample["episode_id"] for sample in sampled_train} == train_ids
    assert set(mod._windows_episode_ids(train_ds.samples)) == {episode_id.split("::rare_replay_", 1)[0] for episode_id in train_ids}
    assert mod._windows_episode_ids(val_ds.samples) == sorted(val_ids)
    assert any(sample["action_idx"] == 5 for sample in train_ds.samples)
    for split_samples in (train_ds.samples, val_ds.samples):
        current_id = None
        current_indices = []
        for sample in split_samples:
            if current_id is not None and current_id != sample["episode_id"]:
                assert current_indices == sorted(current_indices)
                current_indices = []
            current_id = sample["episode_id"]
            current_indices.append(sample["step_index"])
        assert current_indices == sorted(current_indices)
    for ep_id in val_ids:
        assert len([sample for sample in val_ds.samples if sample["episode_id"] == ep_id]) == len(
            [sample for sample in samples if sample["episode_id"] == ep_id]
        )


def test_sequential_mixed_grounding_split_holds_out_windows_episodes():
    import importlib.util
    from types import SimpleNamespace

    train_script = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_test_mixed_episode_split", train_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    samples = []
    for episode in range(4):
        for step, action in enumerate((0, 3, 7, 8)):
            samples.append({
                "episode_id": f"win_{episode}", "image_id": f"lerobot_v3:win_{episode}",
                "step_index": step, "action_idx": action, "is_windows": True,
            })
    samples.extend({"image_id": f"ground_{i}", "action_idx": i % 3, "is_windows": False} for i in range(30))

    class Dataset:
        def __init__(self, rows):
            self.samples = rows

        def split_train_val(self, val_ratio, seed):
            return Dataset(self.samples), Dataset([])

    train_ds, val_ds, _ = mod.build_mixed_train_val(
        Dataset(samples), sequential_episodes=True, val_ratio=0.25, seed=9,
    )
    train_ids = {s["episode_id"] for s in train_ds.samples if s.get("is_windows")}
    val_ids = {s["episode_id"] for s in val_ds.samples if s.get("is_windows")}
    assert train_ids and val_ids
    assert train_ids.isdisjoint(val_ids)
    assert all(s.get("is_windows") for s in val_ds.samples)
    for episode_id in val_ids:
        assert sum(s["episode_id"] == episode_id for s in val_ds.samples) == 4

    # Mixed training must replay whole Windows sequences, not class-round-robin
    # rows that place later states ahead of earlier states in RollingKVMemory.
    steps_by_episode = {}
    for sample in train_ds.samples:
        if sample.get("is_windows"):
            steps_by_episode.setdefault(sample["episode_id"], []).append(sample["step_index"])
    assert all(steps == sorted(steps) for steps in steps_by_episode.values())
    windows_positions = {}
    for index, sample in enumerate(train_ds.samples):
        if sample.get("is_windows"):
            windows_positions.setdefault(sample["episode_id"], []).append(index)
    for positions in windows_positions.values():
        assert positions == list(range(positions[0], positions[-1] + 1))
    # Exercise the same episode-boundary memory-state helper used in the
    # training loop: summaries must accumulate through every step in a block.
    memory_state = None
    current_episode_id = None
    observed_history_lengths = {}
    for sample in train_ds.samples:
        episode_id = str(sample.get("episode_id") or sample.get("image_id") or "ep")
        memory_state, current_episode_id = mod._memory_state_for_episode(
            memory_state, current_episode_id, episode_id, max_history_steps=16,
        )
        memory_state.step_summaries.append(torch.tensor([[float(sample.get("step_index", 0))]]))
        if sample.get("is_windows"):
            observed_history_lengths.setdefault(episode_id, []).append(len(memory_state.step_summaries))
    assert all(lengths == [1, 2, 3, 4] for lengths in observed_history_lengths.values())

    from avcs.data.lerobot_v3 import ContiguousEpisodeShardSampler
    for rank in range(2):
        shard_indices = list(ContiguousEpisodeShardSampler(train_ds, num_replicas=2, rank=rank))
        shard_windows_positions = {}
        for shard_pos, sample_idx in enumerate(shard_indices):
            sample = train_ds.samples[sample_idx]
            if sample.get("is_windows"):
                shard_windows_positions.setdefault(sample["episode_id"], []).append(shard_pos)
        assert all(
            positions == list(range(positions[0], positions[-1] + 1))
            for positions in shard_windows_positions.values()
        )
    assert mod._windows_episode_ids(train_ds.samples) == sorted({
        episode_id.split("::rare_replay_", 1)[0].split("::mix_cycle_", 1)[0]
        for episode_id in train_ids
    })


def test_sequential_replay_cannot_displace_first_pass_windows_episodes():
    from avcs.train.overfit_check import _load_train_vla_module

    trainer = _load_train_vla_module()

    rows = [
        {"episode_id": f"win_{episode}", "step_index": step, "action_idx": action, "is_windows": True}
        for episode in range(12) for step, action in enumerate((3, 1, 9))
    ]
    first = trainer._sample_sequential_windows(rows, len(rows), 42)
    assert len(first) == len(rows)
    assert trainer._windows_episode_ids(first) == trainer._windows_episode_ids(rows)
    extra = trainer._sample_sequential_windows(rows, len(rows) + 1, 42)
    assert len(extra) == len(rows) + 3
    assert trainer._windows_episode_ids(extra) == trainer._windows_episode_ids(rows)
    for i in range(0, len(extra), 3):
        block = extra[i:i + 3]
        assert len({row["episode_id"] for row in block}) == 1
        assert [row["step_index"] for row in block] == [0, 1, 2]


def test_episode_block_interleaver_rejects_split_windows_episode():
    import importlib.util
    import pytest

    train_script = Path(__file__).resolve().parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_test_train_episode_interleave", train_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    split_episode = [
        {"episode_id": "ep_a", "step_index": 0},
        {"episode_id": "ep_b", "step_index": 0},
        {"episode_id": "ep_a", "step_index": 1},
    ]
    with pytest.raises(ValueError, match="one contiguous block per episode"):
        mod._interleave_grounding_with_episode_blocks([], split_episode)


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


def test_transformers_compat_shims_no_recursion_for_flat_4_51_and_nested_5_x():
    import torch.nn as nn
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    from avcs.models.gui_actor_singlepass import _apply_transformers_compat_shims

    class _DummyWithPointer(nn.Module):
        pass

    _apply_transformers_compat_shims(_DummyWithPointer)

    # 1. Flat 4.51.3-style Qwen2_5_VLModel instance without `language_model`
    flat_inst = Qwen2_5_VLModel.__new__(Qwen2_5_VLModel)
    nn.Module.__init__(flat_inst)
    flat_inst.embed_tokens = nn.Embedding(8, 4)
    flat_inst.layers = nn.ModuleList([nn.Linear(4, 4)])
    flat_inst.norm = nn.LayerNorm(4)
    assert isinstance(flat_inst.embed_tokens, nn.Embedding)
    assert len(flat_inst.layers) == 1
    assert isinstance(flat_inst.norm, nn.LayerNorm)

    # Missing attr raises clean AttributeError instead of infinite RecursionError
    empty_inst = Qwen2_5_VLModel.__new__(Qwen2_5_VLModel)
    nn.Module.__init__(empty_inst)
    try:
        _ = empty_inst.embed_tokens
        raise AssertionError("Expected AttributeError when neither embed_tokens nor language_model exists")
    except AttributeError:
        pass

    # 2. Nested 5.x-style instance with `language_model`
    nested_inst = Qwen2_5_VLModel.__new__(Qwen2_5_VLModel)
    nn.Module.__init__(nested_inst)
    lm = nn.Module()
    lm.embed_tokens = nn.Embedding(16, 4)
    lm.layers = nn.ModuleList([nn.Linear(4, 4)])
    lm.norm = nn.LayerNorm(4)
    nested_inst.language_model = lm
    assert nested_inst.embed_tokens is lm.embed_tokens
    assert nested_inst.layers is lm.layers
    assert nested_inst.norm is lm.norm

    # 3. _DummyWithPointer.visual preserves _modules registration on flat layout and delegates on nested layout
    flat_ptr = _DummyWithPointer()
    vis_mod = nn.Linear(4, 4)
    flat_ptr.visual = vis_mod
    assert flat_ptr.visual is vis_mod
    assert "visual" in dict(flat_ptr.named_modules())

    nested_ptr = _DummyWithPointer()
    nested_model = nn.Module()
    nested_model.visual = vis_mod
    nested_ptr.model = nested_model
    assert nested_ptr.visual is vis_mod


def test_temporal_residual_query_conditioning_and_subgoal_dropout(tmp_path) -> None:
    """Verify temporal_delta conditions on current screen+query AND subgoal dropout avoids val leakage."""
    import torch
    import torch.nn as nn
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import RollingMemoryState
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards
    import importlib.util
    from pathlib import Path
    from PIL import Image
    import io

    # 1. Same memory_state + different current_query produces different temporal_delta
    vla = MSGUIActorSinglePassVLA(
        backbone_hidden_dim=64,
        query_dim=32,
        dry_run=True,
        enable_rolling_kv=True,
        enable_flow_drag=False,
    )
    with torch.no_grad():
        for p in vla.temporal_residual_head.parameters():
            nn.init.normal_(p, std=0.25)
    mem = RollingMemoryState(max_history_steps=8)
    mem.step_summaries.append(torch.ones(1, 32) * 0.3)
    d1 = vla._compute_temporal_pointer_residual(mem, 1, torch.device("cpu"), current_query=torch.ones(1, 64))
    d2 = vla._compute_temporal_pointer_residual(mem, 1, torch.device("cpu"), current_query=-torch.ones(1, 64))
    assert d1 is not None and d2 is not None
    assert not torch.allclose(d1, d2, atol=1e-5)

    # 2. LeRobot v3 subgoal_instruction preservation + stochastic dropout + val task-only forcing
    mod_path = Path(__file__).resolve().parents[1] / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_test_train_subgoal", mod_path)
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 80, 120)).save(buf, format="JPEG")
    jpg = buf.getvalue()

    def _make_ep(ep_id: str) -> list:
        steps = []
        base_ns = 1_700_000_000_000_000_000
        for idx in range(3):
            steps.append(
                LeRobotV3TrajectoryEpisode(
                    episode_id=ep_id,
                    step_index=idx,
                    video_frame_index=idx,
                    frame_present_ns=base_ns + idx * 50_000_000,
                    frame_verified_ns=base_ns + idx * 50_000_000 + 200_000,
                    action_event_ns=base_ns + idx * 50_000_000 + 2_000_000,
                    screen_width=64,
                    screen_height=64,
                    task_instruction="Global task goal",
                    subgoal_instruction=f"Subgoal step {idx}",
                    cursor_pre_xy=(0.2, 0.2),
                    action_kind=(9 if idx == 2 else 0),
                    target_xy=(0.5, 0.5),
                    image_bytes=jpg,
                    pixel_diff_ratio=0.02,
                    task_success=True,
                )
            )
        return steps

    shard_root = tmp_path / "shards"
    save_lerobot_v3_shards([_make_ep("ep_a"), _make_ep("ep_b"), _make_ep("ep_c")], shard_root)

    ds = train_mod.GroundingDataset(
        dataset_paths=[str(shard_root)],
        dataset_source="lerobot_v3",
        target_size=(64, 64),
        stream_hf=False,
        subgoal_dropout=0.5,
    )
    seen_train_instr = {ds[i % len(ds)]["instruction"] for i in range(40)}
    assert "Global task goal" in seen_train_instr
    assert any(s.startswith("Subgoal step") for s in seen_train_instr)

    train_ds, val_ds, _ = train_mod.build_mixed_train_val(
        ds, val_ratio=0.34, sequential_episodes=True, seed=7
    )
    assert val_ds.subgoal_dropout == 1.0
    for idx in range(len(val_ds)):
        assert val_ds[idx]["instruction"] == "Global task goal"


def test_action_context_fusion_step0_parity_and_backbone_detach() -> None:
    """Zero-init ActionContextFusionHead preserves step-0 parity and shields backbone from Action CE."""
    import torch.nn.functional as F
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    torch.manual_seed(7)
    img = torch.rand(1, 3, 280, 448)
    cursor = torch.tensor([[0.2, 0.3]])

    base = MSGUIActorSinglePassVLA(dry_run=True, query_dim=64, backbone_hidden_dim=128, enable_rolling_kv=True)
    fused = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=64,
        backbone_hidden_dim=128,
        enable_rolling_kv=True,
        enable_action_context_fusion=True,
        detach_action_from_backbone=True,
        memory_recency_decay=0.6,
    )
    fused.load_state_dict(base.state_dict(), strict=False)
    base.eval()
    fused.eval()
    with torch.no_grad():
        o_base = base(img, queries=["click save"], cursor_pre_xy=cursor)
        o_fused = fused(img, queries=["click save"], cursor_pre_xy=cursor)
    assert torch.allclose(o_base["action_logits"], o_fused["action_logits"], atol=1e-6)

    with torch.no_grad():
        v = torch.randn(1, 128)
        g_near = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.9, 0.1]])
        g_far = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.707, 0.1, 0.9]])
        torch.nn.init.normal_(fused.action_context_fusion.out_proj[-1].weight, std=0.2)
        assert (fused.action_context_fusion(v, g_near) - fused.action_context_fusion(v, g_far)).abs().max().item() > 1e-2

    fused.train()
    fused.zero_grad()
    out_t = fused(img, queries=["click save"], cursor_pre_xy=cursor)
    F.cross_entropy(out_t["action_logits"], torch.tensor([0])).backward()
    assert fused.dry_img_proj.weight.grad is None
    assert fused.dry_q_emb.weight.grad is None
    assert fused.backbone.multi_patch_pointer_head.proj_enc.weight.grad is None
    assert fused.action_context_fusion.out_proj[-1].weight.grad.abs().sum().item() > 0.0
    assert fused.action_heads.action_head[-1].weight.grad.abs().sum().item() > 0.0


def test_rolling_memory_recency_decay_and_focal_action_loss() -> None:
    """Recency decay emphasizes latest steps and focal loss down-weights easy samples."""
    import torch.nn.functional as F
    from avcs.models.vla_cortex import RollingKVMemory, RollingMemoryState, UnifiedMultiTaskLoss

    torch.manual_seed(11)
    mem_u = RollingKVMemory(feat_dim=8, context_dim=8, max_history_steps=4, recency_decay=1.0)
    mem_r = RollingKVMemory(feat_dim=8, context_dim=8, max_history_steps=4, recency_decay=0.5)
    mem_r.load_state_dict(mem_u.state_dict())
    st_u, st_r = RollingMemoryState(), RollingMemoryState()
    old_tok = torch.zeros(1, 1, 8)
    new_tok = torch.full((1, 1, 8), 10.0)
    for tok in (old_tok, old_tok, old_tok, new_tok):
        out_u = mem_u.update_and_fuse(tok, torch.zeros(1, 8), st_u)
        out_r = mem_r.update_and_fuse(tok, torch.zeros(1, 8), st_r)
    assert (out_r - out_u).abs().max().item() > 1e-2

    logits_easy = torch.tensor([[8.0, 0.0]])
    logits_hard = torch.tensor([[0.1, 0.0]])
    tgt = torch.tensor([0])
    c0 = UnifiedMultiTaskLoss(action_focal_gamma=0.0)
    c2 = UnifiedMultiTaskLoss(action_focal_gamma=2.0)
    ce_easy = c0(logits_easy, tgt, torch.zeros(1, 2), torch.zeros(1, 2))["loss_action"].item()
    fl_easy = c2(logits_easy, tgt, torch.zeros(1, 2), torch.zeros(1, 2))["loss_action"].item()
    ce_hard = c0(logits_hard, tgt, torch.zeros(1, 2), torch.zeros(1, 2))["loss_action"].item()
    fl_hard = c2(logits_hard, tgt, torch.zeros(1, 2), torch.zeros(1, 2))["loss_action"].item()
    assert abs(ce_easy - F.cross_entropy(logits_easy, tgt).item()) < 1e-6
    assert fl_easy / max(ce_easy, 1e-12) < 0.01
    assert fl_hard / max(ce_hard, 1e-12) > 0.15


def test_drag_start_pointer_target_scroll_denoise_and_fp16_guard_removal(monkeypatch) -> None:
    """Drag pointer supervises start handle (not endpoint), scroll denoises tiny dx, and FP16 guards toggle/remove cleanly."""
    import torch.nn as nn
    from avcs.data.lerobot_v3 import (
        LeRobotV3TrajectoryEpisode,
        denoise_scroll_delta,
        resolve_pointer_target_xy,
    )
    from avcs.models.gui_actor_singlepass import (
        remove_fp16_overflow_guards,
        resolve_fp16_guards_enabled,
    )
    from avcs.train.overfit_check import _extract_training_samples

    # 1. drag_start resolves pointer target to traj[0] / cursor_pre_xy; others keep target_xy
    assert resolve_pointer_target_xy(4, (0.95, 0.10), (0.20, 0.30), [(0.22, 0.31), (0.95, 0.10)]) == (0.22, 0.31)
    assert resolve_pointer_target_xy(4, (0.95, 0.10), (0.20, 0.30), []) == (0.20, 0.30)
    assert resolve_pointer_target_xy(0, (0.95, 0.10), (0.20, 0.30), []) == (0.95, 0.10)

    # 2. scroll denoising removes small lateral trackpad drift only
    assert denoise_scroll_delta((0.82, 4.20)) == (0.0, 4.20)
    assert denoise_scroll_delta((-0.07, -0.57)) == (0.0, -0.57)
    assert denoise_scroll_delta((4.69, 8.90)) == (4.69, 8.90)
    assert denoise_scroll_delta((5.0, 0.2)) == (5.0, 0.2)
    assert denoise_scroll_delta(None) == (0.0, 0.0)

    # 3. overfit_check parity: drag_start target_xy is start handle while drag_target ends at endpoint
    step = LeRobotV3TrajectoryEpisode(
        episode_id="ep_drag",
        step_index=0,
        frame_present_ns=0,
        action_event_ns=0,
        video_frame_index=0,
        screen_width=1920,
        screen_height=1200,
        task_instruction="Drag window",
        action_kind=4,
        target_xy=(0.90, 0.20),
        cursor_pre_xy=(0.25, 0.10),
        drag_trajectory_xy=[(0.25, 0.10), (0.55, 0.15), (0.90, 0.20)],
        scroll_delta=(0.5, 5.0),
        image_tensor=torch.zeros(3, 16, 16),
    )
    sample = _extract_training_samples([[step]], all_samples=True, include_action_suffix=False)[0]
    assert sample["target_xy"] == [0.25, 0.10]
    assert sample["drag_target"][0] == [0.25, 0.10]
    assert sample["drag_target"][-1] == [0.90, 0.20]
    assert sample["scroll_target"] == [0.0, 0.5]

    # 4. FP16 guard resolution & removable handles
    monkeypatch.delenv("AVCS_FP16_GUARDS", raising=False)
    assert resolve_fp16_guards_enabled() is True
    assert resolve_fp16_guards_enabled(False) is False
    monkeypatch.setenv("AVCS_FP16_GUARDS", "0")
    assert resolve_fp16_guards_enabled() is False
    assert resolve_fp16_guards_enabled(True) is True

    class ToyNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    bb = nn.Module()
    bb.norm = ToyNorm()
    installed = install_fp16_overflow_guards(bb)
    assert installed == 1
    assert remove_fp16_overflow_guards(bb) == 1
    assert getattr(bb, "_fp16_guards_installed") is False
    assert install_fp16_overflow_guards(bb) == 1


def test_static_prefix_kv_cache_parity_and_invalidation(monkeypatch) -> None:
    """Static system-prompt KV cache matches full prefill exactly, reuses hits, and clears on train()/clear."""
    from types import SimpleNamespace
    import torch.nn as nn
    from avcs.models import gui_actor_singlepass as module

    torch.manual_seed(17)
    base_model = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=16,
        backbone_hidden_dim=16,
        enable_static_prefix_cache=False,
    ).eval()
    cached_model = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=16,
        backbone_hidden_dim=16,
        enable_static_prefix_cache=True,
    ).eval()
    cached_model.load_state_dict(base_model.state_dict())

    for m in (base_model, cached_model):
        m.dry_run = False
        m.subpixel_offset_weights_loaded = True
        m.backbone.config = SimpleNamespace(image_token_id=1, pointer_pad_token_id=2)
        m.backbone.get_rope_index = lambda ids, image_grid_thw=None, attention_mask=None: (
            torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(3, ids.shape[0], -1),
            None,
        )

    # Toy causal KV tower where hidden[t] depends on sum of all tokens <= t (exact KV semantics)
    shared_embed = nn.Embedding(16, 16)
    shared_proj = nn.Linear(16, 16)

    class CausalKVTower(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = shared_embed
            self.proj = shared_proj

        def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
            return self.embed(tokens)

        def forward(
            self,
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            inputs_embeds=None,
            past_key_values=None,
            cache_position=None,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        ):
            x = self.proj(inputs_embeds)
            if past_key_values is not None:
                prev_k, _ = past_key_values[0]
                full = torch.cat([prev_k, x], dim=1)
                h = torch.cumsum(full, dim=1)[:, prev_k.shape[1] :, :]
            else:
                h = torch.cumsum(x, dim=1)
            kv = ((x.detach().clone(), x.detach().clone()),) if use_cache else None
            return SimpleNamespace(last_hidden_state=h, past_key_values=kv)

    base_model.backbone.model = CausalKVTower()
    cached_model.backbone.model = CausalKVTower()

    seq_a = torch.tensor([[5, 6, 7, 8, 1, 1, 9, 2]])
    seq_b = torch.tensor([[5, 6, 7, 8, 1, 1, 10, 2]])
    seq_diff_pfx = torch.tensor([[5, 6, 7, 11, 1, 1, 10, 2]])
    img = [Image.new("RGB", (56, 56))]

    for seq, expect_hit, expect_miss in (
        (seq_a, False, 1),
        (seq_b, True, 1),
        (seq_diff_pfx, False, 2),
    ):
        monkeypatch.setattr(
            module,
            "prepare_qwen25vl_inputs",
            lambda *a, _s=seq, **kw: {"input_ids": _s, "image_grid_thw": torch.tensor([[1, 2, 4]])},
        )
        ref = base_model(img, queries=["step"])
        got = cached_model(img, queries=["step"])
        assert got["static_prefix_cache_hit"] is expect_hit
        assert cached_model.static_prefix_cache_misses == expect_miss
        torch.testing.assert_close(got["subpixel_coords"], ref["subpixel_coords"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got["action_logits"], ref["action_logits"], atol=1e-5, rtol=1e-5)

    cached_model.train(True)
    assert cached_model._static_prefix_kv is None
    assert cached_model._static_prefix_ids is None
