from __future__ import annotations

import pytest
import torch

from avcs.models.stage2_wiring import ConditionalTypeTextBurst, compress_visual_sequence


def test_type_text_burst_is_conditional_and_bounded():
    calls = []

    def decoder(context, instruction):
        calls.append((context.clone(), instruction))
        return "  hello world  "

    burst = ConditionalTypeTextBurst(decoder, max_chars=20)
    context = torch.ones(4)
    skipped = burst.decode_if_needed("click", context, "save")
    assert skipped.text is None
    assert skipped.decoder_calls == 0
    assert calls == []

    typed = burst.decode_if_needed("type_text", context, "enter title")
    assert typed.text == "hello world"
    assert typed.status == "ok"
    assert typed.decoder_calls == 1
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "empty_output"),
        ("x" * 5, "output_too_long"),
        ("hello\x00", "invalid_control_character"),
        (None, "invalid_output_type"),
    ],
)
def test_type_text_burst_rejects_invalid_output(value, expected):
    burst = ConditionalTypeTextBurst(lambda *_: value, max_chars=4)
    result = burst.decode_if_needed("type_text", torch.zeros(2), "type")
    assert result.text is None
    assert result.status == expected


def test_type_text_burst_decoder_failure_fails_closed():
    def decoder(*_):
        raise RuntimeError("local decoder unavailable")

    result = ConditionalTypeTextBurst(decoder).decode_if_needed("type_text", torch.zeros(2), "type")
    assert result.text is None
    assert result.status == "decoder_error"


def test_bridge_routes_local_type_text_payload_to_live_command():
    import numpy as np

    from avcs_sdk.local_vla_bridge import LocalVLABridge
    from avcs_sdk.narrator import LiveCommentary

    class FakeEngine:
        checkpoint_loaded = True

        def act(self, frame, instruction, *, session_id=None):
            return {
                "action": "type_text",
                "type_text_payload": "local title",
                "peak_probability": 0.91,
            }

    bridge = LocalVLABridge(vla_engine=FakeEngine())
    commentary = LiveCommentary(
        narrative="",
        active_window="",
        is_stable=False,
        has_popup=False,
        needs_llm_attention=True,
        visible_elements=[],
        surprise_score=0.0,
    )
    command = bridge._call_local_vla("enter title", commentary, frame=np.zeros((8, 8, 3), dtype=np.uint8))
    assert command is not None
    assert command.action == "type"
    assert command.text == "local title"
    assert command.source == "local_vla"


def test_direct_rgb_bridge_fails_closed_without_embedded_or_heuristic_fallback():
    import numpy as np

    from avcs_sdk.local_vla_bridge import LocalVLABridge

    class BrokenEngine:
        checkpoint_loaded = True

        def act(self, *_args, **_kwargs):
            raise RuntimeError("inference failed")

    bridge = LocalVLABridge(vla_engine=BrokenEngine())
    bridge._get_embedded_runtime = lambda: pytest.fail("single-brain bridge used embedded fallback")
    command = bridge.act_from_rgb("save the file", np.zeros((8, 8, 3), dtype=np.uint8))
    assert command.action == "wait"
    assert command.source == "local_vla"
    assert command.confidence == 0.0


def test_direct_rgb_bridge_waits_without_trained_checkpoint():
    import numpy as np

    from avcs_sdk.local_vla_bridge import LocalVLABridge

    class UntrainedEngine:
        checkpoint_loaded = False

        def act(self, *_args, **_kwargs):
            pytest.fail("untrained VLA must not be invoked")

    bridge = LocalVLABridge(vla_engine=UntrainedEngine())
    command = bridge.act_from_rgb("save the file", np.zeros((8, 8, 3), dtype=np.uint8))
    assert command.action == "wait"
    assert command.confidence == 0.0


def test_direct_rgb_bridge_does_not_lazily_create_a_model():
    import numpy as np

    from avcs_sdk.local_vla_bridge import LocalVLABridge

    bridge = LocalVLABridge()
    bridge._get_local_vla_engine = lambda: pytest.fail("active RGB path lazily created an unconfigured model")
    bridge._get_embedded_runtime = lambda: pytest.fail("active RGB path constructed the legacy embedded runtime")
    command = bridge.act_from_rgb("save the file", np.zeros((8, 8, 3), dtype=np.uint8))
    assert command.action == "wait"
    assert command.confidence == 0.0
    assert command.source == "local_vla"


def test_active_bridge_ignores_external_endpoint_environment(monkeypatch):
    from avcs_sdk.local_vla_bridge import LocalVLABridge

    monkeypatch.setenv("AVCS_VLA_SERVER_URL", "https://example.invalid/v1")
    bridge = LocalVLABridge(in_process_only=True)
    assert bridge.base_url == "http://127.0.0.1"


def test_compress_visual_sequence_preserves_text_and_original_positions():
    image_id = 99
    input_ids = torch.tensor([[10, image_id, image_id, image_id, image_id, 20, 30]])
    inputs_embeds = torch.arange(7 * 2, dtype=torch.float32).reshape(1, 7, 2)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(7).view(1, 1, 7).expand(3, 1, 7).clone()

    packed = compress_visual_sequence(
        input_ids,
        inputs_embeds,
        attention_mask,
        position_ids,
        image_token_id=image_id,
        keep_indices=[torch.tensor([1, 3])],
    )
    assert packed.input_ids.tolist() == [[10, image_id, image_id, 20, 30]]
    assert packed.original_visual_tokens == [4]
    assert packed.kept_visual_tokens == [2]
    assert torch.equal(packed.inputs_embeds[0, 1], inputs_embeds[0, 2])
    assert torch.equal(packed.inputs_embeds[0, 2], inputs_embeds[0, 4])
    assert packed.position_ids[0, 0].tolist() == [0, 2, 4, 5, 6]
    assert packed.attention_mask.tolist() == [[1, 1, 1, 1, 1]]


def test_compress_visual_sequence_rejects_empty_visual_selection():
    ids = torch.tensor([[1, 99, 99, 2]])
    embeds = torch.zeros(1, 4, 3)
    positions = torch.arange(4).view(1, 1, 4).expand(3, 1, 4)
    with pytest.raises(ValueError, match="retain at least one"):
        compress_visual_sequence(ids, embeds, torch.ones_like(ids), positions, image_token_id=99, keep_indices=[[]])


def _load_train_vla_module():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_train_vla_gui_actor", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_png_bytes(width: int = 64, height: int = 48, fill: tuple[int, int, int] = (24, 96, 180)) -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), fill).save(buf, format="PNG")
    return buf.getvalue()


def test_showui_token_pruner_trains_with_salience_loss_and_stays_fail_closed():
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    model = MSGUIActorSinglePassVLA(
        dry_run=True,
        backbone_hidden_dim=32,
        query_dim=32,
        enable_token_pruning=True,
        train_token_pruner=True,
        target_token_budget=40,
        min_token_budget=16,
    )
    assert model.token_pruner is not None
    assert model.token_pruner_weights_loaded is False

    # Fail-closed contract: uncalibrated eval mode must still refuse before weights are loaded
    model.eval()
    images = torch.rand(2, 3, 224, 224)
    with pytest.raises(RuntimeError, match="token_pruner"):
        model(images, queries=["click Save button", "scroll panel"])

    # Switch to train mode -> differentiable salience supervision updates score_net
    model.train()
    before_params = [p.detach().clone() for p in model.token_pruner.score_net.parameters()]
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    criterion = UnifiedMultiTaskLoss(weight_pruner=1.0)

    out = model(images, queries=["click Save button", "scroll panel"])
    assert "pruner_raw_scores" in out
    assert "pruner_coords" in out
    assert "pruner_keep_masks" in out
    assert out["visual_token_count"] <= 40
    assert out["original_visual_token_count"] > out["visual_token_count"]

    loss_dict = criterion(
        model_out=out,
        target_actions=torch.tensor([0, 5], dtype=torch.long),
        target_coords=torch.tensor([[0.25, 0.35], [0.75, 0.65]], dtype=torch.float32),
        target_bboxes=torch.tensor(
            [[0.15, 0.25, 0.35, 0.45], [0.65, 0.55, 0.85, 0.75]],
            dtype=torch.float32,
        ),
        spatial_loss_mask=torch.tensor([1.0, 1.0], dtype=torch.float32),
        raw_policy=model,
    )
    assert torch.isfinite(loss_dict["loss_pruner"])
    assert loss_dict["loss_pruner"].item() > 0.0
    assert 0.0 <= float(loss_dict["pruner_target_retention"].item()) <= 1.0

    opt.zero_grad()
    loss_dict["loss"].backward()
    grad_norms = [
        p.grad.detach().abs().sum().item()
        for p in model.token_pruner.score_net.parameters()
        if p.grad is not None
    ]
    assert grad_norms and any(g > 0.0 for g in grad_norms)
    opt.step()
    assert any(
        not torch.equal(prev, curr)
        for prev, curr in zip(before_params, model.token_pruner.score_net.parameters())
    )

    # Simulate loaded/calibrated checkpoint -> eval pruning succeeds cleanly
    model.token_pruner_weights_loaded = True
    model.eval()
    with torch.no_grad():
        eval_out = model(images, queries=["click Save button", "scroll panel"])
    assert eval_out["visual_token_count"] <= 40


def test_showui_pruner_uses_same_cursor_and_indices_during_train_and_inference():
    from PIL import Image
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    model = MSGUIActorSinglePassVLA(
        dry_run=True,
        backbone_hidden_dim=32,
        query_dim=32,
        enable_token_pruning=True,
        train_token_pruner=True,
        target_token_budget=40,
        min_token_budget=16,
    )
    image = Image.new("RGB", (64, 48), (20, 40, 60))
    cursor = torch.tensor([[0.18, 0.82]], dtype=torch.float32)
    captured = []
    original_forward = model.token_pruner.forward

    def capture_forward(features, *args, **kwargs):
        result = original_forward(features, *args, **kwargs)
        captured.append((kwargs.get("cursor_xy"), result.indices.detach().clone()))
        return result

    model.token_pruner.forward = capture_forward
    model.train()
    model([image], queries=["click Save"], cursor_pre_xy=cursor)
    model.token_pruner_weights_loaded = True
    model.eval()
    model([image], queries=["click Save"], cursor_pre_xy=cursor)

    assert len(captured) == 2
    assert torch.equal(captured[0][0], cursor)
    assert torch.equal(captured[1][0], cursor)
    assert torch.equal(captured[0][1], captured[1][1])


def test_external_lerobot_converter_gates_and_conversion(tmp_path):
    import json
    from avcs.data.external_lerobot_converter import convert_file_to_lerobot_v3
    from avcs.data.lerobot_v3 import QADoctor, load_lerobot_v3_shards
    from avcs.data.prepare_vla_dataset import ContaminationError
    GroundingDataset = _load_train_vla_module().GroundingDataset

    # 1. License gate rejects non-commercial CC-BY-NC-4.0
    bad_json = tmp_path / "nc.json"
    bad_json.write_text(json.dumps([{"episode_id": "nc_1", "action": "click", "coordinate": [0.5, 0.5]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="non-commercial"):
        convert_file_to_lerobot_v3(
            input_path=bad_json,
            output_dir=tmp_path / "out_nc",
            source="agentnet",
            license_name="cc-by-nc-4.0",
            held_out_csv=None,
            video_mp4=False,
        )

    # 2. ContaminationFirewall blocks held-out image bytes / hashes
    png_bytes = _make_tiny_png_bytes()
    img_path = tmp_path / "showdown_leak.png"
    img_path.write_bytes(png_bytes)
    held_out_csv = tmp_path / "showdown.csv"
    held_out_csv.write_text("id,image,instruction\nsd_001,showdown_leak.png,click button\n", encoding="utf-8")

    leak_jsonl = tmp_path / "leak.jsonl"
    leak_jsonl.write_text(
        json.dumps(
            {
                "episode_id": "leak_ep",
                "task_instruction": "click button",
                "steps": [
                    {
                        "action": "left_click",
                        "coordinate": [0.5, 0.5],
                        "image_path": str(img_path),
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ContaminationError):
        convert_file_to_lerobot_v3(
            input_path=leak_jsonl,
            output_dir=tmp_path / "out_leak",
            source="agentnet",
            license_name="mit",
            held_out_csv=held_out_csv,
            video_mp4=False,
        )

    # 3. Clean commercial conversion for AgentNet (MIT) + FigmaTrace (CC BY 4.0)
    clean_png_a = _make_tiny_png_bytes(fill=(10, 40, 200))
    clean_img_a = tmp_path / "clean_a.png"
    clean_img_a.write_bytes(clean_png_a)
    clean_png_b = _make_tiny_png_bytes(fill=(200, 40, 10))
    clean_img_b = tmp_path / "clean_b.png"
    clean_img_b.write_bytes(clean_png_b)

    agentnet_jsonl = tmp_path / "agentnet.jsonl"
    agentnet_jsonl.write_text(
        json.dumps(
            {
                "episode_id": "an_001",
                "task_instruction": "Open settings, scroll, and type title",
                "screen_width": 1280,
                "screen_height": 800,
                "steps": [
                    {"action": "left_click", "coordinate": [320, 200], "image_path": str(clean_img_a)},
                    {"action": "drag", "coordinate": [320, 200], "end_coordinate": [640, 400], "image_path": str(clean_img_b)},
                    {"action": "scroll", "coordinate": [640, 400], "scroll_delta": [0.0, -3.0], "image_path": str(clean_img_a)},
                    {"action": "type_text", "coordinate": [640, 400], "typed_text": "hello", "image_path": str(clean_img_b)},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    an_out = tmp_path / "lerobot_agentnet"
    an_stats = convert_file_to_lerobot_v3(
        input_path=agentnet_jsonl,
        output_dir=an_out,
        source="agentnet",
        license_name="mit",
        held_out_csv=held_out_csv,
        video_mp4=True,
    )
    assert an_stats.episodes_written == 1
    assert an_stats.steps_written == 4
    assert an_stats.qa_pass_rate == 1.0
    assert an_stats.qa_p95_sync_ms <= 25.0

    figma_json = tmp_path / "figmatrace.json"
    figma_json.write_text(
        json.dumps(
            [
                {
                    "episode_id": "ft_001",
                    "instruction": "Resize canvas frame and pause",
                    "steps": [
                        {"action": "right_click", "coordinate": [0.3, 0.4], "image_path": str(clean_img_a)},
                        {"action": "wait", "coordinate": [0.3, 0.4], "image_path": str(clean_img_b)},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    ft_out = tmp_path / "lerobot_figma"
    ft_stats = convert_file_to_lerobot_v3(
        input_path=figma_json,
        output_dir=ft_out,
        source="figmatrace",
        license_name="cc-by-4.0",
        held_out_csv=held_out_csv,
        video_mp4=False,
    )
    assert ft_stats.episodes_written == 1
    assert ft_stats.steps_written == 2
    assert ft_stats.qa_pass_rate == 1.0

    loaded_an = load_lerobot_v3_shards(an_out)
    qa = QADoctor.audit_dataset(loaded_an, max_p95_sync_error_ms=25.0)
    assert qa["pass_rate"] == 1.0

    ds = GroundingDataset(
        dataset_paths=[str(an_out)],
        dataset_source="lerobot_v3",
        target_size=(224, 224),
        allow_synthetic_fallback=False,
        stream_hf=False,
    )
    assert len(ds) >= 3


def test_end_to_end_cpu_dry_run_saves_and_reloads_pruner_checkpoint(tmp_path):
    import json
    from avcs.data.external_lerobot_converter import convert_file_to_lerobot_v3
    from avcs.runtime.vla_engine import FastVLAInferenceEngine
    run_ddp_training = _load_train_vla_module().run_ddp_training

    img_file = tmp_path / "frame.png"
    img_file.write_bytes(_make_tiny_png_bytes(fill=(55, 120, 90)))
    raw_jsonl = tmp_path / "agentnet_dry.jsonl"
    rows = []
    for ep_i in range(4):
        rows.append(
            {
                "episode_id": f"dry_an_{ep_i:02d}",
                "task_instruction": "Click the save button",
                "steps": [
                    {"action": "left_click", "coordinate": [0.4, 0.5], "image_path": str(img_file)},
                    {"action": "scroll", "coordinate": [0.5, 0.5], "scroll_delta": [0.0, -2.0], "image_path": str(img_file)},
                ],
            }
        )
    raw_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    shard_dir = tmp_path / "shards"
    convert_file_to_lerobot_v3(
        input_path=raw_jsonl,
        output_dir=shard_dir,
        source="agentnet",
        license_name="mit",
        held_out_csv=None,
        video_mp4=False,
    )

    ckpt_dir = tmp_path / "ckpts"
    run_ddp_training(
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        save_dir=str(ckpt_dir),
        dry_run=True,
        fail_closed=True,
        use_token_pruning=True,
        target_token_budget=80,
        weight_pruner=1.0,
        stream_hf=False,
        no_early_abort=True,
        dataset_paths=[str(shard_dir)],
        dataset_source="lerobot_v3",
        model_backend="gui_actor_3b",
    )

    best_ckpt = ckpt_dir / "gui_actor_step6_2_best.pt"
    assert best_ckpt.is_file()
    payload = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    assert payload["token_pruner_trained"] is True
    assert any(k.startswith("token_pruner.") for k in payload["model_state_dict"])

    engine = FastVLAInferenceEngine.from_checkpoint(
        str(best_ckpt),
        model_backend="gui_actor_3b",
        dry_run=True,
        device="cpu",
        enable_token_pruning=True,
        target_token_budget=80,
    )
    assert engine.model.token_pruner_weights_loaded is True
    assert engine.model.subpixel_offset_weights_loaded is True
    from PIL import Image

    res = engine.act(Image.new("RGB", (448, 448), (50, 100, 150)), "Click save button")
    assert res["token_count"] <= 80
    assert res["action"] in {
        "left_click",
        "right_click",
        "double_click",
        "mouse_move",
        "drag_start",
        "scroll",
        "hotkey",
        "type_text",
        "wait",
        "stop",
    }


def test_pr1_m001_real_forward_lora0_pruner_receives_grads_without_backbone_graph(monkeypatch):
    """M-001 + VRAM guardrail: real forward() with lora_layers=0 gives token_pruner grads while keeping backbone frozen."""
    pytest.importorskip("qwen_vl_utils", reason="single-pass forward requires qwen_vl_utils")
    from types import SimpleNamespace
    from PIL import Image
    import torch.nn as nn
    import avcs.models.gui_actor_singlepass as sp_mod
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    img_tok_id = 151655
    ptr_pad_id = 151669
    gh, gw = 8, 8  # 64 patches (merge_size=2 -> 16x16 grid_thw)
    n_vis = gh * gw
    dim = 32

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(image_token_id=img_tok_id, pointer_pad_token_id=ptr_pad_id)
            self.visual = nn.Linear(3, dim)
            self.visual.spatial_merge_size = 2
            self.visual.dtype = torch.float32
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(200000, dim)
            self.rope_deltas = None

            class _LM(nn.Module):
                def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
                    return SimpleNamespace(last_hidden_state=inputs_embeds)

            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(200000, dim)
            self.model_fwd = _LM()

            # Attach callable model(...) delegating to _LM while keeping embed_tokens
            orig_model = self.model

            class _ModelWrap(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.embed_tokens = nn.Embedding(200000, dim)
                    self.proj = nn.Linear(dim, dim)

                def forward(self, inputs_embeds=None, **kwargs):
                    return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))

            self.model = _ModelWrap()
            del orig_model
            self.multi_patch_pointer_head = sp_mod._DryVisionHead(dim, dim)
            # Freeze all backbone parameters (simulating lora_layers == 0)
            for p in self.parameters():
                p.requires_grad = False

            def _vis_call(pixel_values, grid_thw=None):
                return pixel_values[:n_vis, :dim] if pixel_values.shape[0] >= n_vis else torch.zeros(n_vis, dim)

            self._vis_fn = _vis_call

        def get_rope_index(self, input_ids, image_grid_thw=None, attention_mask=None):
            b, seq = input_ids.shape
            pos = torch.arange(seq, device=input_ids.device).view(1, 1, seq).expand(3, b, seq).clone()
            return pos, torch.zeros(b, 1, device=input_ids.device)

    fake_bb = _FakeBackbone()
    fake_bb.visual.forward = lambda pixel_values, grid_thw=None: torch.randn(n_vis, dim)

    class _FakeProc:
        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False, chat_template=None):
            return "prompt"

        def __call__(self, text=None, images=None, padding=True, return_tensors="pt"):
            b = len(text)
            seq_ids = [10] + [img_tok_id] * n_vis + [20, ptr_pad_id]
            input_ids = torch.tensor([seq_ids for _ in range(b)], dtype=torch.long)
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "pixel_values": torch.randn(b * n_vis, 3),
                "image_grid_thw": torch.tensor([[1, gh * 2, gw * 2] for _ in range(b)], dtype=torch.long),
            }

    monkeypatch.setattr(sp_mod, "load_ms_gui_actor_backbone", lambda **kwargs: (fake_bb, _FakeProc()))
    monkeypatch.setattr(
        "qwen_vl_utils.process_vision_info",
        lambda conv: ([Image.new("RGB", (224, 224))], None),
        raising=False,
    )

    model = sp_mod.MSGUIActorSinglePassVLA(
        dry_run=False,
        backbone_hidden_dim=dim,
        query_dim=dim,
        lora_layers=0,
        train_pointer_head=False,
        enable_token_pruning=True,
        train_token_pruner=True,
        target_token_budget=32,
        min_token_budget=16,
    )
    model.train()
    # Unfreeze backbone params only as leaf grad check target (remains requires_grad=False per frozen init)
    assert not any(p.requires_grad for n, p in model.backbone.named_parameters())

    out = model([Image.new("RGB", (224, 224))], queries=["click Submit"])
    assert "pruner_raw_scores" in out
    assert out["pruner_raw_scores"][0].requires_grad is True
    assert out["visual_token_count"] <= 32

    crit = UnifiedMultiTaskLoss(weight_pruner=1.0, weight_coord_l1=0.0, weight_coord_l2=0.0, weight_patch_ce=0.0)
    loss_d = crit(
        model_out=out,
        target_actions=torch.tensor([0]),
        target_coords=torch.tensor([[0.5, 0.5]]),
        target_bboxes=torch.tensor([[0.3, 0.3, 0.7, 0.7]]),
        raw_policy=model,
    )
    loss_d["loss"].backward()
    pruner_grads = [p.grad.abs().sum().item() for p in model.token_pruner.score_net.parameters() if p.grad is not None]
    assert pruner_grads and any(g > 0.0 for g in pruner_grads)
    assert all(p.grad is None for p in model.backbone.parameters())


def test_pr1_m007_and_m009_ddp_empty_drag_guard_and_smooth_coord_grads():
    """M-007 empty-drag DDP graph guard + M-009 full gradient on soft_coords and low-prob attn."""
    from PIL import Image
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    model = MSGUIActorSinglePassVLA(
        dry_run=True,
        backbone_hidden_dim=32,
        query_dim=32,
        train_pointer_head=True,
        enable_flow_drag=True,
    )
    model.train()
    crit = UnifiedMultiTaskLoss(weight_action=1.0, weight_coord_l1=5.0, weight_coord_l2=5.0, weight_patch_ce=2.0, enable_flow_drag=True)

    # All-zero drag_mask batch: every drag_expert parameter must still receive non-None gradient
    imgs = [Image.new("RGB", (224, 224), (20, 40, 60)), Image.new("RGB", (224, 224), (60, 40, 20))]
    target_drag = torch.zeros(2, 16, 2)
    drag_mask = torch.tensor([False, False])
    out = model(imgs, queries=["click a", "scroll b"], target_drag=target_drag, drag_mask=drag_mask)
    assert "drag_flow_loss" in out
    assert out["target_coords"].requires_grad is True
    assert out["subpixel_coords"].requires_grad is False

    loss_d = crit(
        model_out=out,
        target_actions=torch.tensor([0, 5]),
        target_coords=torch.tensor([[0.2, 0.3], [0.8, 0.7]]),
        target_bboxes=torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.7, 0.6, 0.9, 0.8]]),
        target_drag=target_drag,
        drag_mask=drag_mask,
        raw_policy=model,
    )
    loss_d["loss"].backward()
    for pname, param in model.drag_expert.named_parameters():
        assert param.grad is not None, f"Missing DDP grad on empty-drag batch for {pname}"
    # Detached subpixel_coords must not steal 65% of coord loss -> full pointer grad flows
    ptr_grads = [p.grad.abs().sum().item() for p in model.backbone.multi_patch_pointer_head.parameters() if p.grad is not None]
    assert ptr_grads and any(g > 0.0 for g in ptr_grads)

    # M-009 numerics: log(p + 1e-12) keeps gradients non-zero even when p < 1e-8
    p_tiny = torch.tensor([[1e-10, 1.0 - 1e-10]], dtype=torch.float32, requires_grad=True)
    log_p = torch.log(p_tiny + 1e-12)
    log_p[0, 0].backward()
    assert p_tiny.grad is not None and p_tiny.grad[0, 0].item() > 0.0


def test_pr1_d003_phase1_gate_normalizes_ratio_vs_percent(tmp_path, monkeypatch):
    """D-003: min_showdown_accuracy=0.65 (65%) must fail when Showdown strict_accuracy=30.0%."""
    from avcs.eval import phase1_gate

    cfg_path = tmp_path / "phase1.yaml"
    cfg_path.write_text(
        "gate1:\n"
        "  min_showdown_accuracy: 0.65\n"
        "benchmarks:\n"
        "  showdown_clicks:\n"
        f"    data_path: \"{tmp_path.as_posix()}/missing.csv\"\n"
        "  screenspot_pro:\n"
        f"    data_dir: \"{tmp_path.as_posix()}/missing_ss\"\n"
        "  osworld_verified:\n"
        f"    manifest_dir: \"{tmp_path.as_posix()}/missing_osw\"\n"
        "    max_steps_per_task: 5\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(phase1_gate, "verify_protocol_roundtrip", lambda: {"passed": True})
    monkeypatch.setattr(phase1_gate, "verify_mock_agent_lifecycle", lambda: {"passed": True})
    monkeypatch.setattr(phase1_gate, "generate_synthetic_showdown_suite", lambda count=1: [])
    monkeypatch.setattr(phase1_gate, "run_showdown_benchmark", lambda **kw: {"strict_accuracy": 30.0})
    monkeypatch.setattr(phase1_gate, "generate_synthetic_screenspot_pro_suite", lambda count=1: [])
    monkeypatch.setattr(phase1_gate, "run_screenspot_pro", lambda **kw: {"overall_accuracy": 0.0})
    monkeypatch.setattr(phase1_gate, "generate_osworld_smoke_tasks", lambda count=1: [])
    monkeypatch.setattr(
        phase1_gate,
        "run_osworld_eval",
        lambda **kw: {
            "error_count": 0,
            "deterministic_reset_rate": 100.0,
            "env_flags": {"require_a11y_tree": False},
        },
    )

    out_json = tmp_path / "gate1.json"
    res = phase1_gate.run_phase1_gate(config_path=str(cfg_path), output_path=str(out_json), smoke=True)
    assert res["harness_smoke_passed"] is True
    assert res["accuracy_gate_passed"] is False
    assert res["gate1_passed"] is False


def test_pr1_m012_overfit_check_supervises_scroll_drag_and_keys(tmp_path):
    """M-012: overfit_check steps>0 wires enable_scroll, enable_flow_drag, and enable_key_payload."""
    import json
    from avcs.data.external_lerobot_converter import convert_file_to_lerobot_v3
    from avcs.train.overfit_check import run_phase3_overfit_check

    img_file = tmp_path / "ov_frame.png"
    img_file.write_bytes(_make_tiny_png_bytes(fill=(60, 110, 170)))
    raw_jsonl = tmp_path / "ov_drag_scroll.jsonl"
    raw_jsonl.write_text(
        json.dumps(
            {
                "episode_id": "ov_ep",
                "task_instruction": "Drag, scroll, and press hotkey",
                "steps": [
                    {"action": "drag", "coordinate": [0.2, 0.2], "end_coordinate": [0.7, 0.7], "image_path": str(img_file)},
                    {"action": "scroll", "coordinate": [0.5, 0.5], "scroll_delta": [0.0, -4.0], "image_path": str(img_file)},
                    {"action": "hotkey", "coordinate": [0.5, 0.5], "hotkey_ids": [29], "typed_text": "ctrl+c", "image_path": str(img_file)},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    shard_dir = tmp_path / "ov_shards"
    convert_file_to_lerobot_v3(
        input_path=raw_jsonl,
        output_dir=shard_dir,
        source="agentnet",
        license_name="mit",
        held_out_csv=None,
        video_mp4=False,
    )
    out_json = tmp_path / "ov_res.json"
    rep = run_phase3_overfit_check(
        [shard_dir],
        model_backend="gui_actor_3b",
        dry_run=True,
        steps=2,
        output_path=str(out_json),
        export_overlays_dir=None,
    )
    assert rep["overfit_samples"] == 3
    assert "payload_metrics" in rep
    assert rep["payload_metrics"]["drag_eval_samples"] == 1
    assert rep["payload_metrics"]["scroll_eval_samples"] == 1
