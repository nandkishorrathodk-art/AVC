"""Focused regression tests covering the 2026-12-26 full-stack audit fixes."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image


class _UnpicklablePayload:
    pass


def _load_script(rel_path: str, module_name: str):
    path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_oem_vk_compact_hid_roundtrip_and_zero_collision():
    from avcs.protocol.motor_context import (
        OEM_VK_TO_MODEL_HID,
        model_hid_to_vk,
        vk_to_model_hid,
    )
    from avcs.runtime.vla_engine import HID_VK_TO_KEY

    standard_vks = {k for k in HID_VK_TO_KEY if k not in OEM_VK_TO_MODEL_HID.values()}
    mapped_hids = set()
    for vk, hid in OEM_VK_TO_MODEL_HID.items():
        assert 0 <= hid < 128
        assert hid not in standard_vks
        assert hid not in mapped_hids
        mapped_hids.add(hid)
        assert vk_to_model_hid(vk) == hid
        assert model_hid_to_vk(hid) == vk
        assert hid in HID_VK_TO_KEY
    assert vk_to_model_hid(True) == -1
    assert model_hid_to_vk(False) == -1
    assert vk_to_model_hid(0xFF) == -1


def test_verifiable_reward_preserves_spatial_and_class_scales():
    from avcs.models.vla_cortex import VerifiableGUIRewardLoss

    torch.manual_seed(0)
    crit = VerifiableGUIRewardLoss(
        action_reward_weight=1.0,
        spatial_reward_weight=2.0,
        class_reward_scales={0: 3.0, 5: 1.0},
    )
    action_logits = torch.randn(4, 10, requires_grad=True)
    target_actions = torch.tensor([0, 0, 5, 5])
    pred_coords = torch.tensor([[0.1, 0.1], [0.9, 0.9], [0.5, 0.5], [0.5, 0.5]])
    target_bboxes = torch.tensor([
        [0.05, 0.05, 0.2, 0.2],
        [0.05, 0.05, 0.2, 0.2],
        [0.4, 0.4, 0.6, 0.6],
        [0.4, 0.4, 0.6, 0.6],
    ])
    out_hit = crit(action_logits, target_actions, pred_coords=pred_coords, target_bboxes=target_bboxes)
    bad_coords = torch.tensor([[0.95, 0.95]] * 4)
    out_miss = crit(action_logits, target_actions, pred_coords=bad_coords, target_bboxes=target_bboxes)
    assert not torch.isclose(out_hit["loss"], out_miss["loss"], atol=1e-4)

    crit_scaled = VerifiableGUIRewardLoss(
        action_reward_weight=1.0,
        spatial_reward_weight=0.0,
        class_reward_scales={0: 5.0, 5: 0.2},
    )
    crit_unscaled = VerifiableGUIRewardLoss(
        action_reward_weight=1.0,
        spatial_reward_weight=0.0,
        class_reward_scales={0: 1.0, 5: 1.0},
    )
    assert not torch.isclose(
        crit_scaled(action_logits, target_actions, pred_coords=pred_coords, target_bboxes=target_bboxes)["loss"],
        crit_unscaled(action_logits, target_actions, pred_coords=pred_coords, target_bboxes=target_bboxes)["loss"],
        atol=1e-4,
    )


def test_frozen_lora_dropout_and_temporal_residual_detach():
    from avcs.models.gui_actor_singlepass import (
        LoRALinear,
        MSGUIActorSinglePassVLA,
        prepare_qwen25vl_inputs,
    )

    base = torch.nn.Linear(8, 8)
    lora = LoRALinear(base, r=4, lora_alpha=8.0, lora_dropout=0.5)
    for p in lora.parameters():
        p.requires_grad_(False)
    host = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    host.backbone = lora
    host.train(True)
    assert lora.lora_dropout.training is False

    # Uncapped calls reset min_pixels/shortest_edge to 0 and reject 0 < max_pixels < 784.
    class _FakeIP:
        def __init__(self):
            self.min_pixels = 200704
            self.max_pixels = 501760
            self.size = {"shortest_edge": 200704, "longest_edge": 501760}

    class _FakeProc:
        def __init__(self):
            self.image_processor = _FakeIP()

        def apply_chat_template(self, conv, **kw):
            return "prompt"

        def __call__(self, **kw):
            return {"input_ids": torch.ones((1, 4), dtype=torch.long)}

    proc = _FakeProc()
    img = Image.new("RGB", (64, 64), (10, 20, 30))
    with pytest.raises(ValueError, match="784"):
        prepare_qwen25vl_inputs(proc, [img], ["click"], max_pixels=500)
    prepare_qwen25vl_inputs(proc, [img], ["click"], max_pixels=0)
    assert proc.image_processor.min_pixels == 0
    assert proc.image_processor.size["shortest_edge"] == 0

    # Spatial pointer residual gradients must not leak into query_proj when detached.
    from avcs.models.vla_cortex import RollingMemoryState

    model = MSGUIActorSinglePassVLA(
        dry_run=True, query_dim=16, backbone_hidden_dim=32, enable_rolling_kv=True,
        detach_action_from_backbone=True,
    )
    for p in model.query_proj.parameters():
        p.requires_grad_(True)
    mem_state = RollingMemoryState(max_history_steps=4)
    mem_state.step_summaries.append(torch.randn(1, 16))
    cur_q = torch.randn(1, 32)
    res = model._compute_temporal_pointer_residual(
        mem_state, 1, torch.device("cpu"), current_query=cur_q,
    )
    assert res is not None
    res.sum().backward()
    assert all(p.grad is None for p in model.query_proj.parameters())


def test_frontier_prototypes_guards_and_gradients():
    from avcs.models.event_memory import EventMemoryForest
    from avcs.models.gui_kv import GUIKVCompressor
    from avcs.models.incremental_patch_cache import IncrementalVisualPatchCache
    from avcs.models.predictive_action_cortex import (
        CPACSessionTracker,
        TopologicalPointerConsensus,
    )
    from avcs.models.stp_gui import STPTransitionModel

    # STP noise-free target encoder
    stp = STPTransitionModel(state_dim=16, hidden_dim=32, num_actions=10, dropout=0.5)
    stp.train()
    x = torch.randn(2, 16)
    assert torch.allclose(stp._encode_no_dropout(x), stp._encode_no_dropout(x))

    # GUIKVCompressor validates hidden_norms shape and uses per-head cosine novelty
    comp = GUIKVCompressor(keep_ratio=0.5, latest_frame_keep_ratio=1.0)
    k = torch.randn(1, 2, 10, 8)
    v = torch.randn(1, 2, 10, 8)
    with pytest.raises(ValueError, match="hidden_norms"):
        comp.compress_with_indices([(k, v)], [(0, 6)], hidden_norms=torch.ones(1, 3))

    # EventMemoryForest rejects non-finite vectors and preserves returned clone isolation
    em = EventMemoryForest(window_size=2, max_events=4)
    vec = torch.tensor([3.0, 4.0, 0.0, 0.0])
    em.push(vec, action_idx=0)
    em.push(torch.tensor([0.0, 1.0, 0.0, 0.0]), action_idx=1)
    em.push(torch.tensor([1.0, 0.0, 0.0, 0.0]), action_idx=2)  # archives vec into self.events
    with pytest.raises(ValueError):
        em.push(torch.tensor([float("nan"), 0.0, 0.0, 0.0]), action_idx=0)
    hits = em.retrieve(vec, top_k=1)
    assert len(hits) == 1
    hits[0]["embed"].zero_()
    assert float(em.retrieve(vec, top_k=1)[0]["embed"].norm().item()) > 0.5

    # IncrementalVisualPatchCache fails closed on non-finite frame without poisoning _prev_frame
    ipc = IncrementalVisualPatchCache(input_range="0_1")
    clean = torch.zeros(3, 28, 28)
    plan0 = ipc.plan(clean)
    assert plan0.full_recompute is True
    ipc.apply(plan0, torch.zeros(1, 1, 8))
    bad = clean.clone()
    bad[0, 0, 0] = float("nan")
    plan_bad = ipc.plan(bad)
    assert plan_bad.full_recompute is True and plan_bad.reason == "non_finite_frame"
    assert torch.isfinite(ipc._prev_frame).all()

    # TopologicalPointerConsensus has finite grad even when all spatial mass sits on one cell
    tpc = TopologicalPointerConsensus()
    probs = torch.zeros(1, 4, requires_grad=True)
    probs_in = probs + torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    out = tpc(probs_in, grid_hw=(2, 2))
    out.spatial_spread.sum().backward()
    assert torch.isfinite(probs.grad).all()

    # CPACSessionTracker enforces batch_size == 1 and outcome idempotency
    from avcs.models.predictive_action_cortex import LatentOutcomeWorldModel

    wm = LatentOutcomeWorldModel(state_dim=4, query_dim=4, hidden_dim=8)
    tracker = CPACSessionTracker(wm)
    with pytest.raises(ValueError, match="batch_size"):
        tracker.record_expectation("s1", torch.randn(2, 4), torch.randn(2, 4), 0)
    tracker.record_expectation("s1", torch.randn(1, 4), torch.randn(1, 4), 0)
    c1 = tracker.observe_outcome("s1", torch.randn(1, 4), 0.1)
    c2 = tracker.observe_outcome("s1", torch.randn(1, 4), 0.1)
    assert c1.has_prior_prediction is True
    assert c2.has_prior_prediction is True
    assert c1.consecutive_surprises == c2.consecutive_surprises
    assert c1.visual_stagnation_count == c2.visual_stagnation_count


def test_engine_causal_clip_ring_nan_logits_scroll_clamp_and_payload_fail_closed():
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    dummy = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    eng = FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=3)
    f1 = np.full((64, 64, 3), 10, dtype=np.uint8)
    f2 = np.full((64, 64, 3), 20, dtype=np.uint8)
    f3 = np.full((64, 64, 3), 30, dtype=np.uint8)

    with pytest.raises(ValueError, match="boolean"):
        eng.push_clip_frame("s1", f1, frame_seq=True)
    assert eng.push_clip_frame("s1", f1, frame_seq=1) == 1
    assert eng.push_clip_frame("s1", f3, frame_seq=3) == 2
    # Stale older frame_seq=2 must not append or rewind last_seq=3
    assert eng.push_clip_frame("s1", f2, frame_seq=2) == 2
    assert eng._session_clip_last_seq["s1"] == 3
    res_old = eng.act(f2, instruction="Click", session_id="s1", frame_seq=2)
    assert res_old["clip_frame_count"] == 1  # causal fail-closed, never leaks f3

    # NaN action_logits with attn_logits=None must overflow and drop action to wait
    class _NanActionModel(torch.nn.Module):
        def forward(self, x, **kw):
            return {
                "action_logits": torch.tensor([[float("nan")] + [0.0] * 9]),
                "attn_logits": None,
                "target_coords": torch.tensor([[0.5, 0.5]]),
            }

    eng_nan = FastVLAInferenceEngine(model=_NanActionModel(), precision="fp32")
    out_nan = eng_nan.act(f1, instruction="Click")
    assert out_nan["backbone_overflow"] is True
    assert out_nan["authorized"] is False
    assert out_nan["action"] == "wait"

    # Scroll clamp + empty drag + non-dict modifier_flags + missing trained payload
    class _PayloadModel(torch.nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode

        def forward(self, x, **kw):
            logits = torch.full((1, 10), -10.0)
            attn = torch.full((1, 4), -10.0)
            attn[0, 0] = 10.0
            if self.mode == "scroll_big":
                logits[0, 5] = 10.0
                return {"action_logits": logits, "attn_logits": attn, "target_coords": torch.tensor([[0.5, 0.5]]), "scroll_delta": torch.tensor([[50.0, -50.0]])}
            if self.mode == "scroll_zero":
                logits[0, 5] = 10.0
                return {"action_logits": logits, "attn_logits": attn, "target_coords": torch.tensor([[0.5, 0.5]]), "scroll_delta": torch.tensor([[0.0, 0.0]])}
            logits[0, 6] = 10.0
            return {"action_logits": logits, "attn_logits": attn, "target_coords": torch.tensor([[0.5, 0.5]]), "hid_code": torch.tensor([65]), "modifier_flags": ["bad"]}

    eng_big = FastVLAInferenceEngine(model=_PayloadModel("scroll_big"), precision="fp32", scroll_head_trained=True)
    assert eng_big.act(f1)["scroll_delta"] == [10, -10]
    eng_zero = FastVLAInferenceEngine(model=_PayloadModel("scroll_zero"), precision="fp32", scroll_head_trained=True)
    out_zero = eng_zero.act(f1)
    assert out_zero["authorized"] is False and out_zero["action"] == "wait"
    eng_key = FastVLAInferenceEngine(model=_PayloadModel("key"), precision="fp32", key_payload_trained=True)
    assert eng_key.act(f1)["keys"] == ["a"]


def test_h264_decoder_recovery_server_config_and_client_no_replay():
    from avcs.runtime import vla_server
    from avcs.runtime.video_stream import H264StreamDecoder, H264StreamEncoder
    from avcs.runtime.vla_client import VLAClient, _ServerReturnedError

    with H264StreamEncoder(64, 64, fps=15, codec="libx264rgb") as enc:
        nal1, _ = enc.encode_frame(np.full((64, 64, 3), 50, dtype=np.uint8), force_idr=True)
        nal2, _ = enc.encode_frame(np.full((64, 64, 3), 80, dtype=np.uint8))
    with H264StreamDecoder() as dec:
        rgb1, needs1 = dec.decode_access_unit(nal1, seq=1)
        assert rgb1 is not None and not needs1
        # Empty payload latches recovery
        rgb_e, needs_e = dec.decode_access_unit(b"", seq=2)
        assert rgb_e is None and needs_e and dec.synced_idr is False
        # Bool seq fails closed
        _, needs_b = dec.decode_access_unit(nal2, seq=True)  # type: ignore[arg-type]
        assert needs_b and dec.synced_idr is False

    # Server atomic config rejects bool / non-int / non-positive without partial update
    assert vla_server._parse_stream_config({"instruction": "ok", "width": 800}, "old", 640, 480) == ("ok", 800, 480)
    with pytest.raises(ValueError):
        vla_server._parse_stream_config({"instruction": "new", "width": True}, "old", 640, 480)
    with pytest.raises(ValueError):
        vla_server._parse_stream_config({"height": 0}, "old", 640, 480)
    with pytest.raises(ValueError):
        vla_server._decode_base64_image("not!valid!base64$$")

    # Client strips /ws/stream and does not replay HTTP on server JSON error
    assert VLAClient._strip_endpoint_suffixes("http://host:8000/ws/stream") == "http://host:8000"
    client = VLAClient("http://127.0.0.1:8000", use_websocket=True)
    http_called = {"n": 0}
    client._act_websocket = Mock(side_effect=_ServerReturnedError("server rejected"))  # type: ignore[method-assign]
    client._act_http = Mock(side_effect=lambda *a, **kw: http_called.__setitem__("n", http_called["n"] + 1))  # type: ignore[method-assign]
    with pytest.raises(_ServerReturnedError):
        client.act(np.zeros((32, 32, 3), dtype=np.uint8), "click")
    assert http_called["n"] == 0


def test_capability_hotkeys_motor_geometry_and_unsafe_ckpt_rejected(tmp_path: Path):
    from avcs.control.capability import CapabilityKernel, GroundingEvidence
    from avcs_sdk.rgb_capture import DesktopGeometry
    from avcs_sdk.run_live_agent import run_vla_check

    kernel = CapabilityKernel(granted_ops=["hotkey", "scroll", "left_click"])
    ev = GroundingEvidence(candidate_point_norm=(0.5, 0.5), peak_probability=0.95, active_query="go")
    assert not kernel.authorize(op="hotkey", query="go", evidence=ev, arguments={"keys": ["r", "windows"]}).allowed
    assert not kernel.authorize(op="hotkey", query="go", evidence=ev, arguments={"keys": ["del", "lctrl", "lalt"]}).allowed
    assert not kernel.authorize(op="scroll", query="go", evidence=ev, arguments={"scroll_delta": [True, 1]}).allowed
    # "click" and "left_click" remain distinct grant names
    assert kernel.authorize(op="left_click", query="go", evidence=ev).allowed
    assert not kernel.authorize(op="click", query="go", evidence=ev).allowed

    geo = DesktopGeometry(10, 20, 100, 200)
    assert geo.to_screen(1.0, 1.0) == (109, 219)

    # Non-weights_only pickle payload fails closed in run_vla_check
    ckpt = tmp_path / "bad.pt"
    torch.save({"obj": _UnpicklablePayload()}, ckpt)
    assert run_vla_check(checkpoint_path=str(ckpt)) == 1


def test_recorder_double_click_upgrade_and_lerobot_fixes(tmp_path: Path):
    from avcs.data.lerobot_v3 import (
        ContiguousEpisodeShardSampler,
        LeRobotV3TrajectoryEpisode,
        TrajectoryCleaner,
        normalize_open_source_action,
        ui_grounding_collate_fn,
    )
    from avcs.data.native_recorder import (
        ACTION_DOUBLE_CLICK,
        DisplayGeometry,
        PreActionFrameRingBuffer,
        RawInputActionAssembler,
        RawInputEvent,
        RecorderConfig,
    )

    ring = PreActionFrameRingBuffer(capacity=16)
    base = 100_000_000
    for i in range(4):
        ring.push_frame(np.full((80, 120, 3), 20 + i * 20, dtype=np.uint8), present_ns=base + i * 20_000_000)
    asm = RawInputActionAssembler(
        episode_id="ep_dc",
        geometry=DisplayGeometry(0, 0, 1000, 500, 1.0, True),
        ring_buffer=ring,
        config=RecorderConfig(min_drag_px=20.0),
    )
    asm.process_event(RawInputEvent(base + 15_000_000, "left_down", screen_xy=(100, 100)))
    asm.process_event(RawInputEvent(base + 18_000_000, "left_up", screen_xy=(100, 100)))
    asm.process_event(RawInputEvent(base + 30_000_000, "left_down", screen_xy=(100, 100)))
    asm.process_event(RawInputEvent(base + 33_000_000, "left_up", screen_xy=(100, 100)))
    assert [s.action_kind for s in asm.steps] == [ACTION_DOUBLE_CLICK]

    # drag_end rejected; press_key maps to hotkey (6)
    with pytest.raises(ValueError):
        normalize_open_source_action("drag_end")
    assert normalize_open_source_action("press_key") == 6

    # Anisotropic heatmap variance on non-square (16, 32)
    sample = {
        "image": torch.zeros(3, 16, 32),
        "query_str": "btn",
        "target_centroid": torch.tensor([0.5, 0.5]),
        "target_bbox": torch.tensor([0.4, 0.4, 0.6, 0.6]),
        "label": torch.tensor(1),
        "is_negative": False,
        "has_target": torch.tensor(1.0),
        "query_tokens": torch.zeros(8, dtype=torch.long),
    }
    collated = ui_grounding_collate_fn([sample], heatmap_size=(16, 32), sigma_cells=1.5)
    hm = collated["target_heatmap"][0]
    assert hm.shape == (16, 32) and pytest.approx(float(hm.sum().item()), abs=1e-4) == 1.0

    # Opposite scroll directions are not cancelled out during coalescing
    s1 = LeRobotV3TrajectoryEpisode("e1", 0, 0, 0, 0, 100, 100, action_kind=5, scroll_delta=(0.0, 3.0))
    s2 = LeRobotV3TrajectoryEpisode("e1", 1, 1, 10, 10, 100, 100, action_kind=5, scroll_delta=(0.0, -3.0))
    assert len(TrajectoryCleaner.coalesce_scrolling([s1, s2])) == 2

    # Sampler reshuffles episodes across epochs
    class _DS:
        samples = [{"episode_id": f"e{i // 2}"} for i in range(12)]

        def __len__(self):
            return len(self.samples)

    samp = ContiguousEpisodeShardSampler(_DS(), num_replicas=2, rank=0)
    idx0 = list(samp)
    samp.set_epoch(1)
    idx1 = list(samp)
    assert idx0 != idx1


def test_pointer_calibration_and_showdown_fail_closed(tmp_path: Path):
    from avcs.eval.pointer_calibration import evaluate_pointer_calibration
    from avcs.eval.showdown import BenchmarkSample, evaluate_sample, load_showdown_clicks_dev

    with pytest.raises(ValueError, match="num_bins"):
        evaluate_pointer_calibration([{"peak_probability": 0.8, "hit": True}], num_bins=0)
    res = evaluate_pointer_calibration([
        {"peak_probability": 0.9, "hit": np.bool_(True)},
        {"peak_probability": 0.2, "hit": False},
        {"peak_probability": 1.5, "hit": True},  # skipped out-of-range
        {"peak_probability": np.bool_(True), "hit": True},  # skipped bool score
    ])
    assert res["total"] == 2 and res["skipped_records"] == 2
    assert isinstance(res["true_pass_rate_wilson_95_ci"], list)

    csv_missing = tmp_path / "m.csv"
    csv_missing.write_text("id,instruction,x1,y1,x2,y2,width,height,image\n1,click,1,1,2,2,100,100,nope.jpg\n")
    with pytest.raises(FileNotFoundError):
        load_showdown_clicks_dev(str(csv_missing))

    class _BoomAgent:
        def step(self, obs, goal=""):
            assert obs.width == 640 and obs.height == 480
            raise RuntimeError("boom")

    sr = evaluate_sample(
        _BoomAgent(),
        BenchmarkSample("s1", "click", (1, 1, 5, 5), (3, 3), image_bytes=b"", canonical_size=(640, 480)),
    )
    assert sr.error == "boom"


def test_lora_guards_flag_and_patch_coords_cache(monkeypatch):
    from avcs.models import gui_actor_singlepass as sp

    base = torch.nn.Linear(4, 4, bias=False).half()
    calls = {"n": 0}
    orig_sanitize = sp._sanitize_fp16

    def _counting_sanitize(x, max_abs=32768.0):
        calls["n"] += 1
        return orig_sanitize(x, max_abs=max_abs)

    monkeypatch.setattr(sp, "_sanitize_fp16", _counting_sanitize)
    x = torch.ones((1, 4), dtype=torch.float16)

    lora_on = sp.LoRALinear(base, r=2, fp16_guards_enabled=True)
    _ = lora_on(x)
    assert calls["n"] == 1

    calls["n"] = 0
    lora_off = sp.LoRALinear(base, r=2, fp16_guards_enabled=False)
    _ = lora_off(x)
    assert calls["n"] == 0

    model = sp.MSGUIActorSinglePassVLA(dry_run=True, backbone_hidden_dim=64, query_dim=32)
    g1 = model._get_patch_coords_grid(4, 6, torch.device("cpu"))
    g2 = model._get_patch_coords_grid(4, 6, torch.device("cpu"))
    assert g1 is g2 and g1.shape == (24, 2)
    for gh in range(1, 20):
        model._get_patch_coords_grid(gh, 2, torch.device("cpu"))
    assert len(model._patch_coords_cache) <= 16


def test_stp_aux_uses_query_proj_not_slice():
    src = Path("kaggle/train_vla_gui_actor.py").read_text(encoding="utf-8")
    assert 'cur_stp_t is outputs.get("raw_pointer_hidden")' in src
    assert "q_proj(cur_stp_f.to(dtype=q_dtype)).float()" in src
    assert "max_replay_rows=max(2000, int(hf_samples))" in src
    assert "scroll_mask=((sub_actions == 5) & sub_act_active)" in src
    assert "drag_mask=((sub_actions == 4) & sub_act_active)" in src
    assert "key_mask=((sub_actions == 6) & sub_act_active)" in src


def test_anchor_precompute_sharding_and_zero_copy_pil():
    import importlib.util
    from PIL import Image
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    spec = importlib.util.spec_from_file_location("train_vla_gui_actor_shard", Path("kaggle/train_vla_gui_actor.py"))
    assert spec is not None and spec.loader is not None
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    class _MiniDS:
        def __init__(self) -> None:
            self.samples = [
                {"episode_id": f"ep{i}", "instruction": f"click {i}", "action_loss_mask": 0.0}
                for i in range(5)
            ] + [{"episode_id": "win", "instruction": "skip", "action_loss_mask": 1.0}]

        def __getitem__(self, idx: int):
            return {"image": torch.zeros((3, 8, 8))}

    class _MiniModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dry_run = True
            self.calls = 0

        def forward(self, img, queries=None):
            self.calls += 1
            base = float(int(queries[0].split()[-1]))
            return {
                "attn_logits": torch.tensor([[base, 0.0, 1.0]]),
                "patch_coords": torch.tensor([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]),
                "backbone_overflow": False,
            }

    ds = _MiniDS()
    with pytest.raises(ValueError, match="Invalid shard"):
        trainer.precompute_anchor_pointer_probs(_MiniModel(), ds, torch.device("cpu"), shard_rank=2, shard_world_size=2)

    m_full = _MiniModel()
    full = trainer.precompute_anchor_pointer_probs(m_full, ds, torch.device("cpu"))
    m0, m1 = _MiniModel(), _MiniModel()
    s0 = trainer.precompute_anchor_pointer_probs(m0, ds, torch.device("cpu"), shard_rank=0, shard_world_size=2)
    s1 = trainer.precompute_anchor_pointer_probs(m1, ds, torch.device("cpu"), shard_rank=1, shard_world_size=2)
    assert m_full.calls == 5 and m0.calls == 3 and m1.calls == 2
    assert set(s0).isdisjoint(s1)
    assert set(s0) | set(s1) == set(full)
    for k, v in full.items():
        assert torch.equal({**s0, **s1}[k], v)

    eng = FastVLAInferenceEngine(model=torch.nn.Linear(1, 1), precision="fp32")
    rgb = Image.new("RGB", (16, 12), (10, 20, 30))
    assert eng._to_native_pil(rgb) is rgb
    rgba = Image.new("RGBA", (16, 12), (10, 20, 30, 255))
    assert eng._to_native_pil(rgba).mode == "RGB"
