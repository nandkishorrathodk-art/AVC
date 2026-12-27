"""Tests for offline corpus cleaner, v7 grounding anchors/preset, and /ws/stream barge-in cancel."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _load_module(rel_path: str, name: str):
    path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_clean_windows_corpus_merges_dblclick_collapses_win_repeats_and_protects_raw(tmp_path: Path):
    from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode

    cleaner = _load_module("scripts/clean_windows_corpus.py", "avcs_clean_windows_corpus")
    steps = [
        LeRobotV3TrajectoryEpisode("e1", 0, 1, 100_000_000, 102_000_000, 1920, 1200, action_kind=0, target_xy=(0.5, 0.5)),
        LeRobotV3TrajectoryEpisode("e1", 1, 2, 120_000_000, 220_000_000, 1920, 1200, action_kind=2, target_xy=(0.501, 0.5)),
        LeRobotV3TrajectoryEpisode("e1", 2, 3, 300_000_000, 310_000_000, 1920, 1200, action_kind=6, typed_text="win"),
        LeRobotV3TrajectoryEpisode("e1", 3, 4, 350_000_000, 360_000_000, 1920, 1200, action_kind=6, typed_text="win"),
        LeRobotV3TrajectoryEpisode(
            "e1", 4, 5, 400_000_000, 410_000_000, 1920, 1200, action_kind=3,
            cursor_pre_xy=(0.1, 0.1), target_xy=(0.2, 0.2),
        ),
        LeRobotV3TrajectoryEpisode(
            "e1", 5, 6, 500_000_000, 510_000_000, 1920, 1200, action_kind=4,
            cursor_pre_xy=(0.4, 0.4), target_xy=(0.6, 0.6), drag_trajectory_xy=[(0.4, 0.4), (0.6, 0.6)],
        ),
        LeRobotV3TrajectoryEpisode("e1", 6, 7, 600_000_000, 610_000_000, 1920, 1200, action_kind=5, scroll_delta=(0.0, -10.0)),
    ]
    cleaned, stats = cleaner.clean_episode(steps)
    assert stats["merged_left_into_double_click"] == 1
    assert stats["dropped_win_key_repeats"] == 1
    assert stats["drag_zero_pre_dist"] == 1
    assert stats["drag_zero_pre_dist_with_prior_move"] == 1
    assert stats["clipped_scrolls"] == 1
    assert [s.action_kind for s in cleaned] == [2, 6, 3, 4, 5]
    assert [s.step_index for s in cleaned] == [0, 1, 2, 3, 4]
    # Upgraded double_click keeps click 1's pre-action frame metadata
    assert cleaned[0].video_frame_index == 1
    assert cleaned[0].frame_present_ns == 100_000_000
    assert cleaned[0].target_xy == (0.501, 0.5)

    with pytest.raises(ValueError, match="differ"):
        cleaner.audit_and_clean_corpus(tmp_path, output_dir=tmp_path)

    # Verify Parquet rewrite preserves video_relpath and drops empty image_b64 regression.
    import pyarrow as pa
    import pyarrow.parquet as pq

    src_root = tmp_path / "raw_in"
    ep_dir = src_root / "demo_10"
    (ep_dir / "data" / "chunk-000").mkdir(parents=True)
    raw_rows = [
        {
            "episode_id": "ep_v",
            "step_index": 0,
            "video_frame_index": 0,
            "frame_present_ns": 100_000_000,
            "frame_verified_ns": 100_500_000,
            "action_event_ns": 103_000_000,
            "screen_width": 1920,
            "screen_height": 1200,
            "dpi_scale": 1.5,
            "os_platform": "windows",
            "task_instruction": "open app",
            "subgoal_instruction": "",
            "cursor_pre_xy": [0.5, 0.5],
            "action_kind": 0,
            "target_xy": [0.5, 0.5],
            "drag_trajectory_xy": [],
            "scroll_delta": [0.0, 0.0],
            "hotkey_ids": [],
            "typed_text": "",
            "pixel_diff_ratio": 0.1,
            "is_recovery_step": False,
            "task_success": True,
            "video_relpath": "videos/chunk-000/ep_v.mp4",
        },
        {
            "episode_id": "ep_v",
            "step_index": 1,
            "video_frame_index": 1,
            "frame_present_ns": 120_000_000,
            "frame_verified_ns": 120_500_000,
            "action_event_ns": 200_000_000,
            "screen_width": 1920,
            "screen_height": 1200,
            "dpi_scale": 1.5,
            "os_platform": "windows",
            "task_instruction": "open app",
            "subgoal_instruction": "",
            "cursor_pre_xy": [0.5, 0.5],
            "action_kind": 2,
            "target_xy": [0.501, 0.5],
            "drag_trajectory_xy": [],
            "scroll_delta": [0.0, 0.0],
            "hotkey_ids": [],
            "typed_text": "",
            "pixel_diff_ratio": 0.2,
            "is_recovery_step": False,
            "task_success": True,
            "video_relpath": "videos/chunk-000/ep_v.mp4",
        },
    ]
    pq.write_table(pa.Table.from_pylist(raw_rows), ep_dir / "data" / "chunk-000" / "file-000.parquet")
    out_root = tmp_path / "cleaned_out"
    cleaner.audit_and_clean_corpus(src_root, output_dir=out_root, check_showdown=False)
    out_table = pq.read_table(out_root / "demo_10" / "data" / "chunk-000" / "file-000.parquet")
    out_rows = out_table.to_pylist()
    assert len(out_rows) == 1
    assert out_rows[0]["action_kind"] == 2
    assert out_rows[0]["video_relpath"] == "videos/chunk-000/ep_v.mp4"
    assert out_rows[0]["frame_present_ns"] == 100_000_000
    assert out_rows[0]["video_frame_index"] == 0
    assert out_rows[0]["target_xy"] == [0.501, 0.5]
    assert "image_b64" not in out_table.column_names


def test_pointer_anchor_kl_and_native_png_replay_encoding():
    import io

    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    trainer = _load_module("kaggle/train_vla_gui_actor.py", "avcs_train_vla_gui_actor_v7")
    logits = torch.tensor([1.0, 2.0, 0.5, 99.0])
    pc = torch.tensor([[0.1, 0.1], [0.5, 0.5], [0.8, 0.8], [-1.0, -1.0]])
    anchor = torch.softmax(logits[:3], dim=-1)
    anchor_padded = torch.cat([anchor, torch.tensor([0.0])])
    # Exact match gives ~0 KL even with padded patch carrying huge bogus logit
    kl_zero = trainer.compute_pointer_anchor_kl_loss(logits, anchor_padded, pc)
    assert float(kl_zero.item()) < 1e-5
    shifted = torch.tensor([4.0, -1.0, 0.5, 99.0])
    kl_pos = trainer.compute_pointer_anchor_kl_loss(shifted, anchor_padded, pc)
    assert float(kl_pos.item()) > 0.5

    # Precompute anchor pointer probabilities cleanly on dry-run model
    model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)

    class _MiniDS:
        samples = [
            {"episode_id": "hf1", "instruction": "Click OK", "action_loss_mask": 0.0},
            {"episode_id": "w1", "instruction": "Win step", "action_loss_mask": 1.0},
        ]

        def __getitem__(self, idx):
            return {"image": torch.zeros(3, 64, 64)}

    cache = trainer.precompute_anchor_pointer_probs(model, _MiniDS(), torch.device("cpu"))
    assert "hf1::Click OK" in cache
    assert "w1::Win step" not in cache
    assert cache["hf1::Click OK"].dtype == torch.float16

    # hf_preserve_native_res stores lossless PNG bytes without downscaling
    ds = trainer.GroundingDataset.__new__(trainer.GroundingDataset)
    ds.target_size = (200, 320)
    ds.preserve_aspect = False
    ds.hf_preserve_native_res = True
    ds.leakage_filtered_count = 0
    ds._is_held_out_leakage = lambda _: False
    rgb = Image.new("RGB", (640, 400), (12, 34, 56))
    packed = ds._encode_pil_grounding_sample(rgb, "k1", "Click save button", [10, 20, 40, 50])
    assert packed is not None
    assert packed["image_bytes"].startswith(b"\x89PNG")
    with Image.open(io.BytesIO(packed["image_bytes"])) as decoded:
        assert decoded.size == (640, 400)


def test_step4_v7_profile_builds_valid_flags():
    runner = _load_module("kaggle/run_step4_windows_stage2.py", "avcs_run_step4_v7")
    cfg, opts = runner.build_step4_training_options({"AVCS_STEP4_PROFILE": "v7"})
    assert cfg["normalize_masked_loss"] is True
    assert cfg["enable_stp_aux"] is True
    assert cfg["weight_stp_aux"] == pytest.approx(0.25)
    assert cfg["temporal_residual_decay"] == pytest.approx(0.6)
    assert cfg["windows_bbox_half_width"] == pytest.approx(0.015)
    assert cfg["weight_pointer_kl"] == pytest.approx(0.25)
    assert cfg["hf_preserve_native_res"] is True
    for flag in (
        "--normalize-masked-loss",
        "--enable-stp-aux",
        "--windows-bbox-half-width",
        "--weight-pointer-kl",
        "--hf-preserve-native-res",
    ):
        assert flag in opts


def test_ws_stream_barge_in_cancel_server_and_client():
    from fastapi.testclient import TestClient

    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.runtime import vla_server
    from avcs.runtime.video_stream import H264StreamEncoder, pack_h264_packet
    from avcs.runtime.vla_client import ContinuousVLAFrameStream
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    dummy = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    eng = FastVLAInferenceEngine(model=dummy, precision="fp32")
    orig_handler = vla_server._custom_inference_handler
    orig_engine = vla_server._fast_engine
    vla_server.set_api_key(None)
    vla_server._custom_inference_handler = None
    vla_server.set_fast_engine(eng)
    try:
        w, h = 128, 96
        with H264StreamEncoder(w, h, fps=30, codec="libx264rgb", gop_size=60) as enc:
            nal1, _ = enc.encode_frame(np.full((h, w, 3), 25, dtype=np.uint8), force_idr=True)
            nal2, _ = enc.encode_frame(np.full((h, w, 3), 85, dtype=np.uint8))
        client = TestClient(vla_server.app)
        with client.websocket_connect("/ws/stream?session_id=barge_t") as ws:
            ws.send_json({"type": "cancel", "through_seq": True})
            err = ws.receive_json()
            assert "error" in err and err["authorized"] is False

            ws.send_json({"type": "cancel", "through_seq": 5})
            ack = ws.receive_json()
            assert ack["type"] == "cancelled" and ack["through_seq"] == 5

            ws.send_bytes(pack_h264_packet(nal1, {"seq": 3, "h264_seq": 1, "width": w, "height": h, "is_keyframe": True}))
            r_cancel = ws.receive_json()
            assert r_cancel["cancelled"] is True
            assert r_cancel["authorized"] is False
            assert r_cancel["action"] == "wait"

            ws.send_bytes(pack_h264_packet(nal2, {"seq": 6, "h264_seq": 2, "width": w, "height": h, "is_keyframe": False}))
            r_ok = ws.receive_json()
            assert r_ok.get("seq") == 6
            assert r_ok.get("cancelled") is not True
    finally:
        vla_server._custom_inference_handler = orig_handler
        vla_server.set_fast_engine(orig_engine)

    # Unit check client cancel_pending() drains stale queued responses and sends cancel frame.
    import queue
    import threading

    sent: list[str] = []
    stream = ContinuousVLAFrameStream.__new__(ContinuousVLAFrameStream)
    stream._latest_lock = threading.Lock()
    stream._sequence = 10
    stream._cancelled_through_seq = 0
    stream._pending_decision = (7, 1.0)
    stream._latest_capture = (9, np.zeros((4, 4, 3), dtype=np.uint8), 1.0, None)
    stream._capture_now = threading.Event()
    stream._send_now = threading.Event()
    stream._result_queue = queue.Queue(maxsize=4)
    stream._result_queue.put_nowait({"seq": 7, "response": {"action": "left_click"}})
    stream._metadata_lock = threading.Lock()
    stream._metadata = {6: (b"", 1.0, 4, 4, None), 11: (b"", 1.0, 4, 4, None)}
    stream._stats_lock = threading.Lock()
    stream._stats = {"barge_in_cancels": 0}
    stream._is_h264 = True
    stream._send_lock = threading.Lock()
    stream._ws = type("_WS", (), {"send": lambda _self, s: sent.append(s)})()
    cutoff = stream.cancel_pending(8)
    assert cutoff == 8
    assert stream._pending_decision is None
    assert stream._latest_capture is not None and stream._latest_capture[0] == 9
    assert stream._result_queue.empty()
    assert 6 not in stream._metadata and 11 in stream._metadata
    assert '"type": "cancel"' in sent[0] and '"through_seq": 8' in sent[0]
    assert stream.cancel_pending(9) == 9
    assert stream._latest_capture is None
