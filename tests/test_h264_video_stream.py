"""Tests for PyAV H.264 continuous live video streaming and /ws/stream."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("av")

from avcs.runtime.video_stream import (
    H264StreamDecoder,
    H264StreamEncoder,
    contains_h264_idr,
    pack_h264_packet,
    unpack_h264_packet,
)


def _synthetic_desktop_frame(step: int, w: int = 320, h: int = 200) -> np.ndarray:
    arr = np.full((h, w, 3), 24, dtype=np.uint8)
    arr[10:40, 10:w - 10] = [45, 70, 110]
    x = 20 + (step * 12) % (w - 80)
    arr[70:120, x : x + 50] = [230, 180, 70]
    return arr


@pytest.mark.parametrize("codec", ["libx264", "libx264rgb"])
def test_h264_encoder_decoder_roundtrip_and_odd_dims(codec: str) -> None:
    w, h = 321, 199  # odd dims verify padding/crop parity
    with H264StreamEncoder(w, h, fps=30, codec=codec, gop_size=30) as enc, H264StreamDecoder() as dec:
        for seq in range(1, 6):
            src = _synthetic_desktop_frame(seq, w=w, h=h)
            nal, is_key = enc.encode_frame(src)
            assert len(nal) > 0
            if seq == 1:
                assert is_key is True
                assert contains_h264_idr(nal) is True
            rec, needs_key = dec.decode_access_unit(nal, seq=seq, orig_wh=(w, h))
            assert needs_key is False
            assert rec is not None
            assert rec.shape == (h, w, 3)
            assert rec.dtype == np.uint8
            mse = float(np.mean((src.astype(np.float32) - rec.astype(np.float32)) ** 2))
            assert mse < 60.0


def test_h264_decoder_requests_pli_on_missing_idr_and_gap_then_recovers() -> None:
    w, h = 320, 200
    with H264StreamEncoder(w, h, fps=30, codec="libx264", gop_size=60) as enc, H264StreamDecoder() as dec:
        nal1, key1 = enc.encode_frame(_synthetic_desktop_frame(1, w, h))
        nal2, key2 = enc.encode_frame(_synthetic_desktop_frame(2, w, h))
        nal3, _ = enc.encode_frame(_synthetic_desktop_frame(3, w, h))
        nal4_idr, key4 = enc.encode_frame(_synthetic_desktop_frame(4, w, h), force_idr=True)
        assert key1 is True and key2 is False and key4 is True

        # Starting on a non-IDR P-frame must fail closed and request PLI.
        rec, needs_key = dec.decode_access_unit(nal2, seq=2, orig_wh=(w, h))
        assert rec is None and needs_key is True

        # Sync cleanly with IDR.
        rec1, needs_key = dec.decode_access_unit(nal1, seq=1, orig_wh=(w, h))
        assert rec1 is not None and needs_key is False

        # Skip seq=2 -> gap must trigger PLI until next IDR arrives.
        rec3, needs_key = dec.decode_access_unit(nal3, seq=3, orig_wh=(w, h))
        assert rec3 is None and needs_key is True

        # Recover cleanly on force_idr frame.
        rec4, needs_key = dec.decode_access_unit(nal4_idr, seq=4, orig_wh=(w, h))
        assert rec4 is not None and needs_key is False
        assert rec4.shape == (h, w, 3)


def test_pack_unpack_h264_packet_roundtrip() -> None:
    header = {"seq": 7, "instruction": "Click OK", "width": 320, "height": 200, "is_keyframe": True}
    payload = b"\x00\x00\x00\x01\x65abc"
    raw = pack_h264_packet(payload, header)
    parsed_hdr, parsed_nal = unpack_h264_packet(raw)
    assert parsed_hdr == header
    assert parsed_nal == payload


def test_ws_stream_endpoint_handles_pli_and_action_responses() -> None:
    from fastapi.testclient import TestClient
    from avcs.runtime import vla_server

    orig_handler = vla_server._custom_inference_handler
    vla_server.set_api_key(None)
    vla_server._custom_inference_handler = lambda img, inst, cw, ch: {
        "action": "left_click",
        "coordinate": [cw // 2, ch // 2],
        "peak_probability": 0.92,
        "authorized": True,
        "size_seen": [img.size[0], img.size[1]],
    }
    try:
        w, h = 320, 200
        with H264StreamEncoder(w, h, fps=30, codec="libx264", gop_size=60) as enc:
            nal1, k1 = enc.encode_frame(_synthetic_desktop_frame(1, w, h))
            nal2, k2 = enc.encode_frame(_synthetic_desktop_frame(2, w, h))
            nal3, _ = enc.encode_frame(_synthetic_desktop_frame(3, w, h))
            nal4, k4 = enc.encode_frame(_synthetic_desktop_frame(4, w, h), force_idr=True)
            assert k1 and not k2 and k4

            client = TestClient(vla_server.app)
            with client.websocket_connect("/ws/stream") as ws:
                # Non-IDR first packet -> PLI
                ws.send_bytes(pack_h264_packet(nal2, {"seq": 2, "width": w, "height": h, "is_keyframe": False}))
                pli1 = ws.receive_json()
                assert pli1["type"] == "pli" and pli1["action"] == "wait"

                # Sync IDR -> action response with H.264 telemetry
                ws.send_bytes(pack_h264_packet(nal1, {"seq": 1, "width": w, "height": h, "is_keyframe": True}))
                r1 = ws.receive_json()
                assert r1["stream_codec"] == "h264"
                assert r1["is_keyframe"] is True
                assert r1["h264_bytes"] == len(nal1)
                assert r1["action"] == "left_click"

                # Drop seq=2 and send seq=3 -> PLI
                ws.send_bytes(pack_h264_packet(nal3, {"seq": 3, "width": w, "height": h, "is_keyframe": False}))
                pli2 = ws.receive_json()
                assert pli2["type"] == "pli"

                # Force IDR recovery on seq=4 -> action response
                ws.send_bytes(pack_h264_packet(nal4, {"seq": 4, "width": w, "height": h, "is_keyframe": True}))
                r4 = ws.receive_json()
                assert r4["stream_codec"] == "h264"
                assert r4["action"] == "left_click"
    finally:
        vla_server._custom_inference_handler = orig_handler


def test_ws_stream_h264_seq_coalescing_and_motor_context_sync() -> None:
    from fastapi.testclient import TestClient
    from avcs.runtime import vla_server
    from avcs.runtime.vla_client import VLAClient

    assert VLAClient("http://127.0.0.1:8000/ws/act")._resolve_h264_ws_url().startswith("ws://127.0.0.1:8000/ws/stream?")
    assert VLAClient("https://host.example/ws/stream")._resolve_h264_ws_url().startswith("wss://host.example/ws/stream?")

    orig_handler = vla_server._custom_inference_handler
    vla_server.set_api_key(None)
    vla_server._custom_inference_handler = lambda img, inst, cw, ch: {
        "action": "left_click",
        "coordinate": [cw // 2, ch // 2],
        "peak_probability": 0.91,
        "authorized": True,
    }
    try:
        w, h = 320, 200
        with H264StreamEncoder(w, h, fps=30, codec="libx264rgb", gop_size=60) as enc:
            nal1, _ = enc.encode_frame(_synthetic_desktop_frame(1, w, h))
            nal2, _ = enc.encode_frame(_synthetic_desktop_frame(2, w, h))
            client = TestClient(vla_server.app)
            with client.websocket_connect("/ws/stream") as ws:
                # Sparse capture seq (10 -> 20) with contiguous h264_seq (1 -> 2) must NOT trigger PLI.
                ws.send_bytes(pack_h264_packet(nal1, {
                    "seq": 10, "h264_seq": 1, "width": w, "height": h, "is_keyframe": True,
                    "motor_context": {"seq": 0, "action": None, "cursor_xy": [0.5, 0.5], "resolved_seq": 0},
                }))
                r1 = ws.receive_json()
                assert r1["seq"] == 10
                assert r1["motor_context_seq"] == 0
                assert r1["resolved_seq"] == 0
                assert r1["resolve_before_next"] is True
                assert r1["stream_codec"] == "h264"

                ws.send_bytes(pack_h264_packet(nal2, {
                    "seq": 20, "h264_seq": 2, "width": w, "height": h, "is_keyframe": False,
                    "motor_context": {"seq": 10, "action": "left_click", "cursor_xy": [0.5, 0.5], "resolved_seq": 10},
                }))
                r2 = ws.receive_json()
                assert r2["seq"] == 20
                assert r2["motor_context_seq"] == 10
                assert r2["resolved_seq"] == 10
                assert r2["stream_skipped_during_action"] == 0
    finally:
        vla_server._custom_inference_handler = orig_handler


def test_run_live_agent_defaults_to_h264rgb_stream_codec(monkeypatch, tmp_path) -> None:
    from collections import Counter
    import json
    import time
    from unittest.mock import Mock
    from avcs.runtime.vla_client import VLAClient
    from avcs_sdk import run_live_agent
    from avcs_sdk.rgb_capture import PureRGBFrameCapture

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[8:45, 15:52] = 220
    stream = Mock(stats=Counter())
    stream.next_result.return_value = {
        "seq": 1, "frame": frame, "capture_monotonic": time.monotonic(),
        "response": {"action": "stop", "peak_probability": 0.95, "authorized": True},
    }
    start = Mock(return_value=stream)
    monkeypatch.setattr(VLAClient, "start_video_stream", start)
    monkeypatch.setattr(run_live_agent, "HandMotor", lambda: Mock())
    monkeypatch.setattr(run_live_agent, "is_kill_switch_pressed", lambda motor: (False, ""))
    monkeypatch.setattr(run_live_agent, "PureRGBFrameCapture", lambda **kw: PureRGBFrameCapture(fixture_frame=frame))
    monkeypatch.setattr(run_live_agent, "ensure_windows_dpi_awareness", lambda: "fixture")

    report_path = tmp_path / "h264_stream.json"
    run_live_agent.run_agent(
        "Stop cleanly", max_turns=1, continuous_video=True, base_url="http://127.0.0.1:8000",
        dry_run=True, overlay_dir=str(tmp_path), stream_report=report_path,
    )
    assert start.call_args.kwargs["stream_codec"] == "h264rgb"
    assert json.loads(report_path.read_text(encoding="utf-8"))["stream_codec"] == "h264rgb"


def test_ws_stream_clip_ring_dedupe_and_load_fast_engine_flags() -> None:
    from fastapi.testclient import TestClient
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.runtime import vla_server
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    # 1. Intermediate push_clip_frame dedupes matching frame_seq during act().
    dummy = MSGUIActorSinglePassVLA(dry_run=True, query_dim=32, backbone_hidden_dim=64)
    eng = FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=3)
    f1 = _synthetic_desktop_frame(1, 64, 64)
    f2 = _synthetic_desktop_frame(2, 64, 64)
    f3 = _synthetic_desktop_frame(3, 64, 64)
    assert eng.push_clip_frame("s_dedupe", f1, frame_seq=1) == 1
    assert eng.push_clip_frame("s_dedupe", f2, frame_seq=2) == 2
    assert eng.push_clip_frame("s_dedupe", f3, frame_seq=3) == 3
    assert eng.push_clip_frame("s_dedupe", f3, frame_seq=3) == 3  # duplicate push ignored
    res_d = eng.act(f3, instruction="Click", session_id="s_dedupe", frame_seq=3)
    assert res_d["clip_frame_count"] == 3
    assert len(eng._session_clip_frames["s_dedupe"]) == 3
    # Verify earliest pushed frame f1 was NOT evicted by a duplicate append of f3.
    first_px = eng._session_clip_frames["s_dedupe"][0].getpixel((0, 0))
    last_px = eng._session_clip_frames["s_dedupe"][2].getpixel((0, 0))
    assert first_px == tuple(int(c) for c in f1[0, 0])
    assert last_px == tuple(int(c) for c in f3[0, 0])

    # 2. End-to-end /ws/stream pushes decoded H.264 frames without double-appending.
    orig_handler = vla_server._custom_inference_handler
    orig_engine = vla_server._fast_engine
    vla_server.set_api_key(None)
    vla_server._custom_inference_handler = None
    vla_server.set_fast_engine(eng)
    try:
        w, h = 160, 120
        with H264StreamEncoder(w, h, fps=30, codec="libx264rgb", gop_size=60) as enc:
            nal1, _ = enc.encode_frame(_synthetic_desktop_frame(1, w, h))
            nal2, _ = enc.encode_frame(_synthetic_desktop_frame(2, w, h))
            client = TestClient(vla_server.app)
            with client.websocket_connect("/ws/stream?session_id=ws_clip_t") as ws:
                ws.send_bytes(pack_h264_packet(nal1, {
                    "seq": 100, "h264_seq": 1, "width": w, "height": h, "is_keyframe": True,
                }))
                r1 = ws.receive_json()
                assert r1["clip_frame_count"] == 1
                assert r1["latest_frame_anchored"] is True
                ws.send_bytes(pack_h264_packet(nal2, {
                    "seq": 101, "h264_seq": 2, "width": w, "height": h, "is_keyframe": False,
                }))
                r2 = ws.receive_json()
                assert r2["clip_frame_count"] == 2
                assert len(eng._session_clip_frames["ws_clip_t"]) == 2

        # 3. load_fast_vla_engine forwards clip flags cleanly.
        loaded = vla_server.load_fast_vla_engine(
            dry_run=True,
            clip_frames=3,
            clip_history_max_pixels=50176,
            enable_clip_kv_compression=True,
            clip_kv_keep_ratio=0.4,
        )
        assert loaded.clip_frames == 3
        assert loaded.clip_history_max_pixels == 50176
        assert loaded.enable_clip_kv_compression is True
        assert loaded.clip_kv_keep_ratio == 0.4
        assert loaded._clip_kv_compressor is not None
    finally:
        vla_server._custom_inference_handler = orig_handler
        vla_server.set_fast_engine(orig_engine)


def test_ws_stream_malformed_config_returns_wait_without_closing_socket() -> None:
    from fastapi.testclient import TestClient
    from avcs.runtime import vla_server

    vla_server.set_api_key(None)
    client = TestClient(vla_server.app)
    with client.websocket_connect("/ws/stream") as ws:
        for bad in (
            "[1, 2, 3]",
            '{"type": "config", "width": "abc"}',
            '{"type": "config", "width": true}',
            '{"type": "config", "height": -5}',
        ):
            ws.send_text(bad)
            resp = ws.receive_json()
            assert resp["action"] == "wait"
            assert resp["authorized"] is False
            assert resp["stream_codec"] == "h264"
            assert "error" in resp

        # Socket stays alive and accepts valid config afterwards.
        ws.send_text('{"type": "config", "width": 1280, "height": 720, "instruction": "ok"}')
        ok = ws.receive_json()
        assert ok == {"status": "configured", "stream_codec": "h264"}
