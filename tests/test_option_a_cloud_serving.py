"""Tests for Option A Cloud GPU VLA serving, API-key auth, and feasibility sweep."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import threading
from unittest import mock

from fastapi.testclient import TestClient
import numpy as np
import pytest

from avcs.runtime import vla_server
from avcs.runtime.turbo_jpeg import encode_turbo_jpeg
from avcs.runtime.vla_client import VLAClient
from benchmarks.bench_cloud_gpu_option_a import run_option_a_sweep


@pytest.fixture(autouse=True)
def _reset_vla_server_state():
    prev_handler = vla_server._custom_inference_handler
    prev_engine = vla_server.get_fast_engine()
    prev_key = vla_server._configured_api_key
    vla_server.set_inference_handler(None)
    vla_server.set_fast_engine(None)
    vla_server.set_api_key(None)
    yield
    vla_server.set_inference_handler(prev_handler)
    vla_server.set_fast_engine(prev_engine)
    vla_server.set_api_key(prev_key)


def _sample_b64_jpeg() -> str:
    arr = np.full((64, 64, 3), 220, dtype=np.uint8)
    arr[16:48, 16:48] = (20, 90, 180)
    return base64.b64encode(encode_turbo_jpeg(arr, quality=75)).decode("ascii")


def test_vla_server_api_key_protects_http_and_ws() -> None:
    vla_server.set_api_key("secret-option-a-token")
    vla_server.set_inference_handler(
        lambda img, inst, w, h: {
            "action": "left_click",
            "coordinate": [32, 32],
            "peak_probability": 0.92,
            "authorized": True,
        }
    )
    client = TestClient(vla_server.app)

    health = client.get("/health").json()
    assert health["auth_enabled"] is True

    payload = {
        "instruction": "Click item",
        "image_base64": _sample_b64_jpeg(),
        "width": 64,
        "height": 64,
        "seq": 1,
    }
    assert client.post("/act", json=payload).status_code == 401
    assert client.post("/act", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401

    ok_x = client.post("/act", json=payload, headers={"X-API-Key": "secret-option-a-token"})
    assert ok_x.status_code == 200
    assert ok_x.json()["action"] == "left_click"

    ok_bearer = client.post(
        "/act",
        json=payload,
        headers={"Authorization": "Bearer secret-option-a-token"},
    )
    assert ok_bearer.status_code == 200

    # WebSocket without auth closes with 1008
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/act"):
            pass

    # WebSocket with valid X-API-Key succeeds
    raw_jpeg = base64.b64decode(payload["image_base64"])
    with client.websocket_connect(
        "/ws/act?instruction=Click+item&width=64&height=64",
        headers={"X-API-Key": "secret-option-a-token"},
    ) as ws:
        ws.send_bytes(raw_jpeg)
        resp = ws.receive_json()
        assert resp["action"] == "left_click"
        assert resp["coordinate"] == [32, 32]


def test_stream_codec_preserves_shape_and_rgb(monkeypatch):
    from avcs.runtime import turbo_jpeg as codec

    frame = np.full((48, 72, 3), (221, 78, 42), dtype=np.uint8)
    if codec.simplejpeg is not None:
        with mock.patch.object(codec.Image, "fromarray", side_effect=AssertionError("slow fallback")):
            encoded = codec.encode_turbo_jpeg(frame)
            rgb = codec.decode_turbo_jpeg_to_numpy(encoded)
        np.testing.assert_allclose(rgb, frame, atol=3)
    monkeypatch.setattr(codec, "simplejpeg", None)
    rgb = codec.decode_turbo_jpeg_to_numpy(codec.encode_turbo_jpeg(frame))
    np.testing.assert_allclose(rgb, frame, atol=3)


def test_stream_skips_old_frames_before_decode_and_wakes_on_failure():
    import queue
    import time
    from avcs.runtime.vla_client import ContinuousVLAFrameStream

    stream = object.__new__(ContinuousVLAFrameStream)
    stream._result_queue = queue.Queue()
    stream._error_lock = threading.Lock()
    stream._latest_lock = threading.Lock()
    stream._stats_lock = threading.Lock()
    stream._stats = {"responses_before_motor_completion": 0}
    stream._stop = threading.Event()
    stream._error = None
    stream.max_action_age_ms = 500
    stream._last_motor_completion = time.monotonic() - 0.01
    stream._pending_decision = None
    stream._result_queue.put({
        "capture_monotonic": stream._last_motor_completion - 0.01,
        "response": {}, "_source_jpeg": b"must never be decoded",
    })
    stream._result_queue.put({
        "capture_monotonic": time.monotonic(), "response": {"action": "stop"},
        "_source_jpeg": encode_turbo_jpeg(np.zeros((32, 56, 3), dtype=np.uint8)),
    })
    result = stream.next_result(timeout=1)
    assert result["frame"].shape == (32, 56, 3)
    assert stream._stats["responses_before_motor_completion"] == 1
    stream._error = ConnectionError("closed")
    with pytest.raises(RuntimeError, match="closed"):
        stream.next_result(timeout=1)


def test_websocket_coalesces_pending_frames_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    inference_started = threading.Event()
    release_inference = threading.Event()
    decoded = []

    def decode(encoded):
        decoded.append(encoded[-1])
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def infer(*args):
        if len(decoded) == 1:
            inference_started.set()
            if not release_inference.wait(5):
                raise TimeoutError("Burst probe did not release inference")
        return {"action": "wait", "latency_ms": 0.0, "authorized": False}

    def packet(seq):
        header = json.dumps({"seq": seq}).encode()
        return len(header).to_bytes(4, "big") + header + bytes([0xFF, 0xD8, seq])

    monkeypatch.setattr(vla_server, "decode_turbo_jpeg", decode)
    monkeypatch.setattr(vla_server, "run_inference_with_prefill", infer)
    with TestClient(vla_server.app).websocket_connect("/ws/act") as ws:
        ws.send_bytes(packet(1))
        try:
            assert inference_started.wait(5)
            for seq in range(2, 9):
                ws.send_bytes(packet(seq))
            ws.send_json({"type": "config", "instruction": "Keep waiting"})
            assert ws.receive_json()["status"] == "configured"
        finally:
            release_inference.set()
        assert ws.receive_json()["seq"] == 1
        latest = ws.receive_json()
        assert latest["seq"] == 8
        assert latest["stream_frames_coalesced"] == 6
        assert latest["stream_pending_ms"] >= 0
        assert decoded == [1, 8]


def test_vla_client_attaches_api_key_headers() -> None:
    client = VLAClient(server_url="http://localhost:8000", use_websocket=False, api_key="cli-secret-123")
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    captured_headers = {}

    def fake_urlopen(req, timeout=15.0):
        captured_headers.update({k.lower(): v for k, v in req.header_items()})
        resp = mock.MagicMock()
        resp.read.return_value = json.dumps({"action": "wait", "coordinate": None, "latency_ms": 1.0}).encode("utf-8")
        resp.__enter__.return_value = resp
        return resp

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = client.act(frame, instruction="Wait")

    assert res["action"] == "wait"
    assert captured_headers.get("x-api-key") == "cli-secret-123"
    assert captured_headers.get("authorization") == "Bearer cli-secret-123"


def test_streamed_model_observes_only_completed_motor_actions() -> None:
    import torch
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    class Probe(torch.nn.Module):
        generate_calls = 0
        query_proj = None
        enable_rolling_kv = True

        def __init__(self):
            super().__init__()
            self.contexts = []

        def forward(self, images, *, prev_actions, cursor_pre_xy, **kwargs):
            self.contexts.append((prev_actions.item(), cursor_pre_xy.tolist()[0]))
            return {
                "action_type": "left_click",
                "target_coords": torch.tensor([[0.25, 0.75]]),
                "attn_logits": torch.tensor([[10.0, 0.0]]),
            }

    probe = Probe()
    engine = FastVLAInferenceEngine(model=probe, enable_rolling_kv=True, device="cpu")
    engine.checkpoint_loaded = True  # exercise the production path with a deterministic model
    vla_server.set_fast_engine(engine)
    jpeg = base64.b64decode(_sample_b64_jpeg())
    initial = {"action": None, "cursor_xy": [0.5, 0.5], "seq": 0}
    clicked = {"action": "left_click", "cursor_xy": [0.25, 0.75], "seq": 2}
    with TestClient(vla_server.app).websocket_connect("/ws/act") as ws:
        for seq, context in enumerate([initial, initial, clicked, clicked], 1):
            header = json.dumps({"seq": seq, "motor_context": context}).encode()
            ws.send_bytes(len(header).to_bytes(4, "big") + header + jpeg)
            response = ws.receive_json()
            assert response["action"] == "left_click"
            assert response["motor_context_seq"] == context["seq"]
        for invalid in (dict(clicked, seq=5), dict(clicked, cursor_xy=[float("nan"), 0.0])):
            ws.send_json({"seq": 5, "motor_context": invalid, "image_base64": _sample_b64_jpeg()})
            refused = ws.receive_json()
            assert refused["seq"] == 5 and refused["action"] == "wait" and not refused["authorized"]
    assert probe.contexts == [(10, [0.5, 0.5])] * 2 + [(0, [0.25, 0.75])] * 2
    assert not engine._session_cursors


def test_server_waits_for_local_resolution_before_decoding_more_actions(monkeypatch):
    decoded, contexts = [], []

    def decode(packet):
        decoded.append(packet[-1])
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def infer(*args):
        context = args[-1]
        contexts.append((context.seq, context.action))
        return {"action": "left_click", "authorized": True, "peak_probability": 0.9}

    monkeypatch.setattr(vla_server, "decode_turbo_jpeg", decode)
    monkeypatch.setattr(vla_server, "run_inference_with_prefill", infer)

    def packet(seq, resolved, completed=0):
        header = json.dumps({"seq": seq, "motor_context": {
            "seq": completed, "action": "left_click" if completed else None,
            "cursor_xy": [0.5, 0.5], "resolved_seq": resolved,
        }}).encode()
        return len(header).to_bytes(4, "big") + header + bytes([0xFF, 0xD8, seq])

    with TestClient(vla_server.app).websocket_connect("/ws/act") as ws:
        ws.send_bytes(packet(1, 0))
        assert ws.receive_json()["resolve_before_next"]
        ws.send_bytes(packet(2, 0))
        # A local refusal resolves the proposal without changing motor history.
        ws.send_bytes(packet(3, 1))
        skipped = ws.receive_json()
        assert skipped["seq"] == 3 and skipped["motor_context_seq"] == 0
        assert skipped["stream_frames_coalesced"] + skipped["stream_skipped_during_action"] == 1
        for invalid in (True, -1, 4, 2.5):
            ws.send_bytes(packet(4, invalid))
            assert ws.receive_json()["authorized"] is False
        ws.send_bytes(packet(5, 3, 3))
        confirmed = ws.receive_json()
        assert confirmed["motor_context_seq"] == confirmed["resolved_seq"] == 3
    assert decoded == [1, 3, 5]
    assert contexts == [(0, None), (0, None), (3, "left_click")]


def test_vla_server_cli_refuses_non_loopback_without_api_key() -> None:
    with pytest.raises(SystemExit, match="Refusing to bind non-loopback host"):
        vla_server.cli_main(["--host", "0.0.0.0", "--port", "8000"])


def test_load_fast_vla_engine_dry_run_registers_server_health() -> None:
    engine = vla_server.load_fast_vla_engine(
        checkpoint_path=None,
        model_backend="gui_actor_3b",
        device="cpu",
        max_pixels=214032,
        dry_run=True,
    )
    assert vla_server.get_fast_engine() is engine
    client = TestClient(vla_server.app)
    health = client.get("/health").json()
    assert health["has_fast_engine"] is True
    assert health["max_pixels"] == 214032
    assert health["model_backend"] == "gui_actor_3b"


def test_option_a_sweep_dry_run_generates_structured_report(tmp_path: Path) -> None:
    out_json = tmp_path / "option_a_sweep.json"
    report = run_option_a_sweep(
        device="cpu",
        dtypes=("auto",),
        compile_modes=(False,),
        pixel_budgets=(105840, 214032),
        warmup_steps=1,
        measure_steps=3,
        ws_steps=2,
        eval_limit=0,
        dry_run=True,
        output_path=str(out_json),
    )
    assert out_json.is_file()
    assert report["dry_run"] is True
    assert len(report["results"]) == 2
    assert report["results"][0]["max_pixels"] == 105840
    assert report["results"][1]["max_pixels"] == 214032
    assert report["results"][0]["ws_server_p50_ms"] is not None
    assert report["results"][0]["warm_p95_ms"] > 0.0


def test_p0_vla_engine_fails_closed_on_missing_attn_and_nan_coords() -> None:
    import torch
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    class _NoAttnModel(torch.nn.Module):
        def forward(self, images, **kwargs):
            b = images.shape[0]
            logits = torch.full((b, 10), -10.0)
            logits[:, 0] = 10.0  # left_click
            return {"action_logits": logits, "target_coords": torch.tensor([[0.5, 0.5]] * b)}

    eng = FastVLAInferenceEngine(model=_NoAttnModel(), precision="fp32")
    eng.checkpoint_loaded = True
    out = eng.act(np.zeros((64, 64, 3), dtype=np.uint8), instruction="Click OK")
    assert out["action"] == "wait"
    assert out["authorized"] is False
    assert out["peak_probability"] == 0.0

    class _NaNCoordModel(torch.nn.Module):
        def forward(self, images, **kwargs):
            b = images.shape[0]
            logits = torch.full((b, 10), -10.0)
            logits[:, 3] = 10.0  # mouse_move
            attn = torch.full((b, 1, 4), -10.0)
            attn[:, 0, 0] = 10.0
            return {
                "action_logits": logits,
                "attn_logits": attn,
                "target_coords": torch.tensor([[float("nan"), 0.5]] * b),
            }

    eng_nan = FastVLAInferenceEngine(model=_NaNCoordModel(), precision="fp32")
    out_nan = eng_nan.act(np.zeros((64, 64, 3), dtype=np.uint8), instruction="Move mouse")
    assert out_nan["action"] == "wait"
    assert out_nan["authorized"] is False
    assert out_nan["coordinate"] is None


def test_engine_keeps_exact_motor_floor_and_corner_neighborhood() -> None:
    import torch
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    class Probe(torch.nn.Module):
        action = "hotkey"
        overflow = False
        probs = torch.tensor([[0.74999988, 0.1, 0.05, 0.1, 0.0, 0.00000012]])

        def forward(self, images, **kwargs):
            return {
                "action_type": self.action, "attn_logits": self.probs.log(),
                "backbone_overflow": self.overflow,
                "attn_probs": self.probs, "grid_hw": (2, 3),
                "target_coords": torch.tensor([[0.25, 0.5]]),
            }

    model = Probe()
    engine = FastVLAInferenceEngine(model=model, precision="fp32")
    engine.checkpoint_loaded = True
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    for action in ("hotkey", "type_text", "scroll", "left_click"):
        model.action = action
        out = engine.act(frame, instruction="test")
        assert out["peak_probability"] < 0.75
        assert out["cluster_3x3_probability"] == pytest.approx(0.95)
        assert out["action"] == "wait" and not out["authorized"]
    model.probs = torch.tensor([[0.75, 0.25, 0., 0., 0., 0.]])
    assert engine.act(frame, instruction="test")["authorized"] is True
    model.overflow = True
    engine.enable_rolling_kv = True
    out = engine.act(frame, instruction="test", session_id="bad")
    assert out["action"] == "wait" and not out["authorized"]
    assert out["backbone_overflow"] and "bad" not in engine.session_memories
    model.overflow = False
    model.action = None
    assert engine.act(frame, instruction="test")["authorized"] is False
    model.action = "left_click"
    model.probs[0, 0] = float("nan")
    out = engine.act(frame, instruction="test")
    assert not out["authorized"]
    json.dumps(out, allow_nan=False)
    with pytest.raises(ValueError, match="min_peak_probability"):
        FastVLAInferenceEngine(model=model, min_peak_probability=0.74)


def test_p0_action_vocab_drag_start_and_text_payload_roundtrip() -> None:
    from avcs.control.capability import CapabilityKernel, GroundingEvidence
    from avcs.protocol.actions import Action, ActionKind

    drag_act = Action.from_dict(
        {
            "action": "drag_start",
            "coordinate": [10, 20],
            "end_coordinate": [100, 200],
        }
    )
    assert drag_act.kind == ActionKind.LEFT_CLICK_DRAG
    assert drag_act.start_coordinate == (10, 20)
    assert drag_act.end_coordinate == (100, 200)

    type_act = Action.from_dict({"action": "type_text", "text_payload": "hello world"})
    assert type_act.kind == ActionKind.TYPE_TEXT
    assert type_act.text == "hello world"

    k = CapabilityKernel(granted_ops=["left_click_drag", "drag_start"], min_peak_probability=0.75)
    dec_bad = k.authorize(
        op="left_click_drag",
        query="drag",
        evidence=GroundingEvidence(candidate_point_norm=(0.2, 0.2), peak_probability=0.95),
        arguments={},
    )
    assert dec_bad.allowed is False
    assert "destination point" in dec_bad.reason


def test_p0_resolve_screen_point_integer_pixels_not_warped() -> None:
    from types import SimpleNamespace
    from avcs_sdk.eye_stream import DisplayGeometry
    from avcs_sdk.run_live_agent import _resolve_screen_point

    fake_eye = SimpleNamespace(geometry=DisplayGeometry(0, 0, 1920, 1080))
    px_res = _resolve_screen_point(fake_eye, [], (1, 1), None, frame_size=(1920, 1080))
    assert px_res is not None
    assert px_res[0] == (1, 1)

    norm_res = _resolve_screen_point(fake_eye, [], (0.5, 0.5), None, frame_size=(1920, 1080))
    assert norm_res is not None
    assert norm_res[0] == (960, 540)


def test_p0_vla_server_runtime_error_returns_wait_and_forwards_session_id() -> None:
    seen_sessions = []

    class _FakeEngine:
        device = "cpu"
        checkpoint_loaded = True
        model_backend = "gui_actor_3b"
        max_pixels = 501760

        def act(self, image, instruction, canvas_w, canvas_h, session_id=None):
            seen_sessions.append(session_id)
            if instruction == "boom":
                raise RuntimeError("session pool full")
            return {
                "action": "wait",
                "coordinate": None,
                "authorized": False,
                "peak_probability": 0.0,
                "latency_ms": 1.0,
            }

    vla_server.set_fast_engine(_FakeEngine())
    client = TestClient(vla_server.app)
    raw_jpeg = base64.b64decode(_sample_b64_jpeg())
    hdr = json.dumps({"instruction": "boom", "width": 64, "height": 64, "seq": 9, "session_id": "sess-42"}).encode("utf-8")
    pkt = len(hdr).to_bytes(4, "big") + hdr + raw_jpeg

    with client.websocket_connect("/ws/act") as ws:
        ws.send_bytes(pkt)
        resp = ws.receive_json()
    assert resp["action"] == "wait"
    assert resp["authorized"] is False
    assert "session pool full" in resp["error"]
    assert seen_sessions == ["sess-42"]


def test_p0_security_loopback_and_mcp_virtual_default() -> None:
    import inspect
    from avcs.mcp.server import run_mcp_server
    from avcs.models.local_model import LocalVAMClient

    assert inspect.signature(run_mcp_server).parameters["force_virtual"].default is True
    with pytest.raises(ValueError, match="non-loopback"):
        LocalVAMClient(endpoint="https://external.invalid/v1")


def test_l4_gate_a1_preset_and_base_model_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from benchmarks import bench_cloud_gpu_option_a as bench

    opts = bench.resolve_cli_options(
        bench.build_cli_parser().parse_args(["--preset", "l4-gate-a1", "--eval-limit", "-1"])
    )
    assert opts.base_model_only is True
    assert opts.compile is True
    assert opts.dtypes == ["bf16"]
    assert opts.pixel_budgets == [501760, 752640, 1003520]
    assert opts.accuracy_floor_pct == 65.0
    assert opts.eval_limit == -1

    called: dict = {}

    class _DummyEngine:
        model = object()

    def _fake_eval(limit, output_path, cache_dir, max_pixels, preloaded_model):
        called["limit"] = limit
        return {
            "evaluated_samples": 557,
            "coverage_complete": True,
            "subpixel_argmax": {"accuracy_percent": 73.0, "hit_15px_percent": 80.0, "wilson_95_ci": [69.0, 76.0]},
        }

    import sys
    import types

    eval_mod = types.ModuleType("avcs_repo_eval_gui_actor_showdown")
    eval_mod.run_evaluation = _fake_eval
    monkeypatch.setitem(sys.modules, "avcs_repo_eval_gui_actor_showdown", eval_mod)
    res = bench._evaluate_showdown_slice(
        _DummyEngine(),
        max_pixels=1003520,
        eval_limit=-1,
        cache_dir=str(tmp_path),
        dry_run=False,
    )
    assert called["limit"] is None
    assert res["evaluated"] == 557
    assert res["coverage_complete"] is True


def test_vla_engine_fail_closed_unloaded_soft_coord_drag_start_and_cursor_guard() -> None:
    import torch
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    class _FakeModel(torch.nn.Module):
        generate_calls = 0
        query_proj = None
        enable_rolling_kv = True

        def __init__(self, out_dict: dict) -> None:
            super().__init__()
            self._out = out_dict

        def forward(self, *args, **kwargs):
            return self._out

    drag_traj = torch.tensor([[[0.2, 0.3], [0.5, 0.5], [0.8, 0.9]]], dtype=torch.float32)
    fake_out = {
        "action_logits": torch.tensor([[8.0] + [0.0] * 9], dtype=torch.float32),
        "target_coords": torch.tensor([[0.25, 0.75]], dtype=torch.float32),
        "subpixel_coords": torch.tensor([[0.62, 0.42]], dtype=torch.float32),
        "drag_trajectory": drag_traj,
    }

    engine = FastVLAInferenceEngine(
        model=_FakeModel(fake_out),
        coord_strategy="soft",
        enable_rolling_kv=True,
        flow_drag_trained=True,
        fail_closed_wait=True,
        min_peak_probability=0.75,
    )
    engine.checkpoint_loaded = False
    engine._session_cursors["sess-keep"] = (3, (0.1, 0.1))
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    res_unloaded = engine.act(frame, "Click target", session_id="sess-keep")
    assert res_unloaded["peak_probability"] == 0.0
    assert res_unloaded["action"] == "wait"
    assert res_unloaded["authorized"] is False
    assert engine._session_cursors["sess-keep"] == (3, (0.1, 0.1))

    # Loaded checkpoint with high-confidence attn_logits and coord_strategy="soft" selects soft_coords
    engine.checkpoint_loaded = True
    fake_out["attn_logits"] = torch.tensor([[10.0, 0.0]], dtype=torch.float32)
    fake_out["patch_coords"] = torch.tensor([[[0.60, 0.40], [0.10, 0.10]]], dtype=torch.float32)
    res_soft = engine.act(frame, "Click target", session_id="sess-keep")
    assert res_soft["action"] == "left_click"
    assert res_soft["coordinate"] == [50, 75]

    # Drag action emits start_coordinate and end_coordinate from drag_trajectory
    from avcs.models.vla_cortex import ACTION_VOCAB_10

    drag_idx = next(i for i, a in enumerate(ACTION_VOCAB_10) if a in ("drag", "drag_start", "left_click_drag"))
    drag_logits = torch.zeros(1, len(ACTION_VOCAB_10), dtype=torch.float32)
    drag_logits[0, drag_idx] = 9.0
    fake_out["action_logits"] = drag_logits
    res_drag = engine.act(frame, "Drag item")
    assert res_drag["action"] == ACTION_VOCAB_10[drag_idx]
    assert res_drag["start_coordinate"] == [40, 30]
    assert res_drag["end_coordinate"] == [160, 90]


def test_vla_client_session_id_and_private_option_a_bridge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from avcs_sdk.local_vla_bridge import LocalVLABridge
    from avcs_sdk import run_live_agent

    # 1. VLAClient forwards session_id over HTTP and WebSocket
    client = VLAClient(
        server_url="https://10.20.30.40:8000",
        use_websocket=False,
        api_key="opt-a-key",
        session_id="sess-opt-a",
    )
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    seen_payloads = []

    def fake_urlopen(req, timeout=15.0):
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        resp = mock.MagicMock()
        resp.read.return_value = json.dumps({"action": "wait", "coordinate": None, "latency_ms": 1.0}).encode("utf-8")
        resp.__enter__.return_value = resp
        return resp

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client.act(frame, instruction="Wait")
    assert seen_payloads[0]["session_id"] == "sess-opt-a"

    # 2. LocalVLABridge blocks public cloud LLMs even with allow_private_vla_server=True
    with pytest.raises(ValueError, match="disabled"):
        LocalVLABridge(base_url="https://api.parthlabs.in/v1")
    with pytest.raises(ValueError, match="disabled"):
        LocalVLABridge(base_url="https://api.openai.com/v1", allow_private_vla_server=True)

    # 3. Private Option A server delegates cleanly via remote_vla_client
    mock_remote = mock.MagicMock()
    mock_remote.act.return_value = {
        "action": "left_click",
        "coordinate": [12, 18],
        "peak_probability": 0.94,
    }
    bridge = LocalVLABridge(
        base_url="https://10.20.30.40:8000",
        remote_vla_client=mock_remote,
        allow_private_vla_server=True,
    )
    cmd = bridge.act_from_rgb("Click save", frame)
    assert cmd.action == "click"
    assert cmd.coordinate == (12, 18)
    assert cmd.source == "local_vla"
    assert bridge.api_key == ""

    # 4. run_agent forwards --base-url, --api-key, and session_id to VLAClient
    created_clients = []

    class _FakeRemoteClient:
        def __init__(self, server_url, api_key=None, session_id=None, **kwargs):
            created_clients.append((server_url, api_key, session_id))

        def act(self, frame, instruction="", width=1280, height=800, seq=None):
            return {"action": "stop", "coordinate": None, "peak_probability": 0.99}

    monkeypatch.setattr("avcs.runtime.vla_client.VLAClient", _FakeRemoteClient)
    from PIL import Image

    fixture_png = tmp_path / "fixture.png"
    Image.new("RGB", (64, 64), color=(120, 140, 160)).save(fixture_png)
    run_live_agent.run_agent(
        goal="Stop immediately",
        max_turns=1,
        dry_run=True,
        base_url="https://10.20.30.40:8000",
        api_key="tok-xyz",
        fixture_image=str(fixture_png),
        overlay_dir=str(tmp_path / "overlays"),
        session_id="sess-live-1",
    )
    assert created_clients == [("https://10.20.30.40:8000", "tok-xyz", "sess-live-1")]


def test_compute_qwen25vl_text_rope_index_is_3d_spatial() -> None:
    import torch
    from avcs.runtime.openvino_vla import compute_qwen25vl_text_rope_index

    # Vision grid: T=1, H=4, W=6 with spatial_merge_size=2 -> 1 * 2 * 3 = 6 visual tokens
    ids = torch.tensor([[10, 11, 151655, 151655, 151655, 151655, 151655, 151655, 12]], dtype=torch.long)
    pos = compute_qwen25vl_text_rope_index(
        ids,
        image_grid_thw=torch.tensor([[1, 4, 6]], dtype=torch.long),
        image_token_id=151655,
    )
    assert tuple(pos.shape) == (3, 1, 9)
    assert pos[:, 0].tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5],
        [0, 1, 2, 2, 2, 3, 3, 3, 5],
        [0, 1, 2, 3, 4, 2, 3, 4, 5],
    ]
    with pytest.raises(ValueError, match="token count"):
        compute_qwen25vl_text_rope_index(ids, image_grid_thw=torch.tensor([[1, 4, 4]]))


def test_unified_multitask_loss_supervises_positive_bbox_patch_local_offsets() -> None:
    import torch
    from avcs.models.vla_cortex import UnifiedMultiTaskLoss

    criterion = UnifiedMultiTaskLoss(
        weight_action=0.0,
        weight_coord_l1=0.0,
        weight_coord_l2=0.0,
        weight_patch_ce=0.0,
        weight_subpixel_offset=5.0,
    )
    # Two patch centers both strictly inside target bbox, neither centered at target_xy (0.30, 0.30)
    patch_coords = torch.tensor([[[0.25, 0.25], [0.35, 0.35]]], dtype=torch.float32)
    out = {
        "action_logits": torch.zeros(1, 10),
        "coords": torch.tensor([[0.30, 0.30]], dtype=torch.float32),
        "patch_coords": patch_coords,
        "subpixel_offsets": torch.zeros(1, 2, 2, dtype=torch.float32),
        "patch_stride": torch.tensor([[0.10, 0.10]], dtype=torch.float32),
        "attn_logits": torch.zeros(1, 2, dtype=torch.float32),
    }
    res = criterion(
        out,
        target_actions=torch.tensor([0], dtype=torch.long),
        target_coords=torch.tensor([[0.30, 0.30]], dtype=torch.float32),
        target_bboxes=torch.tensor([[0.20, 0.20, 0.40, 0.40]], dtype=torch.float32),
    )
    # Exact local offset target is (+/-0.5, +/-0.5), so SmoothL1 loss against zeros must be > 0
    assert float(res["loss_subpixel_offset"].item()) > 0.1
    assert float(res["subpixel_local_supervision_frac"].item()) == pytest.approx(1.0)


def test_controller_type_text_enforces_kernel_nul_block_and_pointer_freeze() -> None:
    import importlib.util
    from avcs.control.controller import AVCSController
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    showdown_path = Path(__file__).resolve().parents[1] / "kaggle" / "eval_gui_actor_showdown.py"
    spec = importlib.util.spec_from_file_location("avcs_test_eval_gui_actor_showdown", showdown_path)
    assert spec is not None and spec.loader is not None
    showdown_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(showdown_mod)
    _checkpoint_model_kwargs = showdown_mod._checkpoint_model_kwargs

    ctrl = AVCSController(granted_ops=["type_text"], force_virtual_motor=True)
    res = ctrl.type_text("hello\x00world")
    assert res.success is False
    assert "unsafe" in res.message.lower()

    vla = MSGUIActorSinglePassVLA(dry_run=True, train_pointer_head=False)
    assert all(not p.requires_grad for p in vla.subpixel_offset_head.parameters())

    kwargs = _checkpoint_model_kwargs({
        "model_backend": "gui_actor_3b",
        "lora_config": {"lora_layers": 4, "r": 8, "lora_alpha": 16.0, "lora_dropout": 0.1},
    })
    assert kwargs["lora_alpha"] == 16.0
    assert kwargs["lora_dropout"] == 0.1


def test_vla_server_http_act_preserves_drag_start_coordinate_and_cli_base_model_only() -> None:
    vla_server.set_inference_handler(
        lambda img, inst, w, h: {
            "action": "drag_start",
            "coordinate": [12, 24],
            "start_coordinate": [12, 24],
            "end_coordinate": [48, 52],
            "normalized_xy": [0.1875, 0.375],
            "peak_probability": 0.91,
            "authorized": True,
        }
    )
    client = TestClient(vla_server.app)
    resp = client.post(
        "/act",
        json={
            "instruction": "Drag slider",
            "image_base64": _sample_b64_jpeg(),
            "width": 64,
            "height": 64,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "drag_start"
    assert body["start_coordinate"] == [12, 24]
    assert body["end_coordinate"] == [48, 52]
    assert body["normalized_xy"] == pytest.approx([0.1875, 0.375])

    with mock.patch.object(vla_server, "load_fast_vla_engine") as mock_load, mock.patch("uvicorn.run") as mock_run:
        rc = vla_server.cli_main(["--base-model-only", "--port", "8765"])
    assert rc == 0
    mock_load.assert_called_once()
    assert mock_load.call_args.kwargs["checkpoint_path"] is None
    assert mock_load.call_args.kwargs["dry_run"] is False
    mock_run.assert_called_once()


def test_l4_gate_a1_no_compile_flag_and_dynamo_runtime_fallback() -> None:
    import torch
    import torch.nn as nn
    from PIL import Image
    from benchmarks import bench_cloud_gpu_option_a as bench
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    opts = bench.resolve_cli_options(
        bench.build_cli_parser().parse_args(["--preset", "l4-gate-a1", "--no-compile", "--eval-limit", "-1"])
    )
    assert opts.base_model_only is True
    assert opts.compile is False
    assert opts.dtypes == ["bf16"]
    assert opts.pixel_budgets == [501760, 752640, 1003520]
    assert opts.accuracy_floor_pct == 65.0

    class _DummySubBackbone(nn.Module):
        def forward(self, *args, **kwargs):
            return {"ok": True}

    class _DummySinglePass(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.generate_calls = 0
            self.query_proj = nn.Identity()
            self.backbone = nn.Module()
            self.backbone.model = _DummySubBackbone()

        def forward(self, images, queries=None, **kwargs):
            self.generate_calls += 1
            res = self.backbone.model(images, queries)
            assert res == {"ok": True}
            return {
                "action_types": ["left_click"],
                "action_logits": torch.tensor([[5.0] + [0.0] * 9], dtype=torch.float32),
                "target_coords": torch.tensor([[0.5, 0.5]], dtype=torch.float32),
                "attn_logits": torch.tensor([[8.0, 0.0]], dtype=torch.float32),
                "attn_probs": torch.tensor([[0.95, 0.05]], dtype=torch.float32),
                "patch_coords": torch.tensor([[[0.5, 0.5], [0.1, 0.1]]], dtype=torch.float32),
            }

    class _BrokenCompiledWrapper(nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError("torch._dynamo.exc.InternalTorchDynamoError: is_compiling")

    engine = FastVLAInferenceEngine(device="cpu", dry_run=True)
    wrapper = _DummySinglePass()
    orig_sub = wrapper.backbone.model
    wrapper.backbone.model = _BrokenCompiledWrapper()
    engine.model = wrapper
    engine.checkpoint_loaded = True
    engine._backbone_compiled = True
    engine._compile_restore_info = (wrapper.backbone, "model", orig_sub)

    img = Image.new("RGB", (64, 64), (120, 120, 120))
    res = engine.act(img, instruction="Click Save", canvas_w=64, canvas_h=64, session_id="dynamo-fallback")
    assert wrapper.generate_calls == 2
    assert res["action"] == "left_click"
    assert res["peak_probability"] >= 0.9
    assert engine._backbone_compiled is False
    assert wrapper.backbone.model is orig_sub
    assert "torch.compile_runtime_fallback" in engine._compile_fallback_note
