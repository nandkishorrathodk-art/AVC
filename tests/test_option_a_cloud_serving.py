"""Tests for Option A Cloud GPU VLA serving, API-key auth, and feasibility sweep."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
import numpy as np
import pytest

from avcs.runtime import vla_server
from avcs.runtime.turbo_jpeg import encode_turbo_jpeg
from avcs.runtime.vla_client import VLAClient
from benchmarks.benchmark_cloud_gpu_option_a import run_option_a_sweep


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
    from benchmarks import benchmark_cloud_gpu_option_a as bench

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
