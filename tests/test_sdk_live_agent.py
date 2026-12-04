"""Regression tests for the avcs_sdk live-agent entrypoint.

The entrypoint was not runnable: it constructed ``EyeStream(api_key=...)``
although ``EyeStream`` (pure-pixel local perception) accepts no such argument,
so ``run_agent``, ``run_monitor`` and ``run_check`` all raised ``TypeError``
before turn 1. These tests pin the constructor contract and the honesty gate.
"""
from __future__ import annotations

import inspect

import pytest

from avcs_sdk.eye_stream import EyeStream
from avcs_sdk import run_live_agent


def test_eye_stream_does_not_accept_api_key():
    # Perception is local and pure-pixel; the LLM key belongs to the bridge only.
    params = inspect.signature(EyeStream.__init__).parameters
    assert "api_key" not in params


def test_capture_only_eye_stream_skips_legacy_cortex_modules():
    stream = EyeStream(source="synthetic", capture_only=True)
    try:
        assert len(stream._modules) == 0
        frame = stream.step()
        assert frame.raw_frame.ndim == 3
        assert frame.raw_frame.shape[-1] == 3
        assert frame.hotspots == []
    finally:
        stream.close()


def test_entrypoint_never_passes_api_key_to_the_eye():
    src = inspect.getsource(run_live_agent)
    assert "EyeStream(api_key" not in src


def test_check_reports_incomplete_and_exits_two_without_a_checkpoint():
    # No trained checkpoint ships, so a fresh checkout must exit 2, not 0.
    assert run_live_agent.run_check(api_key=None) == 2


def test_fast_vla_engine_gui_actor_3b_from_checkpoint_subpixel_and_fp32(tmp_path):
    import numpy as np
    import torch
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    dry_model = MSGUIActorSinglePassVLA(dry_run=True, query_dim=256, backbone_hidden_dim=512)
    ckpt_path = tmp_path / "gui_actor_step6_2_best.pt"
    torch.save(
        {
            "epoch": 1,
            "model_backend": "gui_actor_3b",
            "model_state_dict": dry_model.state_dict(),
            "lora_config": None,
        },
        ckpt_path,
    )

    eng = FastVLAInferenceEngine.from_checkpoint(
        str(ckpt_path),
        dry_run=True,
        max_pixels=1003520,
        precision="fp16",
    )
    assert eng.model_backend == "gui_actor_3b"
    assert eng.coord_strategy == "subpixel"
    assert eng.max_pixels == 1003520
    assert eng.checkpoint_loaded is True
    assert all(p.dtype == torch.float32 for p in eng.model.parameters() if p.requires_grad)

    frame = np.random.randint(30, 220, (1200, 1920, 3), dtype=np.uint8)
    out = eng.act(frame, instruction="Click Launch button")
    assert out["generate_calls"] == 0
    assert out["coord_strategy"] == "subpixel"
    assert out["scroll_delta"] is None  # scroll_head_trained=False -> fail-closed
    assert 0 <= out["coordinate"][0] < 1920
    assert 0 <= out["coordinate"][1] < 1200


def test_run_live_agent_dry_run_overlay_and_fail_closed_payload_guards(tmp_path, monkeypatch):
    from PIL import Image
    import numpy as np
    from avcs_sdk.local_vla_bridge import VLACommand, LocalVLABridge

    fixture = tmp_path / "screen.png"
    arr = np.zeros((300, 480, 3), dtype=np.uint8)
    arr[40:90, 60:180] = [200, 220, 240]
    Image.fromarray(arr).save(fixture)

    ov_dir = tmp_path / "overlays"
    calls = {"motor_invoked": False}

    monkeypatch.setattr(
        run_live_agent.HandMotor,
        "click",
        lambda self, *a, **kw: calls.__setitem__("motor_invoked", True) or True,
    )
    monkeypatch.setattr(
        run_live_agent.HandMotor,
        "scroll",
        lambda self, *a, **kw: calls.__setitem__("motor_invoked", True) or True,
    )
    monkeypatch.setattr(
        run_live_agent.HandMotor,
        "hotkey",
        lambda self, *a, **kw: calls.__setitem__("motor_invoked", True) or True,
    )
    monkeypatch.setattr(
        run_live_agent.HandMotor,
        "type_text",
        lambda self, *a, **kw: calls.__setitem__("motor_invoked", True) or True,
    )

    # Sequence covering click + untrained/empty non-click primitives -> must save overlays & fail closed
    cmds = iter([
        VLACommand(action="click", target="Launch button", coordinate=(120, 65), source="local_vla", confidence=0.92),
        VLACommand(action="scroll", target="Scroll down", scroll_delta=None, source="local_vla", confidence=0.88),
        VLACommand(action="hotkey", target="Save file", keys=None, source="local_vla", confidence=0.88),
        VLACommand(action="type", target="Type text", text=None, source="local_vla", confidence=0.88),
        VLACommand(action="left_click_drag", target="Drag slider", coordinate=(100, 100), end_coordinate=None, source="local_vla", confidence=0.88),
    ])
    monkeypatch.setattr(LocalVLABridge, "act_from_rgb", lambda self, *a, **kw: next(cmds))
    for legacy_name in ("FoveaReader", "LiveNarrator", "CognitivePlanner", "WorkflowCoordinator", "ObstacleRecoveryManager"):
        assert not hasattr(run_live_agent, legacy_name)
        monkeypatch.setattr(
            run_live_agent,
            legacy_name,
            lambda *a, _name=legacy_name, **kw: pytest.fail(f"single-brain path constructed {_name}"),
            raising=False,
        )

    run_live_agent.run_agent(
        "Test fail-closed dry run",
        max_turns=5,
        dry_run=True,
        model_backend="gui_actor_3b",
        max_pixels=501760,
        coord_strategy="subpixel",
        overlay_dir=str(ov_dir),
        fixture_image=str(fixture),
    )

    assert calls["motor_invoked"] is False
    overlays = sorted(ov_dir.glob("*.png"))
    assert len(overlays) >= 5
    assert any("click" in p.name for p in overlays)
    assert any("scroll_noop" in p.name for p in overlays)
    assert any("hotkey_noop" in p.name for p in overlays)
    assert any("type_noop" in p.name for p in overlays)
    assert any("left_click_drag_noop" in p.name for p in overlays)


@pytest.mark.parametrize("op", ["type_text", "hotkey", "press_key", "scroll"])
@pytest.mark.parametrize("confidence", [float("nan"), float("inf"), float("-inf")])
def test_non_point_actions_reject_non_finite_confidence(op, confidence):
    from avcs.control.capability import CapabilityKernel

    kernel = CapabilityKernel(granted_ops=[op], min_peak_probability=0.75)
    allowed, reason = run_live_agent._authorize_live_action(
        kernel,
        op=op,
        query="target",
        source="local_vla",
        peak_probability=confidence,
        point_norm=None,
        frame=None,
        arguments={"text": "hello", "key": "ENTER", "delta": 1},
    )
    assert allowed is False
    assert "non-finite" in reason


def test_pr2_safety_failsafe_property_and_instance_isolation():
    """D-001 & D-006: is_kill_switch_pressed reads HandMotor property cleanly and respects instance failsafe."""
    from avcs_sdk.hand_motor import CornerBreakoutFailSafe, HandMotor

    local_fs = CornerBreakoutFailSafe(enabled=True)
    motor = HandMotor(failsafe=local_fs)
    assert run_live_agent.is_kill_switch_pressed(motor)[0] is False
    motor._latched = True
    tripped, reason = run_live_agent.is_kill_switch_pressed(motor)
    assert tripped is True and reason == "corner_breakout_failsafe"
    motor.reset()
    assert bool(motor.is_failsafe_tripped) is False
    assert motor.failsafe is local_fs


def test_pr2_payload_drag_auth_and_coordinate_alignment(tmp_path):
    """D-002, D-004, D-005, C-014, C-022, V-002 regressions."""
    import torch
    import numpy as np
    from types import SimpleNamespace
    from avcs.control.capability import CapabilityKernel
    from avcs.os_io.computer import WindowsComputer
    from avcs.runtime.agent import AceAgent
    from avcs.runtime.vla_engine import FastVLAInferenceEngine
    from avcs.voice.perception import LocalVLAPerception
    from avcs_sdk.eye_stream import DisplayGeometry
    from avcs_sdk.local_vla_bridge import LocalVLABridge

    # C-022: FastVLAInferenceEngine never fabricates center click when coords are absent
    class _NoCoordModel(torch.nn.Module):
        def forward(self, images, **kwargs):
            return {"action_logits": torch.tensor([[10.0] + [-10.0] * 9])}

    eng_no_coord = FastVLAInferenceEngine(model=_NoCoordModel(), precision="fp32")
    assert eng_no_coord.fail_closed_wait is True
    out_nc = eng_no_coord.act(np.zeros((100, 100, 3), dtype=np.uint8), instruction="Click X")
    assert out_nc["action"] == "wait"
    assert out_nc["coordinate"] is None
    assert out_nc["authorized"] is False

    # D-002: FastVLAInferenceEngine + LocalVLABridge unify text_payload/type_text_payload/text
    class _TypeModel(torch.nn.Module):
        def forward(self, images, **kwargs):
            b = images.shape[0]
            logits = torch.full((b, 10), -10.0)
            logits[:, 7] = 10.0  # type_text
            return {
                "action_logits": logits,
                "target_coords": torch.tensor([[0.5, 0.5]] * b),
                "type_text_payload": "meeting notes",
                "type_text_status": "ok",
            }

    eng_t = FastVLAInferenceEngine(model=_TypeModel(), precision="fp32")
    eng_t.checkpoint_loaded = True
    bridge = LocalVLABridge(in_process_only=True)
    bridge._vla_engine = eng_t
    cmd = bridge.act_from_rgb("type meeting notes", np.zeros((120, 200, 3), dtype=np.uint8))
    assert cmd.action == "type"
    assert cmd.text == "meeting notes"

    # D-004 & V-002: _authorize_live_action forwards drag point2/peak2 and denies ungrounded non-point ops
    k_drag = CapabilityKernel(granted_ops=["drag", "type_text"], min_peak_probability=0.75)
    textured = np.zeros((64, 64, 3), dtype=np.uint8)
    textured[10:40, 10:50] = [200, 140, 90]
    ok_drag, reason_drag = run_live_agent._authorize_live_action(
        k_drag,
        op="drag",
        query="drag file",
        source="local_vla",
        peak_probability=0.90,
        point_norm=(0.2, 0.2),
        frame=textured,
        arguments={"point2": (0.8, 0.8), "peak2": 0.90},
    )
    assert ok_drag is True, reason_drag
    bad_type, _ = run_live_agent._authorize_live_action(
        k_drag,
        op="type_text",
        query="type secret",
        source="local_vla",
        peak_probability=0.20,
        point_norm=None,
        frame=textured,
        arguments={"text": "hello"},
    )
    assert bad_type is False

    # V-002: CapabilityKernel refuses bogus unknown ops even if placed in granted_ops,
    # and LocalVLAPerception fails closed (0.0) when confidence is omitted.
    k_bogus = CapabilityKernel(granted_ops=["not_a_real_op"])
    assert k_bogus.authorize(op="not_a_real_op", query=None, evidence=None).allowed is False
    vla_perc = LocalVLAPerception(engine=object())
    assert vla_perc.default_confidence == 0.0

    # C-005 & C-006: AceAgent propagates text_payload + confidence cleanly, and fails closed when authorized=False
    class _FakeObs:
        width = 1280
        height = 800
        raw_numpy = np.zeros((800, 1280, 3), dtype=np.uint8)
        image_bytes = b""

    class _FakeVLAClient:
        def __init__(self, resp):
            self._resp = resp

        def act(self, **kwargs):
            return dict(self._resp)

    ag_type = AceAgent(vla_client=_FakeVLAClient({"action": "type_text", "coordinate": [100, 100], "text_payload": "hello pr2", "peak_probability": 0.91, "authorized": True}))
    act_ok, _ = ag_type.step(_FakeObs(), "type hello pr2")
    assert act_ok.kind.value == "type"
    assert act_ok.text == "hello pr2"
    assert abs(act_ok.confidence - 0.91) < 1e-6

    ag_unauth = AceAgent(vla_client=_FakeVLAClient({"action": "left_click", "coordinate": [100, 100], "peak_probability": 0.2, "authorized": False}))
    act_wait, _ = ag_unauth.step(_FakeObs(), "click blocked")
    assert act_wait.kind.value == "wait"

    # V-003 / V-004: Servers default to 127.0.0.1 loopback (no 0.0.0.0 LAN exposure)
    import inspect
    from avcs.auth import server as auth_srv
    from avcs.gui import run as gui_run
    assert inspect.signature(auth_srv.run_gateway_server).parameters["host"].default == "127.0.0.1"
    assert 'default="127.0.0.1"' in inspect.getsource(gui_run.main)

    # D-005: _resolve_screen_point scales non-normalized coords by frame_size, not virtual_width
    fake_eye = SimpleNamespace(geometry=DisplayGeometry(0, 0, 1920, 1080))
    px, norm_xy, _ = run_live_agent._resolve_screen_point(
        fake_eye, [], (320, 200), "Click center", frame_size=(640, 400)
    )
    assert norm_xy == (0.5, 0.5)
    assert px == (960, 540)

    # C-014: stretched_virtual capture maps canonical center cleanly across multi-monitor virtual bounds
    comp = WindowsComputer()
    comp._last_capture_mode = "stretched_virtual"
    comp._last_stretched_bounds = (-1920, 0, 3840, 1080)
    assert comp._canonical_to_native(640, 400) == (0, 540)
