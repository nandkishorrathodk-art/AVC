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


def test_mss_bgra_fast_capture_matches_numpy_without_loading_optional_codec_in_fixture(monkeypatch):
    import sys
    from types import SimpleNamespace
    import numpy as np
    from avcs_sdk import rgb_capture

    cv2 = pytest.importorskip("cv2")
    bgra = np.arange(72, dtype=np.uint8).reshape(3, 6, 4)
    monitor = {"width": 6, "height": 3}
    mock_mss = SimpleNamespace(MSS=lambda: SimpleNamespace(monitors=[{}, monitor], grab=lambda _: bgra))
    monkeypatch.setitem(sys.modules, "mss", mock_mss)
    monkeypatch.setattr(rgb_capture, "sys", SimpleNamespace(platform="linux"))
    with_codec = rgb_capture.PureRGBFrameCapture()
    array = with_codec.grab_screen()
    np.testing.assert_array_equal(array, cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB))
    monkeypatch.setitem(sys.modules, "cv2", None)
    without_codec = rgb_capture.PureRGBFrameCapture()
    np.testing.assert_array_equal(array, without_codec.grab_screen())
    fixture = rgb_capture.PureRGBFrameCapture(fixture_frame=array)
    np.testing.assert_array_equal(fixture.grab_screen(), array)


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
    import hashlib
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
    assert out["checkpoint_sha256"] == hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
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


@pytest.mark.parametrize(
    ("scenario", "motor_calls", "completions"),
    [("success", 1, 1), ("stop", 0, 0), ("no_grant", 0, 0), ("refused", 0, 0), ("stale", 0, 0),
     ("motor_failure", 1, 0), ("preview", 0, 0)],
)
def test_live_stream_acknowledges_only_successful_authorized_injection(
    scenario, motor_calls, completions, monkeypatch, tmp_path,
):
    from collections import Counter
    import json
    import time
    from unittest.mock import Mock
    import numpy as np
    from avcs.runtime.vla_client import VLAClient
    from avcs_sdk.rgb_capture import PureRGBFrameCapture

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[8:45, 15:52] = 220
    eye = PureRGBFrameCapture(fixture_frame=frame)
    stream = Mock(stats=Counter())
    stream.next_result.side_effect = lambda **kw: {
        "seq": 5, "frame": frame,
        "capture_monotonic": time.monotonic() - (1 if scenario == "stale" else 0),
        "response": {"action": "stop" if scenario == "stop" else "left_click",
                     "coordinate": [16, 32], "peak_probability": 0.96,
                     "authorized": scenario != "refused"},
    }
    stream.record_motor_completion.return_value = time.monotonic()
    start = Mock(return_value=stream)
    monkeypatch.setattr(VLAClient, "start_video_stream", start)
    motor = Mock()
    motor.click.return_value = scenario != "motor_failure"
    motor.verify_ripple.return_value.surprise_magnitude = 0.1
    monkeypatch.setattr(run_live_agent, "HandMotor", lambda: motor)
    monkeypatch.setattr(run_live_agent, "is_kill_switch_pressed", lambda motor: (False, ""))
    monkeypatch.setattr(run_live_agent, "PureRGBFrameCapture", lambda **kw: eye)
    monkeypatch.setattr(run_live_agent, "ensure_windows_dpi_awareness", lambda: "fixture")
    report_path = tmp_path / "stream.json"
    run_live_agent.run_agent(
        "Click the target", max_turns=1, continuous_video=True, base_url="http://localhost:8000",
        granted_ops=[] if scenario == "no_grant" else ["click"], dry_run=scenario == "preview",
        overlay_dir=str(tmp_path),
        stream_report=report_path,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["terminal_proposal"] == ("finish" if scenario == "stop" else None)
    assert report["task_outcome"] == "unverified"
    assert report["dry_run"] is (scenario == "preview")
    assert "Click the target" not in report_path.read_text(encoding="utf-8")
    assert start.call_args.kwargs["track_motor_context"] is True
    assert start.call_args.kwargs["sync_actions"] is True
    assert motor.click.call_count == motor_calls
    assert stream.record_motor_completion.call_count == completions
    if completions:
        stream.record_motor_completion.assert_called_once_with(5, "left_click", (0.25, 0.5))


@pytest.mark.parametrize("case", ["ok", "expired", "partial_insert", "blocked", "wrong_position", "failed_move", "corner"])
def test_stream_pointer_rechecks_before_button_down(case, monkeypatch):
    from types import SimpleNamespace
    from avcs_sdk import hand_motor as hm

    cursor = [(80, 80)]
    events = []
    monkeypatch.setattr(hm, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(hm.CornerBreakoutFailSafe, "get_screen_dimensions", staticmethod(lambda: (800, 600)))
    monkeypatch.setattr(hm.CornerBreakoutFailSafe, "get_hardware_cursor_pos", staticmethod(lambda: cursor[-1]))

    def set_pos(x, y):
        cursor.append((x, y) if case != "wrong_position" else (x + 1, y))
        return case != "failed_move"

    def send_input(count, ptr, size):
        assert size == hm.ctypes.sizeof(hm.INPUT)
        fields = hm.ctypes.cast(ptr, hm.ctypes.POINTER(hm.INPUT))
        events.append([fields[i].union.mi.dwFlags for i in range(count)])
        if count == 2:
            return {"partial_insert": 1, "blocked": 0}.get(case, 2)
        return 1

    monkeypatch.setattr(hm, "_SetCursorPos", set_pos)
    monkeypatch.setattr(hm, "_SendInput", send_input)
    motor = hm.HandMotor()
    checks = iter([True, True, case != "expired"])
    motor.stream_guard = lambda: next(checks)
    if case in ("failed_move", "partial_insert", "blocked"):
        assert not motor.click(200, 250)
    elif case == "ok":
        assert motor.click(200, 250)
    else:
        target = (1, 1) if case == "corner" else (200, 250)
        with pytest.raises(RuntimeError):
            motor.click(*target)
    expected_events = {"ok": [[2, 4]], "partial_insert": [[2, 4], [4]], "blocked": [[2, 4]]}
    assert events == expected_events.get(case, [])
    if case == "corner":
        assert cursor == [(80, 80)]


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
        grounded = False

        def forward(self, images, **kwargs):
            b = images.shape[0]
            logits = torch.full((b, 10), -10.0)
            logits[:, 7] = 10.0  # type_text
            return {
                "action_logits": logits,
                "attn_logits": torch.tensor([[8.0, -8.0]] * b) if self.grounded else None,
                "target_coords": torch.tensor([[0.5, 0.5]] * b),
                "type_text_payload": "meeting notes",
                "type_text_status": "ok",
            }

    eng_t = FastVLAInferenceEngine(model=_TypeModel(), precision="fp32")
    eng_t.checkpoint_loaded = True
    bridge = LocalVLABridge(in_process_only=True)
    bridge._vla_engine = eng_t
    refused = bridge.act_from_rgb("type meeting notes", np.zeros((120, 200, 3), dtype=np.uint8))
    assert refused.action == "wait"
    eng_t.model.grounded = True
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


def test_action_geometry_checkpoint_restores_serving_outputs(tmp_path):
    import torch
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import RollingMemoryState
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    torch.manual_seed(17)
    model = MSGUIActorSinglePassVLA(
        dry_run=True, query_dim=64, backbone_hidden_dim=128,
        enable_rolling_kv=True, enable_action_context_fusion=True,
        detach_action_from_backbone=True, memory_recency_decay=0.6,
    )
    with torch.no_grad():
        model.action_context_fusion.out_proj[-1].weight.normal_(std=0.2)
    model.subpixel_offset_weights_loaded = True
    model.eval()
    payload = dict(
        model_backend="gui_actor_3b", rolling_kv_enabled=True,
        action_context_fusion_enabled=True, detach_action_from_backbone=True,
        memory_recency_decay=0.6, model_state_dict=model.state_dict(),
    )
    checkpoint = tmp_path / "geometry.pt"
    torch.save(payload, checkpoint)
    engine = FastVLAInferenceEngine.from_checkpoint(str(checkpoint), dry_run=True, device="cpu")
    assert engine.model.enable_action_context_fusion
    assert engine.model.rolling_memory.recency_decay == 0.6
    before, after = RollingMemoryState(), RollingMemoryState()
    for _ in range(3):
        image = torch.rand(1, 3, 112, 168)
        kw = dict(queries=["click save"], cursor_pre_xy=torch.tensor([[0.2, 0.3]]),
                  prev_actions=torch.tensor([3]))
        with torch.no_grad():
            a = model(image, memory_state=before, **kw)
            b = engine.model(image, memory_state=after, **kw)
        assert torch.allclose(a["action_logits"], b["action_logits"], atol=1e-6)
    key = next(k for k in payload["model_state_dict"] if k.startswith("action_context_fusion."))
    del payload["model_state_dict"][key]
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="Incomplete action geometry"):
        FastVLAInferenceEngine.from_checkpoint(str(checkpoint), dry_run=True, device="cpu")


def test_dry_run_previews_actual_requested_grants_separately(tmp_path, monkeypatch, capsys):
    import numpy as np
    from PIL import Image
    from avcs_sdk.local_vla_bridge import LocalVLABridge, VLACommand

    fixture = tmp_path / "screen.png"
    arr = np.zeros((120, 160, 3), dtype=np.uint8)
    arr[20:80, 30:120] = [210, 210, 210]
    Image.fromarray(arr).save(fixture)

    monkeypatch.setattr(
        LocalVLABridge,
        "act_from_rgb",
        lambda self, *a, **kw: VLACommand(
            action="left_click", target="Save", coordinate=(80, 50), source="local_vla", confidence=0.92
        ),
    )
    run_live_agent.run_agent(
        "Click save", max_turns=1, dry_run=True, granted_ops=[], overlay_dir=str(tmp_path / "ov1"),
        fixture_image=str(fixture),
    )
    out_none = capsys.readouterr().out
    assert "preview_all=ALLOW" in out_none
    assert "preview_requested=BLOCK" in out_none

    run_live_agent.run_agent(
        "Click save", max_turns=1, dry_run=True, granted_ops=["left_click"], overlay_dir=str(tmp_path / "ov2"),
        fixture_image=str(fixture),
    )
    out_click = capsys.readouterr().out
    assert "preview_all=ALLOW" in out_click
    assert "preview_requested=ALLOW" in out_click


def test_click_and_drag_verification_recovery_and_unverified_halt(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from avcs_sdk.local_vla_bridge import LocalVLABridge, VLACommand
    from avcs_sdk.rgb_capture import PureRGBFrameCapture

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[20:80, 30:120] = 220
    monkeypatch.setattr(run_live_agent, "PureRGBFrameCapture", lambda **kw: PureRGBFrameCapture(fixture_frame=frame))
    monkeypatch.setattr(run_live_agent, "is_kill_switch_pressed", lambda motor: (False, ""))
    monkeypatch.setattr(run_live_agent, "ensure_windows_dpi_awareness", lambda: "fixture")
    monkeypatch.setattr(run_live_agent.time, "sleep", lambda _: None)

    # 1) Failed click -> settle recheck fails -> no blind stale retry -> halts on streak=2
    motor = Mock()
    motor.click.return_value = True
    motor.drag.return_value = True
    motor.verify_ripple.return_value = SimpleNamespace(verified=False, surprise_magnitude=0.001)
    monkeypatch.setattr(run_live_agent, "HandMotor", lambda: motor)
    cmds = iter([
        VLACommand(action="left_click", target="Btn", coordinate=(80, 50), source="local_vla", confidence=0.95),
        VLACommand(
            action="drag", target="Item", start_coordinate=(40, 40), end_coordinate=(100, 60),
            source="local_vla", confidence=0.95,
        ),
        VLACommand(action="left_click", target="Unreached", coordinate=(80, 50), source="local_vla", confidence=0.95),
    ])
    monkeypatch.setattr(LocalVLABridge, "act_from_rgb", lambda self, *a, **kw: next(cmds))

    run_live_agent.run_agent(
        "Test recovery", max_turns=3, dry_run=False, granted_ops=["left_click", "drag"],
        max_verify_retries=1, max_unverified_streak=2,
    )
    out = capsys.readouterr().out
    assert motor.click.call_count == 1  # P1-08: never blindly retries with stale frame/peak
    assert "blind stale retry disabled" in out
    assert motor.drag.call_count == 1   # never blindly re-drags
    assert "[Ripple Verifier][drag]: Verified=False" in out
    assert "Halting after 2 consecutive unverified actions." in out

    # 2) Drag end unverified, start ROI verified -> counts as verified without halting
    motor2 = Mock()
    motor2.drag.return_value = True
    motor2.verify_ripple.side_effect = [
        SimpleNamespace(verified=False, surprise_magnitude=0.0),
        SimpleNamespace(verified=True, surprise_magnitude=0.25),
    ]
    monkeypatch.setattr(run_live_agent, "HandMotor", lambda: motor2)
    monkeypatch.setattr(
        LocalVLABridge,
        "act_from_rgb",
        lambda self, *a, **kw: VLACommand(
            action="drag", target="Item", start_coordinate=(40, 40), end_coordinate=(100, 60),
            source="local_vla", confidence=0.95,
        ),
    )
    run_live_agent.run_agent(
        "Test drag start verify", max_turns=1, dry_run=False, granted_ops=["drag"], max_unverified_streak=1,
    )
    out2 = capsys.readouterr().out
    assert "[Ripple Verifier][drag]: Verified=True" in out2
    assert "Halting after" not in out2


def test_scroll_handles_vertical_and_horizontal_axes_separately(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from avcs_sdk import hand_motor as hm
    from avcs_sdk.local_vla_bridge import LocalVLABridge, VLACommand
    from avcs_sdk.rgb_capture import PureRGBFrameCapture

    events = []
    monkeypatch.setattr(hm, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(hm, "_mouse_event", lambda flags, dx, dy, data, extra: events.append((flags, data)))
    monkeypatch.setattr(hm.CornerBreakoutFailSafe, "get_screen_dimensions", staticmethod(lambda: (800, 600)))
    motor = hm.HandMotor()
    monkeypatch.setattr(motor.failsafe, "poll_hardware", lambda: False)
    assert motor.scroll(-2, horizontal_delta=3) is True
    assert events == [(hm.MOUSEEVENTF_WHEEL, -240), (hm.MOUSEEVENTF_HWHEEL, 360)]
    events.clear()
    assert motor.hscroll(-1) is True
    assert events == [(hm.MOUSEEVENTF_HWHEEL, -120)]

    # run_live_agent dispatches diagonal, horizontal-only, and vertical-only without dropping dx
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[10:60, 10:60] = 200
    mock_motor = Mock()
    mock_motor.scroll.return_value = True
    mock_motor.hscroll.return_value = True
    monkeypatch.setattr(run_live_agent, "HandMotor", lambda: mock_motor)
    monkeypatch.setattr(run_live_agent, "PureRGBFrameCapture", lambda **kw: PureRGBFrameCapture(fixture_frame=frame))
    monkeypatch.setattr(run_live_agent, "is_kill_switch_pressed", lambda motor: (False, ""))
    monkeypatch.setattr(run_live_agent, "ensure_windows_dpi_awareness", lambda: "fixture")
    cmds = iter([
        VLACommand(action="scroll", target="diag", scroll_delta=(3, -2), source="local_vla", confidence=0.9),
        VLACommand(action="scroll", target="horiz", scroll_delta=(2, 0), source="local_vla", confidence=0.9),
        VLACommand(action="scroll", target="vert", scroll_delta=(0, -4), source="local_vla", confidence=0.9),
    ])
    monkeypatch.setattr(LocalVLABridge, "act_from_rgb", lambda self, *a, **kw: next(cmds))
    run_live_agent.run_agent("Scroll axes", max_turns=3, dry_run=False, granted_ops=["scroll"])
    mock_motor.scroll.assert_any_call(-2, x=None, y=None, horizontal_delta=3)
    mock_motor.hscroll.assert_called_once_with(2, x=None, y=None)
    mock_motor.scroll.assert_any_call(-4, x=None, y=None)


def test_run_vla_check_local_checkpoint_and_remote_health(tmp_path, monkeypatch):
    import io
    import json
    import urllib.request
    import torch

    assert run_live_agent.run_vla_check() == 2
    assert run_live_agent.run_vla_check(checkpoint_path=str(tmp_path / "missing.pt")) == 1

    ckpt = tmp_path / "sample_vla.pt"
    torch.save(
        {
            "model_backend": "gui_actor_3b",
            "subpixel_offset_weights_loaded": False,
            "model_state_dict": {"head.weight": torch.zeros(2, 2)},
        },
        ckpt,
    )
    assert run_live_agent.run_vla_check(checkpoint_path=str(ckpt)) == 0

    class _Resp(io.BytesIO):
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=5.0: _Resp(json.dumps({
            "status": "healthy", "model_backend": "gui_actor_3b", "device": "cuda",
            "has_weights": True, "checkpoint_loaded": True, "dry_run": False,
            "max_pixels": 752640, "checkpoint_sha256": "abc123def456",
        }).encode("utf-8")),
    )
    assert run_live_agent.run_vla_check(base_url="http://127.0.0.1:8000") == 0

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=5.0: _Resp(json.dumps({
            "status": "healthy", "has_weights": False, "checkpoint_loaded": False, "dry_run": True,
        }).encode("utf-8")),
    )
    assert run_live_agent.run_vla_check(base_url="http://127.0.0.1:8000") == 2
