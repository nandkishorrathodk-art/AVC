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
    from avcs_sdk.llm_bridge import LLMCommand, LLMBridge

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
        LLMCommand(action="click", target="Launch button", coordinate=(120, 65), source="local_vla", confidence=0.92),
        LLMCommand(action="scroll", target="Scroll down", scroll_delta=None, source="local_vla", confidence=0.88),
        LLMCommand(action="hotkey", target="Save file", keys=None, source="local_vla", confidence=0.88),
        LLMCommand(action="type", target="Type text", text=None, source="local_vla", confidence=0.88),
        LLMCommand(action="left_click_drag", target="Drag slider", coordinate=(100, 100), end_coordinate=None, source="local_vla", confidence=0.88),
    ])
    monkeypatch.setattr(LLMBridge, "act_from_rgb", lambda self, *a, **kw: next(cmds))
    for legacy_name in ("FoveaReader", "LiveNarrator", "CognitivePlanner", "WorkflowCoordinator", "ObstacleRecoveryManager"):
        monkeypatch.setattr(
            run_live_agent,
            legacy_name,
            lambda *a, _name=legacy_name, **kw: pytest.fail(f"single-brain path constructed {_name}"),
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
