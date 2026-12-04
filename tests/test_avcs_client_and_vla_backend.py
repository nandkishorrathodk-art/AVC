"""Verification tests for VLAExecutionBackend, AVCSClient contracts, and standalone sdk/ client."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Optional

from fastapi.testclient import TestClient
import numpy as np
import pytest

from avcs.runtime import vla_server
from avcs_sdk import (
    AVCSClient,
    ActionClass,
    ActionKind,
    ActionStatus,
    DuplicateActionIdError,
    NormalizedPoint,
    StaleTargetError,
    VLAExecutionBackend,
)
from forge.vision.cortex.motor.driver import VirtualCursorDriver


def _structured_rgb_frame(width: int = 160, height: int = 120) -> np.ndarray:
    """Create a synthetic desktop-like RGB frame with clear edges (not degenerate)."""
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    frame[20:50, 30:110] = (45, 140, 230)
    frame[60:95, 40:120] = (230, 230, 230)
    frame[68:84, 52:108] = (20, 180, 90)
    return frame


class _StubVLAEngine:
    def __init__(self, *, peak_probability: float, loaded: bool = True, action: str = "left_click") -> None:
        self.checkpoint_loaded = loaded
        self.peak_probability = peak_probability
        self.action = action
        self.calls = 0

    def act(
        self,
        frame: np.ndarray,
        instruction: str,
        canvas_w: Optional[int] = None,
        canvas_h: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.calls += 1
        return {
            "action": self.action,
            "normalized_xy": [0.5, 0.625],
            "coordinate": [int(round(0.5 * (canvas_w or 160))), int(round(0.625 * (canvas_h or 120)))],
            "peak_probability": self.peak_probability,
            "checkpoint_loaded": self.checkpoint_loaded,
        }


@pytest.mark.asyncio
async def test_vla_backend_is_fail_closed_by_default() -> None:
    frame = _structured_rgb_frame()
    driver = VirtualCursorDriver(screen_size=(160, 120), failsafe=False)
    engine = _StubVLAEngine(peak_probability=0.91)
    backend = VLAExecutionBackend(
        vla_engine=engine,
        capture=lambda: frame,
        driver=driver,
    )

    async with AVCSClient(backend) as client:
        obs = await client.observe()
        assert obs.active_window is None
        targets = await client.find_targets("Click green Save button", observation=obs)
        assert len(targets) == 1
        result = await client.click(target=targets[0])

    assert result.status == ActionStatus.BLOCKED
    assert result.error_code == "CAPABILITY_DENIED"
    assert driver.click_history == []


@pytest.mark.asyncio
async def test_vla_backend_rejects_low_confidence_even_when_granted() -> None:
    frame = _structured_rgb_frame()
    driver = VirtualCursorDriver(screen_size=(160, 120), failsafe=False)
    low_engine = _StubVLAEngine(peak_probability=0.42)
    backend_low = VLAExecutionBackend(
        vla_engine=low_engine,
        capture=lambda: frame,
        driver=driver,
        granted_ops=["click"],
    )

    async with AVCSClient(backend_low) as client:
        obs = await client.observe()
        targets = await client.find_targets("Click green Save button", observation=obs)
        assert len(targets) == 1
        res_client_gate = await client.click(target=targets[0])

    assert res_client_gate.status == ActionStatus.BLOCKED
    assert res_client_gate.error_code == "TARGET_CONFIDENCE_BELOW_THRESHOLD"
    assert driver.click_history == []

    # Passes AVCSClient's 0.70 target gate, then hits CapabilityKernel's 0.75 floor
    borderline_engine = _StubVLAEngine(peak_probability=0.72)
    backend_kernel = VLAExecutionBackend(
        vla_engine=borderline_engine,
        capture=lambda: frame,
        driver=driver,
        granted_ops=["click"],
    )
    async with AVCSClient(backend_kernel) as client:
        obs2 = await client.observe()
        targets2 = await client.find_targets("Click green Save button", observation=obs2)
        res_kernel_gate = await client.click(target=targets2[0])

    assert res_kernel_gate.status == ActionStatus.BLOCKED
    assert res_kernel_gate.error_code == "CAPABILITY_DENIED"
    assert driver.click_history == []


@pytest.mark.asyncio
async def test_vla_backend_executes_when_granted_and_high_confidence_and_enforces_idempotency() -> None:
    frame = _structured_rgb_frame()
    driver = VirtualCursorDriver(screen_size=(160, 120), failsafe=False)
    engine = _StubVLAEngine(peak_probability=0.89)
    backend = VLAExecutionBackend(
        vla_engine=engine,
        capture=lambda: frame,
        driver=driver,
        granted_ops=["click", "scroll", "type_text"],
    )

    async with AVCSClient(backend) as client:
        obs1 = await client.observe()
        targets = await client.find_targets("Click green Save button", observation=obs1)
        assert len(targets) == 1
        first = await client.click(
            target=targets[0],
            action_id="act-save-1",
            action_class=ActionClass.IDEMPOTENT,
        )
        replay = await client.click(
            target=targets[0],
            action_id="act-save-1",
            action_class=ActionClass.IDEMPOTENT,
        )
        with pytest.raises(DuplicateActionIdError):
            await client.click(
                target=targets[0],
                action_id="act-save-1",
                action_class=ActionClass.NON_IDEMPOTENT,
            )

        scroll_res = await client.scroll(-3, action_id="act-scroll-1")
        obs2 = await client.observe()
        assert obs2.observation_id != obs1.observation_id
        with pytest.raises(StaleTargetError):
            await client.find_targets("Old frame query", observation=obs1)

    assert first.status == ActionStatus.AMBIGUOUS
    assert first.evidence is not None
    assert first.evidence.verified is False
    assert first.evidence.method == "vla_capability_kernel_dispatch_only"
    assert replay == first
    assert len(driver.click_history) == 1
    assert driver.click_history[0][0] == pytest.approx(0.5, abs=0.02)
    assert driver.click_history[0][1] == pytest.approx(0.625, abs=0.02)
    assert scroll_res.status == ActionStatus.AMBIGUOUS


@pytest.mark.asyncio
async def test_vla_backend_untrained_engine_returns_no_targets() -> None:
    frame = _structured_rgb_frame()
    backend = VLAExecutionBackend(
        vla_engine=_StubVLAEngine(peak_probability=0.95, loaded=False),
        capture=lambda: frame,
        granted_ops=["click"],
    )
    async with AVCSClient(backend) as client:
        obs = await client.observe()
        targets = await client.find_targets("Click missing button", observation=obs)
    assert targets == []


def test_standalone_sdk_imports_zero_core_repo_or_torch_dependencies() -> None:
    sdk_dir = Path(__file__).resolve().parents[1] / "sdk"
    code = (
        "import sys; sys.path.insert(0, r'" + str(sdk_dir) + "'); "
        "import avcs_client; "
        "banned = [m for m in ('avcs', 'avcs_sdk', 'forge', 'torch', 'transformers') if m in sys.modules]; "
        "assert not banned, f'Unexpected heavy imports: {banned}'; "
        "print(avcs_client.__version__)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "0.3.0"


def test_standalone_sdk_remote_vla_client_roundtrip_and_fail_closed_gates() -> None:
    sdk_dir = Path(__file__).resolve().parents[1] / "sdk"
    if str(sdk_dir) not in sys.path:
        sys.path.insert(0, str(sdk_dir))

    from avcs_client import ClientCapabilityPolicy, RemoteVLAClient

    frame = _structured_rgb_frame(160, 120)
    blank = np.full((120, 160, 3), 255, dtype=np.uint8)

    current_resp: Dict[str, Any] = {
        "action": "left_click",
        "coordinate": [80, 75],
        "peak_probability": 0.91,
        "authorized": True,
        "latency_ms": 4.2,
    }

    def fake_handler(image, instruction: str, width: int, height: int) -> Dict[str, Any]:
        assert image.size == (160, 120)
        return dict(current_resp)

    vla_server.set_inference_handler(fake_handler)
    try:
        test_client = TestClient(vla_server.app)

        def transport(method: str, path: str, payload: Optional[Dict[str, Any]], timeout_s: float) -> Dict[str, Any]:
            if method == "GET":
                r = test_client.get(path)
            else:
                r = test_client.post(path, json=payload)
            r.raise_for_status()
            return r.json()

        # 1. Fail-closed with default policy (no grants)
        locked_client = RemoteVLAClient(transport=transport)
        health = locked_client.health()
        assert health["status"] == "healthy"
        pred, dec = locked_client.step(frame, "Click Save button")
        assert pred.action == "left_click"
        assert dec.allowed is False
        assert dec.action == "wait"

        # 2. Authorized when click is granted + frame structured + peak >= 0.75
        active_client = RemoteVLAClient(
            policy=ClientCapabilityPolicy(granted_ops=["click"], min_peak_probability=0.75),
            transport=transport,
        )
        pred_ok, dec_ok = active_client.step(frame, "Click Save button")
        assert dec_ok.allowed is True
        assert dec_ok.action == "left_click"
        assert dec_ok.normalized_xy == (0.5, 0.625)

        # 3. Degenerate uniform frame rejected fail-closed
        _, dec_blank = active_client.step(blank, "Click Save button")
        assert dec_blank.allowed is False
        assert "degenerate" in dec_blank.reason

        # 4. Low confidence rejected fail-closed
        current_resp["peak_probability"] = 0.51
        _, dec_low = active_client.step(frame, "Click Save button")
        assert dec_low.allowed is False
        assert "below confidence floor" in dec_low.reason

        # 5. Non-finite confidence rejected fail-closed
        pred_nan = type(pred_ok)(
            action="left_click",
            instruction="Click Save button",
            width=160,
            height=120,
            coordinate_px=(80, 75),
            normalized_xy=(0.5, 0.625),
            peak_probability=math.nan,
        )
        dec_nan = active_client.authorize_prediction(pred_nan, frame_rgb=frame)
        assert dec_nan.allowed is False
    finally:
        vla_server.set_inference_handler(None)
