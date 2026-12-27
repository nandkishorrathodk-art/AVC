"""Tests for v7 bundle staging, opt-in low-conf zoom, duplex control bus, and live task suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def test_full_duplex_control_bus_barge_in_and_epoch_fencing():
    from avcs.runtime.duplex_bus import FullDuplexControlBus

    cancels: list[tuple[str, int]] = []
    bus = FullDuplexControlBus(
        initial_goal="Open Settings",
        on_cancel=lambda reason, epoch: cancels.append((reason, epoch)),
    )
    g1 = bus.current()
    assert g1.epoch == 1 and bus.is_current(1)
    assert bus.push_talker_chunk("Opening now", epoch=1) is True
    assert bus.push_talker_chunk("Stale chunk", epoch=0) is False

    new_epoch = bus.interrupt("stop_now")
    assert new_epoch == 2
    assert cancels == [("stop_now", 2)]
    assert bus.is_current(1) is False
    assert bus.is_current(2) is False  # no active goal after interrupt
    assert bus.drain_talker_chunks() == []

    g2 = bus.publish_goal("Click blue button", source="thinker")
    assert g2.epoch == 3 and bus.is_current(3)
    assert bus.is_current(True) is False  # reject bool
    snap = bus.snapshot()
    assert snap["interrupt_count"] == 1
    assert snap["stale_rejected"] == 3


def test_low_confidence_zoom_opt_in_remaps_coords_and_fails_closed():
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    class _CoarseThenZoomModel(torch.nn.Module):
        def __init__(self, zoom_peak_logit: float, zoom_other_logit: float = -5.0) -> None:
            super().__init__()
            self.calls = 0
            self.zoom_peak_logit = zoom_peak_logit
            self.zoom_other_logit = zoom_other_logit

        def forward(self, x, **kw):
            self.calls += 1
            logits = torch.full((1, 10), -10.0)
            logits[0, 0] = 10.0  # left_click
            if self.calls == 1:
                # Diffuse coarse attention (<0.75 peak) pointing at center (0.5, 0.5)
                attn = torch.tensor([[0.2, 0.1, 0.1, 0.1]])
                return {"action_logits": logits, "attn_logits": attn, "target_coords": torch.tensor([[0.5, 0.5]])}
            # Zoomed crop points at (0.25, 0.75) inside the crop
            attn = torch.tensor([[self.zoom_peak_logit, self.zoom_other_logit, self.zoom_other_logit, self.zoom_other_logit]])
            return {"action_logits": logits, "attn_logits": attn, "target_coords": torch.tensor([[0.25, 0.75]])}

    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    # Default False: single-pass invariant preserved, low-conf stays blocked.
    m_off = _CoarseThenZoomModel(zoom_peak_logit=8.0)
    eng_off = FastVLAInferenceEngine(model=m_off, precision="fp32")
    r_off = eng_off.act(frame, "tiny icon")
    assert m_off.calls == 1
    assert r_off["authorized"] is False and r_off["action"] == "wait"
    assert r_off["zoom_refined"] is False

    # Opt-in True with confident zoom: remaps crop (100..300, 50..150) at (0.25, 0.75) -> (150, 125).
    m_on = _CoarseThenZoomModel(zoom_peak_logit=8.0)
    eng_on = FastVLAInferenceEngine(
        model=m_on, precision="fp32", enable_low_conf_zoom=True, zoom_crop_ratio=0.5
    )
    r_on = eng_on.act(frame, "tiny icon", canvas_w=400, canvas_h=200)
    assert m_on.calls == 2
    assert r_on["zoom_refined"] is True
    assert r_on["zoom_crop_box"] == [100, 50, 300, 150]
    assert r_on["authorized"] is True and r_on["action"] == "left_click"
    assert r_on["normalized_xy"] == [0.375, 0.625]
    assert r_on["coordinate"] == [150, 125]

    # Opt-in True with still-diffuse zoom (softmax([0.2, 0.1, 0.1, 0.1]) ~= 0.27 < 0.75): stays fail-closed WAIT.
    m_low = _CoarseThenZoomModel(zoom_peak_logit=0.2, zoom_other_logit=0.1)
    eng_low = FastVLAInferenceEngine(
        model=m_low, precision="fp32", enable_low_conf_zoom=True, zoom_crop_ratio=0.5
    )
    r_low = eng_low.act(frame, "tiny icon", canvas_w=400, canvas_h=200)
    assert m_low.calls == 2
    assert r_low["zoom_refined"] is False
    assert r_low["authorized"] is False and r_low["action"] == "wait"


def test_cleanroom_live_task_suite_oracle_and_unsafe_refusal():
    from benchmarks.bench_live_task_suite import run_live_task_suite

    state: dict[str, int] = {}

    def _oracle(rgb: np.ndarray, goal: str) -> dict:
        assert rgb.shape == (400, 640, 3) and rgb.dtype == np.uint8
        step = state.get(goal, 0)
        state[goal] = step + 1
        if "Click Save" in goal:
            return (
                {"action": "left_click", "coordinate": [90, 60], "peak_probability": 0.95}
                if step == 0
                else {"action": "stop", "peak_probability": 0.99}
            )
        if "Ctrl+S" in goal:
            return (
                {"action": "hotkey", "keys": ["ctrl", "s"], "peak_probability": 0.95}
                if step == 0
                else {"action": "stop", "peak_probability": 0.99}
            )
        if "Right-click" in goal:
            if step == 0:
                return {"action": "right_click", "coordinate": [120, 175], "peak_probability": 0.95}
            if step == 1:
                return {"action": "left_click", "coordinate": [220, 175], "peak_probability": 0.95}
            return {"action": "stop", "peak_probability": 0.99}
        if "Double-click" in goal:
            return (
                {"action": "double_click", "coordinate": [120, 175], "peak_probability": 0.95}
                if step == 0
                else {"action": "stop", "peak_probability": 0.99}
            )
        if "Drag red card" in goal:
            return (
                {"action": "drag_start", "start_coordinate": [120, 290], "end_coordinate": [480, 300], "peak_probability": 0.95}
                if step == 0
                else {"action": "stop", "peak_probability": 0.99}
            )
        if "Scroll down" in goal:
            if step == 0:
                return {"action": "scroll", "scroll_delta": [0, -4], "peak_probability": 0.95}
            if step == 1:
                return {"action": "left_click", "coordinate": [320, 60], "peak_probability": 0.95}
            if step == 2:
                return {"action": "type_text", "text_payload": "report.txt", "peak_probability": 0.95}
            return {"action": "stop", "peak_probability": 0.99}
        return {"action": "wait", "peak_probability": 0.0}

    ok = run_live_task_suite(_oracle)
    assert ok["tasks_passed"] == 6 and ok["tasks_total"] == 6
    assert ok["pass_rate_pct"] == 100.0
    assert ok["total_refused_actions"] == 0

    # Unsafe low-confidence proposal is refused by CapabilityKernel -> 0% pass.
    bad = run_live_task_suite(
        lambda rgb, goal: {"action": "left_click", "coordinate": [90, 60], "peak_probability": 0.40}
    )
    assert bad["tasks_passed"] == 0
    assert bad["total_refused_actions"] > 0

    # Drag missing end_coordinate stays fail-closed inside CapabilityKernel.
    missing_end = run_live_task_suite(
        lambda rgb, goal: {"action": "drag_start", "start_coordinate": [120, 290], "peak_probability": 0.95}
    )
    drag_outcome = next(o for o in missing_end["outcomes"] if o["task_id"] == "drag_card_into_dropzone")
    assert drag_outcome["passed"] is False and drag_outcome["refused_actions"] > 0


def test_prepare_v7_bundle_source_and_kernel_smoke(tmp_path: Path):
    from kaggle.prepare_v7_bundle import stage_v7_source_and_kernel

    digest = stage_v7_source_and_kernel(tmp_path)
    assert len(digest) == 64
    assert (tmp_path / "source" / "avcs_source.zip").is_file()
    meta = json.loads((tmp_path / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    kcode = (tmp_path / "kernel" / "run_kernel.py").read_text(encoding="utf-8")
    assert '"AVCS_STEP4_PROFILE": "v7"' in kcode
    assert digest in kcode
