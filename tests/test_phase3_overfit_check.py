"""Unit & integration tests for Phase 3 Gate 3 trajectory overfit verification."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards
from avcs.data.native_recorder import run_recorder_smoke_test
from avcs.train.overfit_check import audit_recorded_coverage, run_phase3_overfit_check


def _make_distinct_ui_jpeg(w: int, h: int, cx_norm: float, cy_norm: float, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (w, h), color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    px = int(round(cx_norm * w))
    py = int(round(cy_norm * h))
    draw.rectangle((max(0, px - 48), max(0, py - 32), min(w, px + 48), min(h, py + 32)), fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_phase3_overfit_check_converges_on_lerobot_v3_mp4_episode(tmp_path):
    """Verifies >=98% bbox and >=99% action-type overfit on a recorded LeRobot v3 parquet+mp4 episode."""
    smoke_dir = tmp_path / "smoke_ep"
    run_recorder_smoke_test(output_dir=smoke_dir, episode_id="ep_gate3_smoke")
    cov_smoke = audit_recorded_coverage([smoke_dir])
    assert cov_smoke["episode_count"] == 1
    assert cov_smoke["qa_passed_episodes"] == 1

    # Golden visual trajectory with distinct visual states per action step saved as parquet+mp4
    t0 = 100_000_000
    specs = [
        (0, (0.20, 0.25), (230, 60, 60), "Click File menu"),
        (1, (0.80, 0.25), (60, 210, 80), "Right click workspace"),
        (4, (0.20, 0.75), (60, 120, 240), "Drag slider right"),
        (5, (0.80, 0.75), (240, 200, 50), "Scroll down panel"),
    ]
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_golden_distinct",
            step_index=idx,
            video_frame_index=idx,
            frame_present_ns=t0 + idx * 50_000_000,
            action_event_ns=t0 + idx * 50_000_000 + 4_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction=instr,
            action_kind=act,
            target_xy=xy,
            pixel_diff_ratio=0.05,
            image_bytes=_make_distinct_ui_jpeg(640, 400, xy[0], xy[1], color),
        )
        for idx, (act, xy, color, instr) in enumerate(specs)
    ]
    rec_dir = tmp_path / "golden_ep"
    save_lerobot_v3_shards([steps], rec_dir)

    out_json = tmp_path / "gate3_report.json"
    res = run_phase3_overfit_check(
        [rec_dir],
        dry_run=True,
        steps=140,
        lr=3e-3,
        max_samples=16,
        canvas_hw=(400, 640),
        output_path=str(out_json),
    )
    assert out_json.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["gate3_passed"] is True
    assert saved["action_type_acc_pct"] >= 99.0
    assert max(saved["sharp_bbox_acc_pct"], saved["subpixel_bbox_acc_pct"]) >= 98.0
    assert saved["final_loss"] < saved["initial_loss"]


def test_overfit_check_separates_spatial_and_non_spatial_bbox_denominators(tmp_path):
    """Non-spatial primitives (scroll/hotkey/type_text/wait/stop) must not dilute bbox accuracy."""
    t0 = 200_000_000
    specs = [
        (0, (0.25, 0.30), (220, 70, 70), "Click File menu"),
        (6, (0.00, 0.00), (70, 200, 90), "Press Ctrl+S hotkey"),
        (7, (0.00, 0.00), (70, 110, 220), "Type hello world"),
        (8, (0.00, 0.00), (210, 190, 60), "Wait for save dialog"),
    ]
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_spatial_split",
            step_index=idx,
            video_frame_index=idx,
            frame_present_ns=t0 + idx * 50_000_000,
            action_event_ns=t0 + idx * 50_000_000 + 4_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction=instr,
            action_kind=act,
            target_xy=xy,
            pixel_diff_ratio=0.05,
            image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, color),
        )
        for idx, (act, xy, color, instr) in enumerate(specs)
    ]
    rec_dir = tmp_path / "split_ep"
    save_lerobot_v3_shards([steps], rec_dir)

    ov_dir = tmp_path / "overlays"
    report = run_phase3_overfit_check(
        [rec_dir],
        dry_run=True,
        steps=0,
        max_samples=8,
        canvas_hw=(400, 640),
        output_path=str(tmp_path / "split_report.json"),
        export_overlays_dir=str(ov_dir),
        export_overlays_count=4,
    )
    assert report["overfit_samples"] == 4
    assert report["spatial_bbox_samples"] == 1
    assert report["overall_sharp_bbox_acc_pct"] <= 25.0
    assert report["overall_subpixel_bbox_acc_pct"] <= 25.0
    assert report["overlays_exported"] == 4
    assert len(list(ov_dir.glob("*.png"))) == 4


