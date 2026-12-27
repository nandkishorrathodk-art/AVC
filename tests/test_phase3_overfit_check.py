"""Unit & integration tests for Phase 3 Gate 3 trajectory overfit verification."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from avcs.data.lerobot_v3 import LeRobotV3TrajectoryEpisode, save_lerobot_v3_shards
from avcs.data.native_recorder import run_recorder_smoke_test
from avcs.train.overfit_check import (
    audit_recorded_coverage,
    _decode_sample_rgb,
    _extract_training_samples,
    load_dry_run_diagnostic_checkpoint,
    run_phase3_overfit_check,
)


def _make_distinct_ui_jpeg(w: int, h: int, cx_norm: float, cy_norm: float, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (w, h), color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    px = int(round(cx_norm * w))
    py = int(round(cy_norm * h))
    draw.rectangle((max(0, px - 48), max(0, py - 32), min(w, px + 48), min(h, py + 32)), fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_checkpoint_evaluation_sampling_covers_every_validation_episode():
    t0 = 90_000_000
    episodes = []
    for index, episode_id in enumerate(("val_a", "val_b")):
        episodes.append([LeRobotV3TrajectoryEpisode(
            episode_id=episode_id,
            step_index=0,
            video_frame_index=0,
            frame_present_ns=t0 + index * 10_000_000,
            action_event_ns=t0 + index * 10_000_000 + 2_000_000,
            screen_width=640,
            screen_height=400,
            dpi_scale=1.0,
            task_instruction="Click the blue button",
            action_kind=0,
            target_xy=(0.5, 0.5),
            pixel_diff_ratio=0.05,
            image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, (60, 120, 240)),
        )])

    samples = _extract_training_samples(episodes, max_samples=2, require_episode_coverage=True)
    assert {sample["episode_id"] for sample in samples} == {"val_a", "val_b"}
    compressed = _extract_training_samples(episodes, all_samples=True, keep_encoded_rgb=True)
    for sample in compressed:
        source = next(ep[0] for ep in episodes if ep[0].episode_id == sample["episode_id"])
        assert sample["image"] is source.image_bytes
        rgb = _decode_sample_rgb(sample["image"], (400, 640), True)
        assert rgb.size == (640, 400) and any(lo < hi for lo, hi in rgb.getextrema())
    with pytest.raises(ValueError, match="cannot cover all 2 evaluation episodes"):
        _extract_training_samples(episodes, max_samples=1, require_episode_coverage=True)


def test_all_sample_evaluation_preserves_every_step_in_episode_order():
    t0 = 95_000_000
    episodes = []
    for episode_index, (episode_id, actions) in enumerate((
        ("val_b", (8, 3, 0)),
        ("val_a", (7, 9)),
    )):
        episode = []
        for step, action in enumerate(actions):
            frame_ns = t0 + episode_index * 100_000_000 + step * 10_000_000
            episode.append(LeRobotV3TrajectoryEpisode(
                episode_id=episode_id,
                step_index=step,
                video_frame_index=step,
                frame_present_ns=frame_ns,
                action_event_ns=frame_ns + 2_000_000,
                screen_width=640,
                screen_height=400,
                dpi_scale=1.0,
                task_instruction=f"step {step}",
                action_kind=action,
                target_xy=(0.5, 0.5),
                pixel_diff_ratio=0.05,
                image_bytes=_make_distinct_ui_jpeg(
                    640, 400, 0.5, 0.5, (60 + step * 30, 120, 240)
                ),
            ))
        episodes.append(list(reversed(episode)))

    samples = _extract_training_samples(
        episodes,
        max_samples=1,
        balance_classes=True,
        sequential_order=True,
        require_episode_coverage=True,
        all_samples=True,
    )

    assert [(sample["episode_id"], sample["step_index"]) for sample in samples] == [
        ("val_a", 0), ("val_a", 1), ("val_b", 0), ("val_b", 1), ("val_b", 2),
    ]
    assert [sample["action_idx"] for sample in samples] == [7, 9, 8, 3, 0]
    assert [sample["prev_action_idx"] for sample in samples] == [10, 7, 10, 8, 3]
    replay = _extract_training_samples(episodes, all_samples=True, motor_prior=True)
    assert [sample["prev_action_idx"] for sample in replay] == [10, 7, 10, 10, 3]
    frames = [step for episode in episodes for step in episode]
    import dataclasses
    # A STOP after WAIT must still see the last motor action.
    sequence = [dataclasses.replace(frames[0], step_index=i, action_kind=action)
                for i, action in enumerate((6, 8, 8, 9))]
    replay = _extract_training_samples([sequence], all_samples=True, motor_prior=True)
    assert [sample["prev_action_idx"] for sample in replay] == [10, 6, 6, 6]


def test_dry_run_checkpoint_restore_tracks_episode_provenance_and_rejects_real_checkpoints(tmp_path):
    import torch
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    source = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    source.subpixel_offset_weights_loaded = True
    checkpoint = tmp_path / "dry_run.pt"
    torch.save({
        "model_state_dict": source.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "subpixel_offset_weights_loaded": True,
        "training_episode_ids": ["demo_56", "demo_57"],
        "seed": 7,
        "steps": 60,
    }, checkpoint)

    restored = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    metadata = load_dry_run_diagnostic_checkpoint(restored, checkpoint, model_backend="gui_actor_3b")
    assert metadata is not None
    assert metadata["training_episode_ids"] == ["demo_56", "demo_57"]
    assert metadata["subpixel_offset_weights_loaded"] is True
    assert restored.subpixel_offset_weights_loaded is True

    real_checkpoint = tmp_path / "real_step4.pt"
    torch.save({"model_state_dict": source.state_dict(), "model_backend": "gui_actor_3b", "dry_run": False}, real_checkpoint)
    untouched = MSGUIActorSinglePassVLA(dry_run=True, query_dim=16, backbone_hidden_dim=32)
    before = untouched.subpixel_offset_head.proj[-1].weight.detach().clone()
    assert load_dry_run_diagnostic_checkpoint(untouched, real_checkpoint, model_backend="gui_actor_3b") is None
    assert torch.equal(before, untouched.subpixel_offset_head.proj[-1].weight)


def test_checkpoint_held_out_status_requires_disjoint_episode_ids_and_records_hash(tmp_path):
    import hashlib
    import torch
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    t0 = 150_000_000
    episode = [LeRobotV3TrajectoryEpisode(
        episode_id="ep_eval",
        step_index=0,
        video_frame_index=0,
        frame_present_ns=t0,
        action_event_ns=t0 + 2_000_000,
        screen_width=640,
        screen_height=400,
        dpi_scale=1.0,
        task_instruction="Click the blue button",
        action_kind=0,
        target_xy=(0.5, 0.5),
        pixel_diff_ratio=0.05,
        image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, (60, 120, 240)),
    )]
    rec_dir = tmp_path / "heldout"
    save_lerobot_v3_shards([episode], rec_dir)
    with pytest.raises(FileNotFoundError, match="Requested Phase 3 checkpoint"):
        run_phase3_overfit_check(
            [rec_dir], checkpoint_path=str(tmp_path / "missing_latest.pt"),
            model_backend="gui_actor_3b", dry_run=True, steps=0, output_path=None,
        )
    model = MSGUIActorSinglePassVLA(
        dry_run=True, max_pixels=1003520, lora_layers=0,
        train_pointer_head=True, enable_rolling_kv=False,
        enable_flow_drag=False, enable_token_pruning=False,
    )
    latest_alias_dir = tmp_path / "step4_results_latest"
    latest_alias_dir.mkdir()
    checkpoint = latest_alias_dir / "historical_epoch8.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "training_episode_ids": ["ep_train"],
        "windows_train_episode_ids": ["ep_train"],
        "windows_val_episode_ids": ["ep_eval"],
        "windows_split_disjoint": True,
        "run_id": "step4-v3-epoch-8",
    }, checkpoint)
    expected_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = run_phase3_overfit_check(
        [rec_dir], checkpoint_path=str(checkpoint), model_backend="gui_actor_3b",
        dry_run=True, steps=0, max_samples=4, output_path=None,
    )
    assert report["checkpoint_loaded"] is True
    assert report["checkpoint_provenance"]["sha256"] == expected_hash
    assert report["checkpoint_provenance"]["run_label"] == "step4-v3-epoch-8"
    assert report["checkpoint_provenance"]["freshness_status"] == "unverified"
    assert report["checkpoint_provenance"]["latest_status"] == "not_asserted"
    assert report["qa_eligible_episode_ids"] == ["ep_eval"]
    assert report["evaluation_episode_ids"] == ["ep_eval"]
    assert report["train_eval_episode_overlap"] == []
    assert report["held_out_validation_passed"] is True
    assert report["held_out_validation_blockers"] == []
    assert report["split_provenance"]["checkpoint_validation_episode_ids"] == ["ep_eval"]
    assert report["split_provenance"]["checkpoint_split_disjoint"] is True

    # The production trainer's actual metadata key must verify the same split.
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "windows_train_episode_ids": ["ep_train"],
        "windows_val_episode_ids": ["ep_eval"],
        "windows_episode_split_disjoint": True,
        "run_id": "trainer-production-split-key",
    }, checkpoint)
    trainer_key_report = run_phase3_overfit_check(
        [rec_dir], checkpoint_path=str(checkpoint), model_backend="gui_actor_3b",
        dry_run=True, steps=0, max_samples=4, output_path=None,
    )
    assert trainer_key_report["held_out_validation_passed"] is True
    assert trainer_key_report["split_provenance"]["checkpoint_split_claim"] is True

    # Evaluating only one member of a declared multi-episode validation split
    # must not be reported as a complete held-out validation run.
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "windows_train_episode_ids": ["ep_train"],
        "windows_val_episode_ids": ["ep_eval", "ep_eval_2"],
        "windows_split_disjoint": True,
        "run_id": "partial-validation-run",
    }, checkpoint)
    partial_validation_report = run_phase3_overfit_check(
        [rec_dir], checkpoint_path=str(checkpoint), model_backend="gui_actor_3b",
        dry_run=True, steps=0, max_samples=4, output_path=None,
    )
    assert partial_validation_report["held_out_validation_passed"] is False
    assert "evaluation_episodes_not_in_checkpoint_validation_split" in partial_validation_report[
        "held_out_validation_blockers"
    ]

    # An explicit overlap in the recorded training split must fail the held-out claim.
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "windows_train_episode_ids": ["ep_eval"],
        "windows_val_episode_ids": ["ep_eval"],
        "windows_split_disjoint": False,
        "run_id": "overlapping-run",
    }, checkpoint)
    overlap_report = run_phase3_overfit_check(
        [rec_dir], checkpoint_path=str(checkpoint), model_backend="gui_actor_3b",
        dry_run=True, steps=0, max_samples=4, output_path=None,
    )
    assert overlap_report["held_out_validation_passed"] is False
    assert overlap_report["split_provenance"]["checkpoint_train_validation_overlap"] == ["ep_eval"]
    assert "training_evaluation_episode_overlap" in overlap_report["held_out_validation_blockers"]

    # A disjoint but unlisted evaluation episode is not the checkpoint's held-out split.
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "windows_train_episode_ids": ["ep_train"],
        "windows_val_episode_ids": ["ep_other"],
        "windows_split_disjoint": True,
        "run_id": "evaluation-not-in-validation",
    }, checkpoint)
    wrong_split_report = run_phase3_overfit_check(
        [rec_dir], checkpoint_path=str(checkpoint), model_backend="gui_actor_3b",
        dry_run=True, steps=0, max_samples=4, output_path=None,
    )
    assert wrong_split_report["held_out_validation_passed"] is False
    assert "evaluation_episodes_not_in_checkpoint_validation_split" in wrong_split_report[
        "held_out_validation_blockers"
    ]

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_backend": "gui_actor_3b",
        "dry_run": True,
        "windows_train_episode_ids": ["ep_train", "ep_train"],
        "windows_val_episode_ids": ["ep_eval"],
        "windows_split_disjoint": True,
    }, checkpoint)
    with pytest.raises(ValueError, match="training episode IDs contain duplicates"):
        run_phase3_overfit_check(
            [rec_dir], checkpoint_path=str(checkpoint), model_backend="gui_actor_3b",
            dry_run=True, steps=0, max_samples=4, output_path=None,
        )


def test_coverage_audit_rejects_duplicate_episode_ids_across_roots(tmp_path):
    episode = [LeRobotV3TrajectoryEpisode(
        episode_id="duplicate_episode",
        step_index=0,
        video_frame_index=0,
        frame_present_ns=210_000_000,
        action_event_ns=212_000_000,
        screen_width=640,
        screen_height=400,
        dpi_scale=1.0,
        task_instruction="Click the blue button",
        action_kind=0,
        target_xy=(0.5, 0.5),
        pixel_diff_ratio=0.05,
        image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, (60, 120, 240)),
    )]
    first = tmp_path / "first"
    second = tmp_path / "second"
    save_lerobot_v3_shards([episode], first)
    save_lerobot_v3_shards([episode], second)
    with pytest.raises(RuntimeError, match="duplicate episode_id makes provenance ambiguous"):
        audit_recorded_coverage([first, second])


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
    assert saved["training_samples"] == saved["evaluation_samples"] == saved["overfit_samples"]
    assert saved["training_episode_ids"] == saved["evaluation_episode_ids"]
    assert saved["train_eval_episode_overlap"] == saved["evaluation_episode_ids"]
    assert saved["metric_scope"] == "memorization_diagnostic_not_held_out_validation"
    assert saved["held_out_validation_passed"] is False
    assert "evaluation_dataset_also_used_for_training" in saved["held_out_validation_blockers"]
    assert saved["checkpoint_provenance"]["run_label"] == "unspecified_run"
    assert saved["checkpoint_loaded"] is False
    assert saved["model_initialization"] == "dry_run_initialization"
    assert saved["subpixel_gate_candidate_samples_per_forward"] > 0
    assert 0.0 <= saved["subpixel_gate_positive_fraction"] <= 1.0
    assert saved["action_type_acc_pct"] >= 99.0
    assert max(saved["sharp_bbox_acc_pct"], saved["subpixel_bbox_acc_pct"]) >= 98.0
    assert saved["final_loss"] < saved["initial_loss"]


def test_coverage_audit_excludes_qa_failed_episode_from_gate3(tmp_path, monkeypatch):
    """Malformed and >5ms episodes are reported but cannot enter Gate 3 samples."""
    from avcs.train import overfit_check

    t0 = 400_000_000
    good = [LeRobotV3TrajectoryEpisode(
        episode_id="ep_good",
        step_index=i,
        video_frame_index=i,
        frame_present_ns=t0 + i * 50_000_000,
        action_event_ns=t0 + i * 50_000_000 + 2_000_000,
        screen_width=640,
        screen_height=400,
        dpi_scale=1.0,
        task_instruction="Click target",
        action_kind=0,
        target_xy=(0.5, 0.5),
        image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, (220, 70, 70)),
    ) for i in range(2)]
    bad = [LeRobotV3TrajectoryEpisode(
        episode_id="ep_bad",
        step_index=0,
        video_frame_index=0,
        frame_present_ns=t0,
        action_event_ns=t0 - 1,
        screen_width=640,
        screen_height=400,
        dpi_scale=1.0,
        task_instruction="Bad timestamp",
        action_kind=1,
        target_xy=(0.5, 0.5),
        image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, (70, 200, 90)),
    )]
    stale = [LeRobotV3TrajectoryEpisode(
        episode_id="ep_stale",
        step_index=i,
        video_frame_index=i,
        frame_present_ns=t0 + i * 50_000_000,
        action_event_ns=t0 + i * 50_000_000 + 8_000_000,
        screen_width=640,
        screen_height=400,
        dpi_scale=1.0,
        task_instruction="Stale timestamp",
        action_kind=0,
        target_xy=(0.5, 0.5),
        image_bytes=_make_distinct_ui_jpeg(640, 400, 0.5, 0.5, (70, 120, 220)),
    ) for i in range(2)]
    rec_dir = tmp_path / "qa_filter"
    save_lerobot_v3_shards([good, bad, stale], rec_dir)

    coverage = audit_recorded_coverage([rec_dir])
    assert coverage["episode_count"] == 1
    assert coverage["qa_passed_episodes"] == 1
    assert coverage["qa_rejected_episodes"] == 2
    assert coverage["episodes"][0][0].episode_id == "ep_good"
    rejected = [row for row in coverage["episodes_detail"] if not row["qa_valid"]]
    assert len(rejected) == 2
    assert {row["episode_id"] for row in rejected} == {"ep_bad", "ep_stale"}
    assert all(row["included_in_gate3"] is False for row in rejected)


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
        seed=123,
        save_model_path=str(tmp_path / "dry_run_model.pt"),
        export_overlays_dir=str(ov_dir),
        export_overlays_count=4,
    )
    assert report["overfit_samples"] == 4
    assert report["training_performed"] is False
    assert report["evaluation_mode"] == "inference_only"
    assert report["gate3_passed"] is False
    assert report["training_samples"] == 0
    assert report["checkpoint_loaded"] is False
    assert report["held_out_validation_passed"] is False
    assert report["evaluation_independence"] == "dry_run_initialization_inference_only"
    assert report["spatial_bbox_samples"] == 1
    assert report["spatial_supervision_samples"] == 1
    assert len(report["spatial_sample_diagnostics"]) == 1
    diag = report["spatial_sample_diagnostics"][0]
    assert diag["episode_id"] == "ep_spatial_split"
    assert diag["step_index"] == 0
    assert diag["action"] == "left_click"
    assert diag["sharp_error_px"] >= 0.0
    assert diag["subpixel_error_px"] >= 0.0
    assert isinstance(diag["sharp_bbox_hit"], bool)
    assert report["seed"] == 123
    assert report["saved_model_path"] == str(tmp_path / "dry_run_model.pt")
    import torch
    saved_model = torch.load(tmp_path / "dry_run_model.pt", map_location="cpu", weights_only=False)
    assert saved_model["dry_run"] is True
    assert saved_model["checkpoint_loaded"] is False
    assert saved_model["metric_scope"] == "inference_only_not_overfit"
    assert saved_model["training_episode_ids"] == report["training_episode_ids"]
    assert report["overall_sharp_bbox_acc_pct"] <= 25.0
    assert report["overall_subpixel_bbox_acc_pct"] <= 25.0
    assert report["overlays_exported"] == 4
    assert len(list(ov_dir.glob("*.png"))) == 4
    assert report["preserve_aspect"] is False


def test_overfit_check_native_aspect_and_stage2_payload_metrics(tmp_path):
    """preserve_aspect=True for gui_actor_3b avoids 640x400 squish and logs scroll/drag/key payload metrics."""
    t0 = 300_000_000
    steps = [
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_s2_payload",
            step_index=0,
            video_frame_index=0,
            frame_present_ns=t0,
            action_event_ns=t0 + 2_000_000,
            screen_width=1920,
            screen_height=1080,
            dpi_scale=1.0,
            task_instruction="Drag slider across window",
            action_kind=4,
            cursor_pre_xy=(0.2, 0.3),
            target_xy=(0.7, 0.3),
            drag_trajectory_xy=[(0.2, 0.3), (0.45, 0.3), (0.7, 0.3)],
            pixel_diff_ratio=0.05,
            image_bytes=_make_distinct_ui_jpeg(1920, 1080, 0.7, 0.3, (220, 70, 70)),
        ),
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_s2_payload",
            step_index=1,
            video_frame_index=1,
            frame_present_ns=t0 + 50_000_000,
            action_event_ns=t0 + 52_000_000,
            screen_width=1920,
            screen_height=1080,
            dpi_scale=1.0,
            task_instruction="Scroll down page",
            action_kind=5,
            cursor_pre_xy=(0.5, 0.5),
            target_xy=(0.5, 0.5),
            scroll_delta=(0.0, -5.0),
            pixel_diff_ratio=0.05,
            image_bytes=_make_distinct_ui_jpeg(1920, 1080, 0.5, 0.5, (70, 200, 90)),
        ),
        LeRobotV3TrajectoryEpisode(
            episode_id="ep_s2_payload",
            step_index=2,
            video_frame_index=2,
            frame_present_ns=t0 + 100_000_000,
            action_event_ns=t0 + 102_000_000,
            screen_width=1920,
            screen_height=1080,
            dpi_scale=1.0,
            task_instruction="Press Ctrl+C",
            action_kind=6,
            cursor_pre_xy=(0.5, 0.5),
            target_xy=(0.5, 0.5),
            hotkey_ids=[67],
            typed_text="ctrl+c",
            pixel_diff_ratio=0.05,
            image_bytes=_make_distinct_ui_jpeg(1920, 1080, 0.5, 0.5, (70, 110, 220)),
        ),
    ]
    rec_dir = tmp_path / "s2_payload_ep"
    save_lerobot_v3_shards([steps], rec_dir)

    import torch
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    meta_ckpt = tmp_path / "stage2_meta.pt"
    diagnostic_model = MSGUIActorSinglePassVLA(
        dry_run=True, max_pixels=1003520, lora_layers=0, train_pointer_head=True,
        enable_rolling_kv=True, enable_flow_drag=True, enable_token_pruning=False,
    )
    torch.save({
        "model_state_dict": diagnostic_model.state_dict(),
        "model_backend": "gui_actor_3b", "dry_run": True,
        "rolling_kv_enabled": True, "flow_drag_trained": True,
        "training_episode_ids": ["other_episode"],
    }, meta_ckpt)
    ov_dir = tmp_path / "overlays_s2"
    report = run_phase3_overfit_check(
        [rec_dir],
        checkpoint_path=str(meta_ckpt),
        model_backend="gui_actor_3b",
        dry_run=True,
        steps=0,
        max_samples=8,
        output_path=str(tmp_path / "s2_report.json"),
        export_overlays_dir=str(ov_dir),
        export_overlays_count=3,
    )
    assert report["preserve_aspect"] is True
    assert report["training_performed"] is False
    assert report["evaluation_mode"] == "inference_only"
    assert report["checkpoint_loaded"] is True
    assert report["checkpoint_provenance"]["sha256"] is not None
    assert len(report["checkpoint_provenance"]["sha256"]) == 64
    assert report["checkpoint_provenance"]["run_label"] == "unspecified_run"
    assert report["gate3_passed"] is False
    assert report["rolling_kv_enabled"] is True
    assert report["flow_drag_enabled"] is True
    assert report["overlays_exported"] == 3
    pm = report["payload_metrics"]
    assert pm["scroll_eval_samples"] == 1
    assert pm["scroll_delta_l1"] is not None
    assert pm["drag_eval_samples"] == 1
    assert pm["drag_waypoint_l1"] is not None
    assert pm["drag_endpoint_l1"] is not None
    assert pm["key_eval_samples"] == 1
    assert pm["hid_acc_pct"] is not None
    assert pm["modifier_acc_pct"] is not None


