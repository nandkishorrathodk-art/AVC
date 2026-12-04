"""Tests for Phase 3 PureRGBVLAPolicy multi-res shapes/gradients, ablations, profiler, and TRT gate."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from avcs.models.vla_cortex import PureRGBVLAPolicy
from avcs.runtime.vla_profiler import profile_vla_stateful_session
from avcs.train.trt_export import TRTExportConfig, export_and_verify_trt_plan
from benchmarks.benchmark_lerobot_v3_loader import (
    run_lerobot_v3_loader_benchmark,
    verify_lerobot_patch_invariants,
)


@pytest.mark.parametrize(
    "height,width",
    [
        (800, 1280),
        (1050, 1680),
        (1080, 1920),
        (1440, 2560),
    ],
)
def test_pure_rgb_vla_policy_multires_forward_and_backward(height: int, width: int) -> None:
    policy = PureRGBVLAPolicy(
        target_token_budget=128,
        max_history_steps=8,
        enable_token_pruning=True,
        token_pruner_trained=True,
        train_token_pruner=True,
    )
    policy.train()

    x = torch.rand((1, 3, height, width), dtype=torch.float32)
    cursor = torch.tensor([[0.42, 0.65]], dtype=torch.float32)
    out = policy(images=x, goals=["Click Save"], cursor_xy=cursor, force_drag=True)

    assert out.target_coords.shape == (1, 2)
    assert out.subpixel_coords.shape == (1, 2)
    assert out.action_logits.shape == (1, 10)
    assert out.drag_trajectory is not None
    assert out.drag_trajectory.shape[0] == 1
    assert out.pruned_token_count <= 128

    loss = out.target_coords.sum() + out.action_logits.sum() + out.drag_trajectory.sum()
    loss.backward()

    checked_grads = [
        p.grad
        for name, p in policy.named_parameters()
        if p.requires_grad and ("patch_pointer" in name or "parallel_heads" in name or "drag_expert" in name)
    ]
    assert checked_grads and any(g is not None for g in checked_grads)
    assert all(torch.isfinite(g).all() for g in checked_grads if g is not None)


def test_pure_rgb_vla_policy_ablations_token_budget_and_kv_window() -> None:
    policy_small_kv = PureRGBVLAPolicy(
        target_token_budget=64,
        max_history_steps=4,
        enable_token_pruning=True,
        token_pruner_trained=True,
    )
    policy_large_kv = PureRGBVLAPolicy(
        target_token_budget=256,
        max_history_steps=16,
        enable_token_pruning=True,
        token_pruner_trained=True,
    )

    img = torch.rand((1, 3, 256, 384), dtype=torch.float32)

    # In train mode without train_token_pruner=True, ShowUITokenPruner stays fail-closed (full sequence)
    out_train_unopted = policy_small_kv(images=img, goals=["Open menu"], force_drag=False)
    assert out_train_unopted.pruned_token_count == 1536

    # In eval mode with enable_token_pruning=True and token_pruner_trained=True, budgets enforce pruning
    policy_small_kv.eval()
    policy_large_kv.eval()
    out_small = policy_small_kv(images=img, goals=["Open menu"], force_drag=False)
    out_large = policy_large_kv(images=img, goals=["Open menu"], force_drag=True)

    assert out_small.pruned_token_count == 64
    assert out_large.pruned_token_count == 256
    assert out_small.memory_state.max_history_steps == 4
    assert out_large.memory_state.max_history_steps == 16
    assert (out_small.drag_trajectory is not None) == (out_small.action_type == "drag_start")
    assert out_large.drag_trajectory is not None


def test_vla_profiler_100_step_stateful_session_keeps_history_bounded(tmp_path: Path) -> None:
    out_json = tmp_path / "vla_profile_100.json"
    rep = profile_vla_stateful_session(
        backend="pure_rgb",
        steps=100,
        resolution_hw=(128, 192),
        max_history_steps=16,
        max_p95_ms=5000.0,
    )
    out_json.write_text(str(rep), encoding="utf-8")
    assert rep["steps"] == 100
    assert rep["rolling_history_bounded"] is True
    assert 1 <= rep["max_observed_history_len"] <= 16
    assert rep["max_observed_history_len"] == 16
    assert rep["warm_p50_ms"] > 0.0 and rep["warm_p95_ms"] >= rep["warm_p50_ms"]
    assert 16 in rep["rss_samples_mb"] and 100 in rep["rss_samples_mb"]


def test_trt_export_precision_policy_and_static_runner_parity() -> None:
    with pytest.raises(ValueError, match="Pointer head"):
        TRTExportConfig(backbone_precision="fp8", pointer_head_precision="fp8").validate()

    cfg = TRTExportConfig(
        backbone_precision="fp8",
        pointer_head_precision="bf16",
        target_resolution_hw=(128, 192),
        atol=1e-4,
    )
    report = export_and_verify_trt_plan(cfg, require_live_trt=False)
    assert report["precision_policy_verified"] is True
    assert report["parity_gate"]["passed"] is True
    assert report["parity_gate"]["max_coord_diff"] <= 1e-4

    if not report["runtime"]["live_trt_ready"]:
        with pytest.raises(RuntimeError, match="Fail-closed TRT export"):
            export_and_verify_trt_plan(cfg, require_live_trt=True)


def test_lerobot_v3_loader_benchmark_and_patch_invariants() -> None:
    inv = verify_lerobot_patch_invariants()
    assert inv["passed"] is True

    rep = run_lerobot_v3_loader_benchmark(
        shard_dir=None,
        num_workers=0,
        batch_size=4,
        target_size=(256, 256),
        epochs=1,
        synthetic_episodes=2,
        synthetic_steps=4,
    )
    assert rep["patch_invariants"]["passed"] is True
    assert rep["total_frames_yielded"] == 8
    assert rep["decoded_frames_per_sec"] > 0.0
    assert rep["loader_wait_p95_ms"] >= rep["loader_wait_p50_ms"]
    assert rep["batch_consume_p95_ms"] >= rep["batch_consume_p50_ms"]
    assert rep["end_to_end_decoded_frames_per_sec"] <= rep["decoded_frames_per_sec"]
