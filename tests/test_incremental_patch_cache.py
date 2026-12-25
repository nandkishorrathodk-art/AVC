"""Unit tests for IncrementalVisualPatchCache (Pure-RGB 28x28 patch reuse)."""
from __future__ import annotations

import torch

from avcs.models.incremental_patch_cache import IncrementalVisualPatchCache


def test_static_frame_reuses_100_percent_and_matches_exact_features():
    cache = IncrementalVisualPatchCache(patch_size=28, dilate_radius=0, max_stale_steps=4)
    frame = torch.rand(1, 3, 280, 448)  # 10x16 = 160 patches

    d0 = cache.plan(frame)
    assert d0.full_recompute is True and d0.reason == "initial_frame"
    assert d0.total_patches == 160 and d0.changed_indices.numel() == 160

    full_feats = torch.randn(1, 160, 64)
    out0 = cache.apply(d0, full_feats)
    assert torch.equal(out0, full_feats)

    d1 = cache.plan(frame)
    assert d1.full_recompute is False and d1.reason == "static_reuse"
    assert d1.changed_indices.numel() == 0 and d1.changed_fraction == 0.0
    out1 = cache.apply(d1, torch.empty(1, 0, 64))
    assert torch.equal(out1, full_feats)


def test_localized_edit_updates_only_changed_patches_and_respects_dilation():
    cache = IncrementalVisualPatchCache(patch_size=28, mean_diff_threshold=0.01, max_diff_threshold=0.05, dilate_radius=1)
    frame0 = torch.zeros(1, 3, 280, 448)  # 10x16 = 160 patches
    d0 = cache.plan(frame0)
    base_feats = torch.zeros(1, 160, 16)
    cache.apply(d0, base_feats)

    # Flip one single patch at (row=4, col=6)
    frame1 = frame0.clone()
    frame1[:, :, 4 * 28 : 5 * 28, 6 * 28 : 7 * 28] = 1.0
    d1 = cache.plan(frame1)
    assert d1.full_recompute is False and d1.reason == "incremental"
    # With dilate_radius=1, a single interior patch expands to 3x3 = 9 patches.
    assert d1.changed_indices.numel() == 9
    assert d1.changed_mask[4, 6].item() is True
    assert d1.changed_mask[3, 5].item() is True

    updates = torch.ones(1, 9, 16) * 7.0
    merged = cache.apply(d1, updates)
    assert torch.all(merged[0, d1.changed_indices] == 7.0)
    assert float(merged[0, 0].sum().item()) == 0.0


def test_high_change_stale_ceiling_and_resolution_change_force_full_recompute():
    cache = IncrementalVisualPatchCache(patch_size=28, full_recompute_ratio=0.5, max_stale_steps=2)
    f0 = torch.zeros(1, 3, 112, 112)  # 4x4 = 16 patches
    d0 = cache.plan(f0)
    cache.apply(d0, torch.randn(1, 16, 8))

    # 2 static steps hit max_stale_refresh on step 3
    cache.apply(cache.plan(f0), torch.empty(1, 0, 8))
    cache.apply(cache.plan(f0), torch.empty(1, 0, 8))
    d_stale = cache.plan(f0)
    assert d_stale.full_recompute is True and d_stale.reason == "max_stale_refresh"
    cache.apply(d_stale, torch.randn(1, 16, 8))

    # Massive change (>50% patches) forces full recompute
    f_big = torch.ones(1, 3, 112, 112)
    d_big = cache.plan(f_big)
    assert d_big.full_recompute is True and d_big.reason == "high_change_ratio"
    cache.apply(d_big, torch.randn(1, 16, 8))

    # Resolution change forces full recompute
    f_res = torch.ones(1, 3, 140, 112)
    d_res = cache.plan(f_res)
    assert d_res.full_recompute is True and d_res.reason == "grid_changed"


def test_drift_accumulation_dark_uint8_fallback_fraction_and_stale_diff():
    # 1. Slow sub-threshold drift accumulates against last recomputed pixels instead of slipping through.
    cache = IncrementalVisualPatchCache(
        patch_size=28,
        mean_diff_threshold=0.015,
        max_diff_threshold=0.08,
        dilate_radius=0,
        full_recompute_ratio=0.70,
        max_stale_steps=16,
    )
    base = torch.zeros(1, 3, 56, 56)  # 2x2 = 4 patches
    cache.apply(cache.plan(base), torch.zeros(1, 4, 4))

    step1 = base.clone()
    step1[:, :, :28, :28] = 0.010  # below 0.015
    d1 = cache.plan(step1)
    assert d1.full_recompute is False and d1.changed_indices.numel() == 0
    cache.apply(d1, torch.empty(1, 0, 4))

    step2 = base.clone()
    step2[:, :, :28, :28] = 0.020  # +0.010 from step1, +0.020 from last recomputed base -> must fire!
    d2 = cache.plan(step2)
    assert d2.full_recompute is False and d2.changed_indices.tolist() == [0]
    assert d2.mean_patch_diff > 0.0

    # 2. Dark uint8 frame (max == 1) normalizes as 1/255 (~0.0039), not 1.0.
    c_u8 = IncrementalVisualPatchCache(patch_size=28, mean_diff_threshold=0.015, max_diff_threshold=0.08)
    c_u8.apply(c_u8.plan(torch.zeros(1, 3, 28, 28, dtype=torch.uint8)), torch.zeros(1, 1, 4))
    dark_u8 = torch.ones(1, 3, 28, 28, dtype=torch.uint8)
    d_dark = c_u8.plan(dark_u8)
    assert d_dark.full_recompute is False and d_dark.reason == "static_reuse"
    assert d_dark.max_patch_diff < 0.01

    # 3. high_change_ratio reports changed_fraction == 1.0 (matches changed_indices == all).
    c_fb = IncrementalVisualPatchCache(patch_size=28, full_recompute_ratio=0.50, max_stale_steps=1)
    c_fb.apply(c_fb.plan(torch.zeros(1, 3, 56, 56)), torch.zeros(1, 4, 4))
    big = torch.zeros(1, 3, 56, 56)
    big[:, :, :28, :] = 1.0  # 2/4 = 0.50 >= full_recompute_ratio
    d_fb = c_fb.plan(big)
    assert d_fb.full_recompute is True and d_fb.reason == "high_change_ratio"
    assert d_fb.changed_fraction == 1.0 and d_fb.changed_indices.numel() == 4

    # 4. max_stale_refresh reports actual non-zero frame diff instead of hardcoded 0.0.
    c_fb.apply(d_fb, torch.zeros(1, 4, 4))
    c_fb.apply(c_fb.plan(big), torch.empty(1, 0, 4))  # step 1 since full
    nudged = big.clone()
    nudged[:, :, 0, 0] = 0.5
    d_stale = c_fb.plan(nudged)
    assert d_stale.full_recompute is True and d_stale.reason == "max_stale_refresh"
    assert d_stale.mean_patch_diff > 0.0 and d_stale.max_patch_diff > 0.4
