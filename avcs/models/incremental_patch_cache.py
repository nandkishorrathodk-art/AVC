"""Pure-RGB incremental 28x28 visual patch cache (opt-in research prototype).

Exploits the high temporal redundancy of desktop GUIs: between consecutive control
steps, only a small subset of 28x28 merged visual patches typically change (cursor
motion, typed characters, hover states, button highlights).

This module is strictly Pure-RGB (zero DOM, zero OCR, zero window scraping),
version-independent, and fail-closed:
  - Always recomputes 100% of patches on first frame, resolution change, or after
    ``max_stale_steps`` steps to bound floating-point / hidden-state drift.
  - Falls back cleanly to full-frame recomputation whenever the changed fraction
    exceeds ``full_recompute_ratio`` (e.g. Alt-Tab, scroll, new window).
  - Supports 1-cell spatial dilation so hover borders / cursor shadows never clip.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class PatchDiffResult:
    """Per-frame patch change plan returned by ``IncrementalVisualPatchCache.plan``."""

    full_recompute: bool
    reason: str
    grid_hw: Tuple[int, int]
    total_patches: int
    changed_indices: torch.Tensor   # 1D int64 indices into flattened (gh*gw,) grid
    changed_mask: torch.Tensor      # 2D bool mask (gh, gw)
    changed_fraction: float
    mean_patch_diff: float
    max_patch_diff: float
    stale_step_count: int


class IncrementalVisualPatchCache:
    """Tracks changed 28x28 patches across frames and scatters updated embeddings."""

    def __init__(
        self,
        patch_size: int = 28,
        mean_diff_threshold: float = 0.015,
        max_diff_threshold: float = 0.08,
        dilate_radius: int = 0,
        full_recompute_ratio: float = 0.70,
        max_stale_steps: int = 16,
        input_range: str = "auto",
    ) -> None:
        if patch_size < 1:
            raise ValueError("patch_size must be >= 1")
        if not 0.0 < full_recompute_ratio <= 1.0:
            raise ValueError("full_recompute_ratio must be in (0, 1]")
        if input_range not in ("auto", "0_1", "0_255"):
            raise ValueError(f"input_range must be 'auto', '0_1', or '0_255', got {input_range!r}")
        self.patch_size = int(patch_size)
        self.mean_diff_threshold = float(mean_diff_threshold)
        self.max_diff_threshold = float(max_diff_threshold)
        self.dilate_radius = max(0, int(dilate_radius))
        self.full_recompute_ratio = float(full_recompute_ratio)
        self.max_stale_steps = max(1, int(max_stale_steps))
        self.input_range = input_range

        self._prev_frame: Optional[torch.Tensor] = None
        self._cached_features: Optional[torch.Tensor] = None
        self._grid_hw: Optional[Tuple[int, int]] = None
        self._steps_since_full: int = 0
        self._pending_commit: Optional[Tuple[PatchDiffResult, torch.Tensor, int, bool]] = None

    def clear(self) -> None:
        """Invalidate cached frame pixels and patch embeddings."""
        self._prev_frame = None
        self._cached_features = None
        self._grid_hw = None
        self._steps_since_full = 0
        self._pending_commit = None

    def _normalize_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """Convert (3,H,W) or (1,3,H,W) tensor to float32 in [0, 1] shaped (1,3,H,W)."""
        if frame.dim() == 3:
            f = frame.unsqueeze(0)
        elif frame.dim() == 4 and frame.shape[0] == 1:
            f = frame
        else:
            raise ValueError(f"Expected frame shape (3,H,W) or (1,3,H,W), got {tuple(frame.shape)}")
        is_uint8 = f.dtype == torch.uint8
        f = f.detach().float()
        if is_uint8 or self.input_range == "0_255":
            f = f / 255.0
        elif self.input_range == "auto" and f.numel() > 0 and bool(torch.isfinite(f).all()) and float(f.max().item()) > 1.5:
            f = f / 255.0
        return f

    def _pad_to_grid(self, frame: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, _, h, w = frame.shape
        ps = self.patch_size
        pad_h = (ps - (h % ps)) % ps
        pad_w = (ps - (w % ps)) % ps
        if pad_h or pad_w:
            frame = F.pad(frame, (0, pad_w, 0, pad_h), mode="replicate")
        gh = frame.shape[2] // ps
        gw = frame.shape[3] // ps
        return frame, (gh, gw)

    def plan(self, frame: torch.Tensor) -> PatchDiffResult:
        """Determine which merged patches must be recomputed for ``frame``."""
        cur_raw = self._normalize_frame(frame)
        is_finite = bool(torch.isfinite(cur_raw).all())
        if not is_finite:
            # Fail closed: never reuse cached pixels or poison _prev_frame with NaN/Inf.
            cur_safe, (gh, gw) = self._pad_to_grid(torch.nan_to_num(cur_raw, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0))
            total = gh * gw
            device = cur_safe.device
            self._pending_commit = None
            all_idx = torch.arange(total, device=device, dtype=torch.long)
            return PatchDiffResult(
                full_recompute=True,
                reason="non_finite_frame",
                grid_hw=(gh, gw),
                total_patches=total,
                changed_indices=all_idx,
                changed_mask=torch.ones((gh, gw), device=device, dtype=torch.bool),
                changed_fraction=1.0,
                mean_patch_diff=1.0,
                max_patch_diff=1.0,
                stale_step_count=0,
            )
        cur, (gh, gw) = self._pad_to_grid(cur_raw.clamp(0.0, 1.0))
        total = gh * gw
        device = cur.device

        # Fail-closed full recompute on first frame, resolution shift, or stale ceiling.
        if self._prev_frame is None or self._grid_hw != (gh, gw) or self._prev_frame.device != device:
            reason = "initial_frame" if self._prev_frame is None else "grid_changed"
            all_idx = torch.arange(total, device=device, dtype=torch.long)
            res = PatchDiffResult(
                full_recompute=True,
                reason=reason,
                grid_hw=(gh, gw),
                total_patches=total,
                changed_indices=all_idx,
                changed_mask=torch.ones((gh, gw), device=device, dtype=torch.bool),
                changed_fraction=1.0,
                mean_patch_diff=1.0,
                max_patch_diff=1.0,
                stale_step_count=0,
            )
            self._pending_commit = (res, cur.clone(), 0, True)
            return res

        # Compute per-patch L1 statistics directly on RGB pixels against last recomputed state.
        ps = self.patch_size
        abs_diff = (cur - self._prev_frame).abs()  # (1, 3, gh*ps, gw*ps)
        patches = abs_diff.view(3, gh, ps, gw, ps).permute(1, 3, 0, 2, 4).reshape(gh, gw, -1)
        patch_mean = patches.mean(dim=-1)
        patch_max = patches.amax(dim=-1)
        mean_d = float(patch_mean.mean().item())
        max_d = float(patch_max.max().item())

        if self._steps_since_full >= self.max_stale_steps:
            all_idx = torch.arange(total, device=device, dtype=torch.long)
            res = PatchDiffResult(
                full_recompute=True,
                reason="max_stale_refresh",
                grid_hw=(gh, gw),
                total_patches=total,
                changed_indices=all_idx,
                changed_mask=torch.ones((gh, gw), device=device, dtype=torch.bool),
                changed_fraction=1.0,
                mean_patch_diff=mean_d,
                max_patch_diff=max_d,
                stale_step_count=0,
            )
            self._pending_commit = (res, cur.clone(), 0, True)
            return res

        mask = (patch_mean > self.mean_diff_threshold) | (patch_max > self.max_diff_threshold)
        if self.dilate_radius > 0 and bool(mask.any()):
            k = 2 * self.dilate_radius + 1
            dilated = F.max_pool2d(
                mask.float().view(1, 1, gh, gw),
                kernel_size=k,
                stride=1,
                padding=self.dilate_radius,
            )
            mask = dilated.view(gh, gw) > 0.5

        changed_indices = torch.nonzero(mask.flatten(), as_tuple=False).squeeze(-1).long()
        frac = float(changed_indices.numel()) / max(1, total)

        if frac >= self.full_recompute_ratio:
            all_idx = torch.arange(total, device=device, dtype=torch.long)
            res = PatchDiffResult(
                full_recompute=True,
                reason="high_change_ratio",
                grid_hw=(gh, gw),
                total_patches=total,
                changed_indices=all_idx,
                changed_mask=torch.ones((gh, gw), device=device, dtype=torch.bool),
                changed_fraction=1.0,
                mean_patch_diff=mean_d,
                max_patch_diff=max_d,
                stale_step_count=0,
            )
            self._pending_commit = (res, cur.clone(), 0, True)
            return res

        # Defer committing _prev_frame and _steps_since_full until apply() succeeds.
        if bool(mask.any()):
            pix_mask = mask.repeat_interleave(ps, dim=0).repeat_interleave(ps, dim=1)
            next_prev = torch.where(pix_mask.view(1, 1, gh * ps, gw * ps), cur, self._prev_frame)
        else:
            next_prev = self._prev_frame
        next_stale = self._steps_since_full + 1
        res = PatchDiffResult(
            full_recompute=False,
            reason="incremental" if changed_indices.numel() > 0 else "static_reuse",
            grid_hw=(gh, gw),
            total_patches=total,
            changed_indices=changed_indices,
            changed_mask=mask,
            changed_fraction=frac,
            mean_patch_diff=mean_d,
            max_patch_diff=max_d,
            stale_step_count=next_stale,
        )
        self._pending_commit = (res, next_prev, next_stale, False)
        return res

    def apply(
        self,
        diff: PatchDiffResult,
        recomputed_features: torch.Tensor,
    ) -> torch.Tensor:
        """Merge recomputed patch embeddings ``(M, D)`` or ``(1, M, D)`` into cached grid ``(1, K, D)``."""
        feats = recomputed_features
        if feats.dim() == 2:
            feats = feats.unsqueeze(0)
        elif feats.dim() != 3 or feats.shape[0] != 1:
            raise ValueError(f"Expected (M, D) or (1, M, D) features, got {tuple(recomputed_features.shape)}")

        if diff.full_recompute or self._cached_features is None:
            if feats.shape[1] != diff.total_patches:
                raise ValueError(
                    f"Full recompute expected {diff.total_patches} patches, got {feats.shape[1]}"
                )
            self._cached_features = feats.detach().clone()
            if self._pending_commit is not None and self._pending_commit[0] is diff:
                _, next_prev, next_stale, _ = self._pending_commit
                self._prev_frame = next_prev
                self._grid_hw = diff.grid_hw
                self._steps_since_full = next_stale
                self._pending_commit = None
            return self._cached_features.clone()

        if feats.shape[1] != diff.changed_indices.numel():
            raise ValueError(
                f"Incremental apply expected {diff.changed_indices.numel()} changed patches, got {feats.shape[1]}"
            )
        out = self._cached_features.to(device=feats.device, dtype=feats.dtype).clone()
        if diff.changed_indices.numel() > 0:
            idx = diff.changed_indices.to(device=feats.device)
            out[:, idx, :] = feats.detach()
        self._cached_features = out.detach().clone()
        if self._pending_commit is not None and self._pending_commit[0] is diff:
            _, next_prev, next_stale, _ = self._pending_commit
            self._prev_frame = next_prev
            self._grid_hw = diff.grid_hw
            self._steps_since_full = next_stale
            self._pending_commit = None
        return out


__all__ = ["IncrementalVisualPatchCache", "PatchDiffResult"]
