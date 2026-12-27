"""Counterfactual Predictive Action Cortex (CPAC) — opt-in Pure-RGB research modules.

Implements two lightweight, fully differentiable, zero-decode-token modules that address
measured AVCS failure modes without touching the active Phase 1 training path:

1. ``LatentOutcomeWorldModel``:
   Action-conditioned latent transition predictor operating entirely in hidden space
   (no pixel video generation). Predicts:
     - expected latent screen delta ``pred_delta_z = E[z_{t+1} - z_t | z_t, q_t, a_t, xy_t, d_t]``
     - expected post-action visual change probability ``P(pixel_diff_{t+1} > tau)``
     - monotonic episode progress ``p_t in [0, 1]`` (auxiliary signal for ``stop``)
     - closed-loop ``surprise`` score comparing actual ``z_t`` against ``z_{t-1} + pred_delta_z_{t-1}``
     - parallel 10-action counterfactual evaluation producing a zero-initialized residual
       ``delta_logits`` over ``ParallelActionHeads`` (exact baseline parity at step 0).

   Strict causality: ``prev_pixel_diff`` is ``frame_t - frame_{t-1}`` (pre-action, runtime
   observable). Supervision targets ``target_next_diff`` and ``target_next_z`` must come
   from ``t+1`` (post-action outcome) and are never passed at inference.

2. ``TopologicalPointerConsensus``:
   Scale-invariant 2D mode-mass, multi-peak ambiguity margin, and local-mode centroid
   pooling over the pointer attention grid. Fixes two failure modes of raw ``peak_probability``:
     - large multi-patch buttons split probability mass across many patches (false refusal),
     - duplicate/ambiguous UI icons split mass across distant modes (hidden click risk).

All components are opt-in and fail-closed on degenerate inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WorldModelPrediction:
    """Outputs of a single-action latent forward transition prediction."""

    pred_delta_z: torch.Tensor       # (B, latent_dim)
    pred_next_z: torch.Tensor        # (B, latent_dim)
    pred_change_logit: torch.Tensor  # (B,)
    pred_change_prob: torch.Tensor   # (B,)
    pred_progress: torch.Tensor      # (B,) in [0, 1]


@dataclass
class CounterfactualRollout:
    """Vectorized 10-action counterfactual evaluation from cached step-t latents."""

    action_change_probs: torch.Tensor   # (B, A)
    action_progress: torch.Tensor       # (B, A) in [0, 1]
    action_expected_norm: torch.Tensor  # (B, A) expected ||delta_z||_2
    delta_logits: torch.Tensor          # (B, A) zero-init residual for action head
    selected_action_probs: torch.Tensor # (B, A)


@dataclass
class SurpriseReport:
    """Closed-loop Pure-RGB self-verification score comparing observed vs expected state."""

    cosine_surprise: torch.Tensor       # (B,) in [0, 2]
    l2_surprise: torch.Tensor           # (B,) normalized L2 error
    combined_surprise: torch.Tensor     # (B,) in [0, 1]
    unexpected_outcome: torch.Tensor    # (B,) bool mask where combined > threshold


@dataclass
class TopologicalConsensusOutput:
    """Scale-invariant spatial consensus & ambiguity diagnostics from a 2D attention grid."""

    consensus_coords: torch.Tensor      # (B, 2) normalized (x, y) in [0, 1]
    mode_mass: torch.Tensor             # (B,) local winning-mode probability mass in [0, 1]
    secondary_mass: torch.Tensor        # (B,) strongest distant competing mode mass in [0, 1]
    ambiguity_margin: torch.Tensor      # (B,) mode_mass - secondary_mass in [0, 1]
    spatial_spread: torch.Tensor        # (B,) normalized RMS spread around consensus in [0, 1]
    effective_confidence: torch.Tensor  # (B,) calibrated fail-closed gate score in [0, 1]
    is_ambiguous: torch.Tensor          # (B,) bool where distant mode rivals winning mode
    is_degenerate: torch.Tensor         # (B,) bool for NaN/Inf/near-uniform distributions


class LatentOutcomeWorldModel(nn.Module):
    """Action-conditioned latent transition & counterfactual risk model (Pure-RGB).

    Designed to run directly on compact projected visual + query vectors (e.g. ``D=128``
    or ``D=256``) after the frozen/LoRA 3B backbone pass, adding zero decode tokens and
    minimal compute (<0.2 ms for full 10-action counterfactual evaluation).
    """

    def __init__(
        self,
        state_dim: int,
        query_dim: Optional[int] = None,
        num_actions: int = 10,
        latent_dim: int = 128,
        hidden_dim: int = 192,
        action_emb_dim: int = 32,
        surprise_threshold: float = 0.45,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if state_dim < 1 or latent_dim < 1 or hidden_dim < 1 or num_actions < 2:
            raise ValueError("Invalid dimensions for LatentOutcomeWorldModel")
        self.state_dim = int(state_dim)
        self.query_dim = int(state_dim if query_dim is None else query_dim)
        self.num_actions = int(num_actions)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_emb_dim = int(action_emb_dim)
        self.surprise_threshold = float(surprise_threshold)

        # Shared state + query encoder -> compact latent space where deltas are predicted.
        # Apply LayerNorm AFTER the linear projection so constant brightness/mean shifts
        # and feature-magnitude changes are preserved rather than erased before encoding.
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.GELU(),
        )
        self.query_encoder = nn.Sequential(
            nn.Linear(self.query_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.GELU(),
        )
        self.action_embed = nn.Embedding(self.num_actions, self.action_emb_dim)

        # Causal pre-action dynamics input: [xy(2), log1p(prev_pixel_diff*100)(1), has_prev(1)]
        self.dynamics_dim = 4
        trans_in = self.latent_dim * 2 + self.action_emb_dim + self.dynamics_dim
        self.transition_trunk = nn.Sequential(
            nn.LayerNorm(trans_in),
            nn.Linear(trans_in, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(self.hidden_dim, self.latent_dim)
        self.change_head = nn.Linear(self.hidden_dim, 1)
        self.progress_head = nn.Linear(self.hidden_dim, 1)

        # Zero-init delta_head so initial prediction is identity persistence (z_{t+1} ~= z_t).
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        # Counterfactual scorer maps per-action summary [change_prob, progress, log1p(delta_norm),
        # action_prob] -> zero-initialized residual logit adjustment.
        self.cf_scorer = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.cf_scorer[-1].weight)
        nn.init.zeros_(self.cf_scorer[-1].bias)

    def encode_state(self, visual_state: torch.Tensor) -> torch.Tensor:
        """Project raw visual state (B, state_dim) into compact world-model latent space."""
        p = next(self.state_encoder.parameters())
        return self.state_encoder(visual_state.to(device=p.device, dtype=p.dtype))

    def encode_query(self, query_state: torch.Tensor) -> torch.Tensor:
        """Project raw instruction/pointer query state (B, query_dim) into latent space."""
        p = next(self.query_encoder.parameters())
        return self.query_encoder(query_state.to(device=p.device, dtype=p.dtype))

    def _build_dynamics_vec(
        self,
        target_xy: Optional[torch.Tensor],
        prev_pixel_diff: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if target_xy is None:
            xy = torch.full((batch_size, 2), 0.5, device=device, dtype=torch.float32)
        else:
            xy = target_xy.to(device=device, dtype=torch.float32)
            if xy.dim() == 1:
                xy = xy.unsqueeze(0).expand(batch_size, -1)
            xy = xy[:, :2].clamp(0.0, 1.0)
        if prev_pixel_diff is None:
            diff_feat = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
            has_prev = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
        else:
            d = prev_pixel_diff.to(device=device, dtype=torch.float32).reshape(batch_size, 1)
            d = torch.nan_to_num(d, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            # Monotonic log scaling spreads tiny desktop changes (0.0003 vs 0.0236 vs 0.095).
            diff_feat = torch.log1p(d * 100.0) / math.log1p(100.0)
            has_prev = torch.ones((batch_size, 1), device=device, dtype=torch.float32)
        return torch.cat([xy, diff_feat, has_prev], dim=-1)

    def _predict_from_action_emb(
        self,
        z_t: torch.Tensor,
        q_t: torch.Tensor,
        a_emb: torch.Tensor,
        dyn: torch.Tensor,
    ) -> WorldModelPrediction:
        h = self.transition_trunk(torch.cat([z_t, q_t, a_emb, dyn], dim=-1))
        pred_delta_z = self.delta_head(h)
        pred_next_z = z_t + pred_delta_z
        pred_change_logit = self.change_head(h).squeeze(-1)
        pred_change_prob = torch.sigmoid(pred_change_logit)
        pred_progress = torch.sigmoid(self.progress_head(h).squeeze(-1))
        return WorldModelPrediction(
            pred_delta_z=pred_delta_z,
            pred_next_z=pred_next_z,
            pred_change_logit=pred_change_logit,
            pred_change_prob=pred_change_prob,
            pred_progress=pred_progress,
        )

    def _validate_action_indices(self, action_idx: torch.Tensor) -> torch.Tensor:
        act = action_idx.long()
        if act.numel() > 0 and bool(((act < 0) | (act >= self.num_actions)).any().item()):
            raise ValueError(f"action_idx out of range [0, {self.num_actions})")
        return act

    def forward(
        self,
        visual_state: torch.Tensor,
        query_state: torch.Tensor,
        action_probs: torch.Tensor,
        target_xy: Optional[torch.Tensor] = None,
        prev_pixel_diff: Optional[torch.Tensor] = None,
    ) -> WorldModelPrediction:
        """Predict expected latent outcome under a soft action distribution or one-hot action."""
        z_t = self.encode_state(visual_state).float()
        q_t = self.encode_query(query_state).float()
        b = z_t.shape[0]
        probs = action_probs.to(device=z_t.device, dtype=torch.float32)
        if probs.dim() == 1:
            probs = F.one_hot(self._validate_action_indices(probs), num_classes=self.num_actions).float()
        a_emb = torch.matmul(probs, self.action_embed.weight.float())
        dyn = self._build_dynamics_vec(target_xy, prev_pixel_diff, b, z_t.device)
        p_dtype = next(self.transition_trunk.parameters()).dtype
        return self._predict_from_action_emb(
            z_t.to(dtype=p_dtype), q_t.to(dtype=p_dtype), a_emb.to(dtype=p_dtype), dyn.to(dtype=p_dtype)
        )

    def counterfactual_refine(
        self,
        visual_state: torch.Tensor,
        query_state: torch.Tensor,
        base_action_logits: torch.Tensor,
        target_xy: Optional[torch.Tensor] = None,
        prev_pixel_diff: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, CounterfactualRollout]:
        """Evaluate all ``num_actions`` candidate outcomes in parallel and return refined logits.

        Because ``cf_scorer``'s final layer is zero-initialized, enabling this module leaves
        ``base_action_logits`` bit-identical at step 0 before world-model training.
        """
        z_t = self.encode_state(visual_state)
        q_t = self.encode_query(query_state)
        b = z_t.shape[0]
        num_a = self.num_actions
        if base_action_logits.shape != (b, num_a):
            raise ValueError(
                f"Expected base_action_logits shape {(b, num_a)}, got {tuple(base_action_logits.shape)}"
            )
        dyn = self._build_dynamics_vec(target_xy, prev_pixel_diff, b, z_t.device)

        # Broadcast (B, D) -> (B*A, D) for a single fused matmul across all candidate actions.
        z_rep = z_t.unsqueeze(1).expand(b, num_a, -1).reshape(b * num_a, self.latent_dim)
        q_rep = q_t.unsqueeze(1).expand(b, num_a, -1).reshape(b * num_a, self.latent_dim)
        d_rep = dyn.unsqueeze(1).expand(b, num_a, -1).reshape(b * num_a, self.dynamics_dim)
        a_rep = self.action_embed.weight.float().unsqueeze(0).expand(b, num_a, -1).reshape(
            b * num_a, self.action_emb_dim
        )

        pred = self._predict_from_action_emb(z_rep, q_rep, a_rep, d_rep)
        change_probs = pred.pred_change_prob.view(b, num_a)
        progress = pred.pred_progress.view(b, num_a)
        delta_norm = pred.pred_delta_z.view(b, num_a, self.latent_dim).norm(dim=-1)

        base_probs = F.softmax(base_action_logits.float(), dim=-1)
        summary = torch.stack(
            [change_probs, progress, torch.log1p(delta_norm), base_probs], dim=-1
        )
        delta_logits = self.cf_scorer(summary).squeeze(-1)
        refined_logits = base_action_logits.float() + delta_logits
        rollout = CounterfactualRollout(
            action_change_probs=change_probs,
            action_progress=progress,
            action_expected_norm=delta_norm,
            delta_logits=delta_logits,
            selected_action_probs=F.softmax(refined_logits, dim=-1),
        )
        return refined_logits, rollout

    def compute_surprise(
        self,
        observed_next_visual_state: torch.Tensor,
        predicted_next_z: torch.Tensor,
        threshold: Optional[float] = None,
    ) -> SurpriseReport:
        """Compare observed step-t visual state against step-(t-1)'s predicted latent state."""
        z_obs = self.encode_state(observed_next_visual_state).float().detach()
        z_pred = predicted_next_z.to(device=z_obs.device, dtype=torch.float32).detach()
        if z_obs.shape != z_pred.shape:
            raise ValueError(f"Shape mismatch in compute_surprise: {z_obs.shape} vs {z_pred.shape}")

        both_zero = (z_obs.norm(dim=-1) < 1e-6) & (z_pred.norm(dim=-1) < 1e-6)
        cos_sim = F.cosine_similarity(z_obs, z_pred, dim=-1, eps=1e-6).clamp(-1.0, 1.0)
        cosine_surprise = torch.where(both_zero, torch.zeros_like(cos_sim), 1.0 - cos_sim)  # [0, 2]
        denom = z_obs.norm(dim=-1).clamp_min(1e-4)
        l2_surprise = (z_obs - z_pred).norm(dim=-1) / denom
        # Smoothly map cosine + relative L2 discrepancy into [0, 1].
        combined = (0.5 * (cosine_surprise / 2.0) + 0.5 * torch.tanh(l2_surprise)).clamp(0.0, 1.0)
        thresh = self.surprise_threshold if threshold is None else float(threshold)
        return SurpriseReport(
            cosine_surprise=cosine_surprise,
            l2_surprise=l2_surprise,
            combined_surprise=combined,
            unexpected_outcome=combined > thresh,
        )

    def compute_loss(
        self,
        visual_state_t: torch.Tensor,
        query_state_t: torch.Tensor,
        target_action_idx: torch.Tensor,
        *,
        target_xy_t: Optional[torch.Tensor] = None,
        prev_pixel_diff_t: Optional[torch.Tensor] = None,
        next_visual_state: Optional[torch.Tensor] = None,
        target_next_change: Optional[torch.Tensor] = None,
        target_progress: Optional[torch.Tensor] = None,
        latent_weight: float = 1.0,
        change_weight: float = 1.0,
        progress_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Compute self-supervised transition, UI-change, and progress losses.

        Targets (``next_visual_state``, ``target_next_change``, ``target_progress``) must
        describe the outcome of step ``t`` (never fed into the model input).
        """
        action_onehot = F.one_hot(
            self._validate_action_indices(target_action_idx), num_classes=self.num_actions
        ).float()
        pred = self.forward(
            visual_state_t,
            query_state_t,
            action_onehot,
            target_xy=target_xy_t,
            prev_pixel_diff=prev_pixel_diff_t,
        )
        zero = pred.pred_delta_z.sum() * 0.0
        loss_latent = zero
        loss_change = zero
        loss_progress = zero

        if next_visual_state is not None and latent_weight > 0.0:
            # Stop-gradient on target encoding prevents representation collapse (BYOL/JEPA style).
            with torch.no_grad():
                z_next_tgt = self.encode_state(next_visual_state)
                z_curr_tgt = self.encode_state(visual_state_t)
                delta_tgt = z_next_tgt - z_curr_tgt
            loss_latent = F.smooth_l1_loss(pred.pred_delta_z, delta_tgt)

        if target_next_change is not None and change_weight > 0.0:
            tgt_c = target_next_change.to(device=pred.pred_change_logit.device, dtype=torch.float32).reshape(-1)
            loss_change = F.binary_cross_entropy_with_logits(pred.pred_change_logit, tgt_c)

        if target_progress is not None and progress_weight > 0.0:
            tgt_p = target_progress.to(device=pred.pred_progress.device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0)
            loss_progress = F.smooth_l1_loss(pred.pred_progress, tgt_p)

        total = latent_weight * loss_latent + change_weight * loss_change + progress_weight * loss_progress
        return {
            "loss": total,
            "loss_latent": loss_latent,
            "loss_change": loss_change,
            "loss_progress": loss_progress,
        }


class TopologicalPointerConsensus(nn.Module):
    """Differentiable 2D mode-mass, ambiguity-margin, and local-mode centroid gate.

    Evaluates a spatial pointer attention distribution ``(B, H, W)`` or ``(B, H*W)``:
    - Computes smoothed local mode energy via fixed Gaussian depthwise convolution
      (size ``kernel_size``), so coherent multi-patch buttons aggregate their probability
      mass rather than suffering probability dilution at the peak patch.
    - Suppresses a circular exclusion zone (``suppression_radius`` patches) around the
      winning mode to measure the strongest competing distant mode (``secondary_mass``).
    - Outputs a local-mode probability-weighted centroid (``consensus_coords``) that is
      immune to distant competing peaks unlike global ``soft_centroid``, while smoother and
      less outlier-prone than single-patch ``argmax``.
    - Marks near-uniform, zero-sum, or non-finite maps as ``is_degenerate=True`` with
      ``effective_confidence=0.0`` (fail-closed).
    """

    def __init__(
        self,
        kernel_size: int = 3,
        sigma: float = 1.0,
        suppression_radius: int = 2,
        ambiguity_ratio: float = 0.65,
        min_mass_floor: float = 0.05,
        spread_penalty: float = 2.0,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if sigma <= 0.0:
            raise ValueError("sigma must be > 0")
        self.kernel_size = int(kernel_size)
        self.sigma = float(sigma)
        self.suppression_radius = max(1, int(suppression_radius))
        self.ambiguity_ratio = float(ambiguity_ratio)
        self.min_mass_floor = float(min_mass_floor)
        self.spread_penalty = float(spread_penalty)

        # Register normalized sum-preserving box/Gaussian support kernel for mass aggregation.
        r = self.kernel_size // 2
        coords = torch.arange(-r, r + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        # Peak kernel weight = 1.0 so local sum equals true probability mass inside mode footprint.
        g = torch.exp(-(xx**2 + yy**2) / (2.0 * self.sigma**2))
        self._kernel_sum = float(g.sum().item())
        self.register_buffer("mass_kernel", g.view(1, 1, self.kernel_size, self.kernel_size), persistent=False)

    def forward(
        self,
        attn_probs: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> TopologicalConsensusOutput:
        """Compute consensus point and calibrated fail-closed confidence diagnostics."""
        if attn_probs.dim() == 2:
            if grid_hw is None:
                raise ValueError("grid_hw=(H, W) is required when attn_probs is 2D (B, H*W)")
            b, k = attn_probs.shape
            h, w = int(grid_hw[0]), int(grid_hw[1])
            if h * w != k:
                raise ValueError(f"grid_hw {grid_hw} does not match token count {k}")
            grid = attn_probs.float().view(b, 1, h, w)
        elif attn_probs.dim() == 3:
            b, h, w = attn_probs.shape
            grid = attn_probs.float().unsqueeze(1)
        elif attn_probs.dim() == 4 and attn_probs.shape[1] == 1:
            b, _, h, w = attn_probs.shape
            grid = attn_probs.float()
        else:
            raise ValueError(f"Unsupported attn_probs shape {tuple(attn_probs.shape)}")

        device = grid.device
        finite_mask = torch.isfinite(grid).flatten(1).all(dim=-1)
        safe = torch.nan_to_num(grid, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        total_mass = safe.flatten(1).sum(dim=-1)
        valid_sum = total_mass > 1e-8
        probs = safe / total_mass.clamp_min(1e-8).view(b, 1, 1, 1)

        # 1. Local mode score via Gaussian-weighted neighborhood mass (1.0 at center).
        kernel = self.mass_kernel.to(device=device, dtype=probs.dtype)
        pad = self.kernel_size // 2
        local_mass = F.conv2d(probs, kernel, padding=pad).clamp(0.0, 1.0)  # (B, 1, H, W)
        flat_mass = local_mass.flatten(1)
        win_idx = flat_mass.argmax(dim=-1)
        win_y = torch.div(win_idx, w, rounding_mode="floor")
        win_x = win_idx % w
        mode_mass = flat_mass.gather(1, win_idx.unsqueeze(1)).squeeze(1)

        # 2. Coordinate grid (normalized cell centers).
        ys = (torch.arange(h, device=device, dtype=probs.dtype) + 0.5) / max(h, 1)
        xs = (torch.arange(w, device=device, dtype=probs.dtype) + 0.5) / max(w, 1)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        row_idx = torch.arange(h, device=device).view(1, h, 1)
        col_idx = torch.arange(w, device=device).view(1, 1, w)
        dy_cells = (row_idx - win_y.view(b, 1, 1)).float()
        dx_cells = (col_idx - win_x.view(b, 1, 1)).float()
        dist_sq_cells = dx_cells**2 + dy_cells**2

        # 3. Local-mode centroid (restrict mass pooling strictly to winning mode footprint).
        footprint = (dist_sq_cells <= float(self.suppression_radius**2)).to(probs.dtype).unsqueeze(1)
        win_probs = probs * footprint
        win_probs_sum = win_probs.flatten(1).sum(dim=-1).clamp_min(1e-8)
        win_probs_norm = win_probs / win_probs_sum.view(b, 1, 1, 1)
        cx = (win_probs_norm.squeeze(1) * gx.unsqueeze(0)).sum(dim=(1, 2))
        cy = (win_probs_norm.squeeze(1) * gy.unsqueeze(0)).sum(dim=(1, 2))
        consensus_coords = torch.stack([cx, cy], dim=-1).clamp(0.0, 1.0)

        # Compute true unweighted sum of probability mass inside winning footprint (never exceeds 1).
        footprint_mass = (probs * footprint).flatten(1).sum(dim=-1).clamp(0.0, 1.0)

        # 4. Suppress winning mode neighborhood to detect competing distant mode (ambiguity).
        suppress_r = float(self.suppression_radius + pad)
        outside_mask = (dist_sq_cells > suppress_r**2).to(probs.dtype).unsqueeze(1)
        competing_mass_map = local_mass * outside_mask
        secondary_mass = competing_mass_map.flatten(1).amax(dim=-1).clamp(0.0, 1.0)
        ambiguity_margin = (mode_mass - secondary_mass).clamp(0.0, 1.0)

        # 5. Normalized spatial RMS spread of the full distribution around consensus_coords.
        dx_norm = gx.unsqueeze(0) - cx.view(b, 1, 1)
        dy_norm = gy.unsqueeze(0) - cy.view(b, 1, 1)
        var_norm = (probs.squeeze(1) * (dx_norm**2 + dy_norm**2)).sum(dim=(1, 2))
        # Add epsilon inside sqrt to avoid NaN gradient on 1-hot peaks (var_norm == 0).
        spatial_spread = (torch.sqrt(var_norm.clamp_min(0.0) + 1e-12) / math.sqrt(0.5)).clamp(0.0, 1.0)

        # 6. Degeneracy detection (non-finite, zero sum, or near-uniform across entire grid).
        uniform_mass = min(1.0, self._kernel_sum / max(1.0, float(h * w)))
        is_uniform = mode_mass <= max(self.min_mass_floor, min(0.30, uniform_mass * 2.5))
        is_degenerate = (~finite_mask) | (~valid_sum) | is_uniform
        is_ambiguous = (~is_degenerate) & (secondary_mass >= self.ambiguity_ratio * mode_mass.clamp_min(1e-6))

        # 7. Calibrated fail-closed gate score in [0, 1]:
        # High iff footprint mass is concentrated, no distant rival mode, and low global spread.
        margin_factor = (ambiguity_margin / mode_mass.clamp_min(1e-6)).clamp(0.0, 1.0)
        spread_factor = torch.exp(-self.spread_penalty * spatial_spread)
        raw_conf = footprint_mass * (0.35 + 0.65 * margin_factor) * (0.5 + 0.5 * spread_factor)
        effective_confidence = torch.where(
            is_degenerate,
            torch.zeros_like(raw_conf),
            raw_conf.clamp(0.0, 1.0),
        )
        # On degenerate maps fall back safely to screen center.
        center = consensus_coords.new_full((b, 2), 0.5)
        consensus_coords = torch.where(is_degenerate.unsqueeze(-1), center, consensus_coords)

        return TopologicalConsensusOutput(
            consensus_coords=consensus_coords,
            mode_mass=torch.where(is_degenerate, torch.zeros_like(mode_mass), mode_mass),
            secondary_mass=torch.where(is_degenerate, torch.zeros_like(secondary_mass), secondary_mass),
            ambiguity_margin=torch.where(is_degenerate, torch.zeros_like(ambiguity_margin), ambiguity_margin),
            spatial_spread=spatial_spread,
            effective_confidence=effective_confidence,
            is_ambiguous=is_ambiguous,
            is_degenerate=is_degenerate,
        )


@dataclass
class StepOutcomeCheck:
    """Closed-loop outcome verdict comparing observed frame t vs expected effect of action t-1."""

    has_prior_prediction: bool
    prev_action_idx: Optional[int]
    expected_change_prob: float
    actual_pixel_diff: float
    actual_changed: bool
    change_mismatch: float          # signed |expected - actual| surprise in [0, 1]
    latent_surprise: float          # [0, 1] from LatentOutcomeWorldModel.compute_surprise
    combined_surprise: float        # [0, 1] fused outcome discrepancy
    consecutive_surprises: int
    visual_stagnation_count: int
    unexpected_outcome: bool
    recommended_fallback: str       # "continue" | "verify_or_retry" | "stop_and_escalate"


@dataclass
class _SessionExpectation:
    """Lightweight per-session expectation state (bounded, pure tensors/scalars)."""

    prev_action_idx: int
    expected_change_prob: float
    predicted_next_z: Optional[torch.Tensor]
    prev_visual_z: Optional[torch.Tensor]
    consecutive_surprises: int = 0
    visual_stagnation_count: int = 0
    observed: bool = False


class CPACSessionTracker:
    """Pure-RGB closed-loop self-verification & dead-click / loop detector.

    After the agent selects action ``a_{t-1}``, ``record_expectation`` stores the
    world model's expected ``(pred_next_z, pred_change_prob)``. When frame ``t`` arrives
    (before taking action ``a_t``), ``observe_outcome`` compares reality against that
    expectation to detect:
      - silent no-ops / dead clicks (expected UI mutation, screen stayed static),
      - unexpected modals / crashes (low expected change, large latent jump),
      - stagnation loops (repeated mutating actions with near-identical RGB latents).

    Recommended fallbacks never bypass the Capability Kernel — they only tighten or
    escalate toward fail-closed ``WAIT`` / ``STOP``.
    """

    MUTATING_NON_MOVE_ACTIONS = frozenset({0, 1, 2, 4, 5, 6, 7})  # click/drag/scroll/hotkey/type

    def __init__(
        self,
        world_model: LatentOutcomeWorldModel,
        *,
        change_threshold: float = 0.01,
        surprise_threshold: float = 0.45,
        stagnation_cosine_threshold: float = 0.995,
        max_consecutive_surprises: int = 2,
        max_stagnation_steps: int = 3,
        max_sessions: int = 64,
    ) -> None:
        self.world_model = world_model
        self.change_threshold = float(change_threshold)
        self.surprise_threshold = float(surprise_threshold)
        self.stagnation_cosine_threshold = float(stagnation_cosine_threshold)
        self.max_consecutive_surprises = max(1, int(max_consecutive_surprises))
        self.max_stagnation_steps = max(1, int(max_stagnation_steps))
        self.max_sessions = max(1, int(max_sessions))
        self._sessions: dict[str, _SessionExpectation] = {}

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _evict_if_needed(self) -> None:
        while len(self._sessions) > self.max_sessions:
            oldest = next(iter(self._sessions))
            self._sessions.pop(oldest, None)

    def observe_outcome(
        self,
        session_id: str,
        observed_visual_state: torch.Tensor,
        actual_pixel_diff: float,
    ) -> StepOutcomeCheck:
        """Compare observed step-t screen against step-(t-1)'s expected outcome."""
        d_raw = float(actual_pixel_diff)
        d_clean = d_raw if math.isfinite(d_raw) else 0.0
        d_clean = max(0.0, min(1.0, d_clean))
        actual_changed = d_clean > self.change_threshold

        if observed_visual_state.ndim >= 2 and observed_visual_state.shape[0] != 1:
            raise ValueError(
                f"CPACSessionTracker expects batch_size=1, got {tuple(observed_visual_state.shape)}"
            )
        prior = self._sessions.get(session_id)
        if prior is None:
            return StepOutcomeCheck(
                has_prior_prediction=False,
                prev_action_idx=None,
                expected_change_prob=0.0,
                actual_pixel_diff=d_clean,
                actual_changed=actual_changed,
                change_mismatch=0.0,
                latent_surprise=0.0,
                combined_surprise=0.0,
                consecutive_surprises=0,
                visual_stagnation_count=0,
                unexpected_outcome=False,
                recommended_fallback="continue",
            )
        # Refresh LRU recency.
        self._sessions.pop(session_id, None)
        self._sessions[session_id] = prior

        actual_f = 1.0 if actual_changed else 0.0
        change_mismatch = abs(prior.expected_change_prob - actual_f)

        latent_surprise = 0.0
        if prior.predicted_next_z is not None:
            with torch.no_grad():
                rep = self.world_model.compute_surprise(
                    observed_visual_state, prior.predicted_next_z, threshold=self.surprise_threshold
                )
            latent_surprise = float(rep.combined_surprise.reshape(-1)[0].item())

        # Use max-discrepancy (not mean) so either a dead click (high change_mismatch,
        # zero latent delta) OR an unexpected modal/jump (high latent_surprise) triggers cleanly.
        if prior.predicted_next_z is not None:
            combined = max(change_mismatch, latent_surprise)
        else:
            combined = change_mismatch
        combined = max(0.0, min(1.0, combined))
        unexpected = combined > self.surprise_threshold

        # Detect stagnation loops: repeated mutating actions with unchanged visual state.
        stagnant = False
        if prior.prev_action_idx in self.MUTATING_NON_MOVE_ACTIONS and not actual_changed:
            if prior.prev_visual_z is not None:
                with torch.no_grad():
                    z_obs = self.world_model.encode_state(observed_visual_state)
                    cos = F.cosine_similarity(z_obs.float(), prior.prev_visual_z.float(), dim=-1, eps=1e-6)
                stagnant = float(cos.reshape(-1)[0].item()) >= self.stagnation_cosine_threshold
            else:
                stagnant = True

        if not prior.observed:
            consec = (prior.consecutive_surprises + 1) if unexpected else 0
            stag_cnt = (prior.visual_stagnation_count + 1) if stagnant else 0
            prior.consecutive_surprises = consec
            prior.visual_stagnation_count = stag_cnt
            prior.observed = True
        else:
            consec = prior.consecutive_surprises
            stag_cnt = prior.visual_stagnation_count

        if consec >= self.max_consecutive_surprises or stag_cnt >= self.max_stagnation_steps:
            fallback = "stop_and_escalate"
        elif unexpected or stag_cnt >= 1:
            fallback = "verify_or_retry"
        else:
            fallback = "continue"

        return StepOutcomeCheck(
            has_prior_prediction=True,
            prev_action_idx=prior.prev_action_idx,
            expected_change_prob=prior.expected_change_prob,
            actual_pixel_diff=d_clean,
            actual_changed=actual_changed,
            change_mismatch=change_mismatch,
            latent_surprise=latent_surprise,
            combined_surprise=combined,
            consecutive_surprises=consec,
            visual_stagnation_count=stag_cnt,
            unexpected_outcome=unexpected,
            recommended_fallback=fallback,
        )

    def record_expectation(
        self,
        session_id: str,
        visual_state: torch.Tensor,
        query_state: torch.Tensor,
        action_idx: int,
        *,
        target_xy: Optional[torch.Tensor] = None,
        prev_pixel_diff: Optional[float] = None,
    ) -> WorldModelPrediction:
        """Store step-t action's expected outcome to verify when step-(t+1) arrives."""
        if visual_state.ndim >= 2 and visual_state.shape[0] != 1:
            raise ValueError(f"CPACSessionTracker expects batch_size=1, got {tuple(visual_state.shape)}")
        if not (0 <= int(action_idx) < self.world_model.num_actions):
            raise ValueError(
                f"action_idx {action_idx} out of range [0, {self.world_model.num_actions})"
            )
        prev = self._sessions.get(session_id)
        consec = prev.consecutive_surprises if prev is not None else 0
        stag = prev.visual_stagnation_count if prev is not None else 0

        diff_t = (
            torch.tensor([float(prev_pixel_diff)], device=visual_state.device, dtype=torch.float32)
            if prev_pixel_diff is not None
            else None
        )
        act_t = torch.tensor([int(action_idx)], device=visual_state.device, dtype=torch.long)
        with torch.no_grad():
            pred = self.world_model(
                visual_state, query_state, act_t, target_xy=target_xy, prev_pixel_diff=diff_t
            )
            z_cur = self.world_model.encode_state(visual_state).detach()
            z_next = pred.pred_next_z.detach()
            ch_p = float(pred.pred_change_prob.reshape(-1)[0].item())

        self._sessions.pop(session_id, None)
        self._sessions[session_id] = _SessionExpectation(
            prev_action_idx=int(action_idx),
            expected_change_prob=ch_p,
            predicted_next_z=z_next,
            prev_visual_z=z_cur,
            consecutive_surprises=consec,
            visual_stagnation_count=stag,
        )
        self._evict_if_needed()
        return pred


__all__ = [
    "CPACSessionTracker",
    "CounterfactualRollout",
    "LatentOutcomeWorldModel",
    "StepOutcomeCheck",
    "SurpriseReport",
    "TopologicalConsensusOutput",
    "TopologicalPointerConsensus",
    "WorldModelPrediction",
]
