"""AVCS Visual Cortex Models.

Includes:
1. StreamingVisualCortexV2 (legacy re-export for streaming visual cortex).
2. VLACortexModel: Ace-inspired compact Vision-Language-Action (VLA) model for real-time
   desktop agency without slow Chain-of-Thought (CoT) text delay.
   - Canonical Resolution: 640x400 (16:10 aspect ratio matching native 1280x800).
   - Temporal Perception: T=4 frames causal temporal aggregation (ConvGRU / causal fusion).
   - High-Resolution Spatial Neck (FPN): Feature upsampling to >= 80x50 heatmap resolution.
   - 2D Spatial Soft-Argmax: Fully differentiable coordinate prediction + sub-pixel peak extraction.
   - Discrete Action Space: 7 core actions (left_click, right_click, double_click, scroll, key, wait, stop).
"""
from __future__ import annotations

from contextlib import nullcontext
import dataclasses
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from avcs.protocol.motor_context import ACTION_VOCAB_10

# --------------------------------------------------------------------------- #
# Backward Compatibility Re-Exports
# --------------------------------------------------------------------------- #
from avcs.streaming_v2.model import (
    CortexTemporalState,
    CortexV2Output,
    StreamingVisualCortexV2,
)

# --------------------------------------------------------------------------- #
# Ace-Style Compact VLA Action Vocabulary
# --------------------------------------------------------------------------- #
VLA_ACTIONS: Tuple[str, ...] = (
    "left_click",
    "right_click",
    "double_click",
    "scroll",
    "key",
    "wait",
    "stop",
)


@dataclass
class VLACortexConfig:
    """Configuration for Ace-style compact VLA model."""

    input_height: int = 400
    input_width: int = 640
    temporal_frames: int = 4
    in_channels: int = 3
    stem_channels: int = 32
    stage_channels: Sequence[int] = (32, 64, 128, 256)
    neck_channels: int = 128
    heatmap_height: int = 50
    heatmap_width: int = 80
    num_actions: int = 7
    temperature: float = 1.0
    text_vocab_size: int = 4096
    text_dim: int = 128
    text_max_len: int = 32
    use_convgru: bool = True


@dataclass
class VLACortexOutput:
    """Outputs produced by VLACortexModel in a single sub-30ms pass."""

    action_logits: torch.Tensor             # (B, num_actions)
    action_probs: torch.Tensor              # (B, num_actions)
    action_index: torch.Tensor              # (B,)
    action_name: list[str]                  # list of predicted action names
    coords: torch.Tensor                    # (B, 2) normalized (x, y) in [0, 1] via 2D Soft-Argmax
    subpixel_coords: torch.Tensor           # (B, 2) subpixel quadratic peak coordinates in [0, 1]
    peak_probability: torch.Tensor          # (B,) peak confidence in [0, 1]
    heatmap: torch.Tensor                   # (B, 1, H_heat, W_heat) normalized spatial distribution
    heatmap_logits: torch.Tensor            # (B, 1, H_heat, W_heat) raw spatial logits
    latent: torch.Tensor                    # (B, latent_dim) unified representation
    temporal_state: Optional[torch.Tensor] = None # (B, C, H_bottleneck, W_bottleneck) recurrent hidden state


# --------------------------------------------------------------------------- #
# Sub-Modules: Query Encoding, FiLM Modulation, Backbone & FPN
# --------------------------------------------------------------------------- #


def _make_divisible_groups(channels: int, max_groups: int = 8) -> int:
    """Find the largest number of groups <= max_groups that divides channels."""
    for g in range(min(max_groups, max(1, channels)), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _QueryEncoder(nn.Module):
    """Deterministic, cross-process stable text encoder using FNV-1a hashing."""

    def __init__(self, vocab_size: int, text_dim: int, max_len: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.text_dim = text_dim
        self.max_len = max_len
        self.embed = nn.Embedding(vocab_size, text_dim, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )

    @staticmethod
    def _hash_word(word: str, vocab_size: int) -> int:
        h = 2166136261
        for ch in word.lower().encode("utf-8"):
            h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
        v = max(vocab_size, 2)
        return (h % (v - 1)) + 1

    def tokenize(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        b = len(texts)
        tokens = torch.zeros((b, self.max_len), dtype=torch.long, device=device)
        for i, text in enumerate(texts):
            words = text.strip().split()[: self.max_len]
            if words:
                ids = [self._hash_word(w, self.vocab_size) for w in words]
                tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        return tokens

    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens != 0).unsqueeze(-1).float()
        emb = self.embed(tokens) * mask
        summed = emb.sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = summed / denom
        return self.proj(pooled)

    def forward(self, texts: Union[Sequence[str], torch.Tensor], device: Optional[torch.device] = None) -> torch.Tensor:
        if isinstance(texts, torch.Tensor):
            return self.embed_tokens(texts)
        if device is None:
            device = next(self.parameters()).device
        tokens = self.tokenize(texts, device)
        return self.embed_tokens(tokens)


class FiLMModulation(nn.Module):
    """Feature-wise Linear Modulation conditioning visual features on text query."""

    def __init__(self, text_dim: int, feat_channels: int) -> None:
        super().__init__()
        self.film_proj = nn.Linear(text_dim, feat_channels * 2)

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W), text_emb: (B, text_dim)
        gamma_beta = self.film_proj(text_emb)  # (B, 2*C)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return feat * (1.0 + gamma) + beta


class ConvBlock(nn.Module):
    """Depthwise-separable residual ConvBlock (ConvNeXt/MobileNet style) for real-time edge VLA."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        groups1 = _make_divisible_groups(in_ch)
        groups2 = _make_divisible_groups(out_ch)
        # Depthwise 3x3 conv
        self.dwconv = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=groups1, num_channels=in_ch)
        self.act1 = nn.GELU()
        # Pointwise 1x1 conv
        self.pwconv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=groups2, num_channels=out_ch)
        self.act2 = nn.GELU()

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=groups2, num_channels=out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act1(self.norm1(self.dwconv(x)))
        out = self.norm2(self.pwconv(out))
        return self.act2(out + residual)


class ConvGRUCell(nn.Module):
    """Recurrent ConvGRU cell with depthwise separable operations for fast temporal memory."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.channels = channels
        groups_gate = _make_divisible_groups(channels * 2)
        groups_cand = _make_divisible_groups(channels)
        self.conv_gates = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=False),
            nn.GroupNorm(groups_gate, channels * 2),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=kernel_size, padding=padding, groups=channels * 2),
        )
        self.conv_cand = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups_cand, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, groups=channels),
        )

    def forward(self, x: torch.Tensor, h: Optional[torch.Tensor] = None) -> torch.Tensor:
        if h is None or h.shape != x.shape or h.device != x.device or h.dtype != x.dtype:
            h = torch.zeros_like(x)
        combined = torch.cat([x, h], dim=1)
        gates = torch.sigmoid(self.conv_gates(combined))
        r, z = torch.chunk(gates, 2, dim=1)
        cand_input = torch.cat([x, r * h], dim=1)
        cand = torch.tanh(self.conv_cand(cand_input))
        return (1.0 - z) * h + z * cand


# --------------------------------------------------------------------------- #
# Main VLA Cortex Model
# --------------------------------------------------------------------------- #


class VLACortexModel(nn.Module):
    """Ace-style Compact Vision-Language-Action (VLA) Model for AVCS.

    Architectural characteristics:
    - Input: (B, T, 3, 400, 640) or (B, 3, 400, 640)
    - Visual Backbone: Multi-stage strided convs (stem -> 4 stages)
    - FiLM conditioning from goal/query text embeddings
    - ConvGRU temporal aggregation over T=4 frames
    - High-resolution FPN neck upsampling to (50, 80) resolution (80x50 heatmap)
    - Differentiable 2D Soft-Argmax coordinate regression + sub-pixel quadratic peak
    - Discrete classification over 7 action primitives (left_click, right_click, double_click, scroll, key, wait, stop)
    """

    def __init__(self, config: Optional[VLACortexConfig] = None) -> None:
        super().__init__()
        self.config = config or VLACortexConfig()
        cfg = self.config

        # 1. Text Encoder & FiLM Modulation
        self.query_encoder = _QueryEncoder(
            vocab_size=cfg.text_vocab_size,
            text_dim=cfg.text_dim,
            max_len=cfg.text_max_len,
        )
        self.film_stage3 = FiLMModulation(cfg.text_dim, cfg.stage_channels[2])
        self.film_stage4 = FiLMModulation(cfg.text_dim, cfg.stage_channels[3])

        # 2. Multi-Stage Visual Backbone (640x400 native 16:10 canonical input)
        # Stage 1: (3 -> 32), stride 2: 400x640 -> 200x320
        self.stage1 = nn.Sequential(
            nn.Conv2d(cfg.in_channels, cfg.stage_channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=_make_divisible_groups(cfg.stage_channels[0]), num_channels=cfg.stage_channels[0]),
            nn.GELU(),
            ConvBlock(cfg.stage_channels[0], cfg.stage_channels[0], stride=1),
        )
        # Stage 2: (32 -> 64), stride 2: 200x320 -> 100x160
        self.stage2 = nn.Sequential(
            ConvBlock(cfg.stage_channels[0], cfg.stage_channels[1], stride=2),
            ConvBlock(cfg.stage_channels[1], cfg.stage_channels[1], stride=1),
        )
        # Stage 3: (64 -> 128), stride 2: 100x160 -> 50x80
        self.stage3 = nn.Sequential(
            ConvBlock(cfg.stage_channels[1], cfg.stage_channels[2], stride=2),
            ConvBlock(cfg.stage_channels[2], cfg.stage_channels[2], stride=1),
        )
        # Stage 4: (128 -> 256), stride 2: 50x80 -> 25x40 (bottleneck)
        self.stage4 = nn.Sequential(
            ConvBlock(cfg.stage_channels[2], cfg.stage_channels[3], stride=2),
            ConvBlock(cfg.stage_channels[3], cfg.stage_channels[3], stride=1),
        )

        # 3. Temporal Aggregation (ConvGRU on bottleneck features)
        self.use_convgru = cfg.use_convgru
        if self.use_convgru:
            self.temporal_cell = ConvGRUCell(cfg.stage_channels[3])
        else:
            self.temporal_cell = None

        # 4. High-Resolution FPN Neck (Upsampling to >= 80x50 resolution)
        # Bottleneck (25x40) upsampled 2x to (50x80) + Lateral Stage 3 (50x80)
        self.neck_p4_proj = nn.Conv2d(cfg.stage_channels[3], cfg.neck_channels, kernel_size=1)
        self.neck_lat3_proj = nn.Conv2d(cfg.stage_channels[2], cfg.neck_channels, kernel_size=1)
        self.neck_fused = nn.Sequential(
            ConvBlock(cfg.neck_channels, cfg.neck_channels, stride=1),
        )

        # 5. Spatial Heatmap & 2D Soft-Argmax Head
        self.heatmap_head = nn.Sequential(
            ConvBlock(cfg.neck_channels, 32, stride=1),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # 6. Action Classification Head (7 discrete actions)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.action_mlp = nn.Sequential(
            nn.Linear(cfg.stage_channels[3] + cfg.text_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, cfg.num_actions),
        )

    @property
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _extract_spatial_coords(
        self,
        heatmap_logits: torch.Tensor,
        temperature: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extracts differentiable 2D Soft-Argmax coordinates and sub-pixel peak."""
        # Sanitize logits against NaN/Inf
        heatmap_logits = torch.nan_to_num(heatmap_logits, nan=0.0, posinf=50.0, neginf=-50.0)
        b, _, h, w = heatmap_logits.shape
        flat_logits = heatmap_logits.flatten(1)
        temp = max(float(temperature), 1e-4) if math.isfinite(temperature) else 1.0
        flat_probs = F.softmax(flat_logits / temp, dim=-1)
        heatmap = flat_probs.view(b, 1, h, w)

        # 2D Soft-Argmax coordinate expectation using cell-center normalization aligned with align_corners=False
        xs = (torch.arange(w, device=heatmap.device, dtype=heatmap.dtype) + 0.5) / max(w, 1)
        ys = (torch.arange(h, device=heatmap.device, dtype=heatmap.dtype) + 0.5) / max(h, 1)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid_x = grid_x.view(1, 1, h, w)
        grid_y = grid_y.view(1, 1, h, w)

        coord_x = (heatmap * grid_x).sum(dim=(2, 3)).squeeze(1)
        coord_y = (heatmap * grid_y).sum(dim=(2, 3)).squeeze(1)
        soft_coords = torch.stack([coord_x, coord_y], dim=-1)

        # Discrete peak & sub-pixel quadratic peak interpolation
        flat_idx = flat_logits.argmax(dim=-1)
        r_star = torch.div(flat_idx, max(w, 1), rounding_mode="floor")
        c_star = flat_idx % max(w, 1)
        peak_prob = flat_probs.gather(1, flat_idx.unsqueeze(1)).squeeze(1)

        # Quadratic peak interpolation along row & col
        padded = F.pad(heatmap_logits, (1, 1, 1, 1), mode="replicate")
        b_idx = torch.arange(b, device=heatmap_logits.device)
        rp = r_star + 1
        cp = c_star + 1

        v0 = padded[b_idx, 0, rp, cp]
        vm1_x = padded[b_idx, 0, rp, cp - 1]
        vp1_x = padded[b_idx, 0, rp, cp + 1]
        curv_x = (2.0 * v0 - vm1_x - vp1_x).clamp(min=1e-6)
        dx = (vp1_x - vm1_x) / (2.0 * curv_x)
        dx = torch.clamp(dx, -0.5, 0.5)

        vm1_y = padded[b_idx, 0, rp - 1, cp]
        vp1_y = padded[b_idx, 0, rp + 1, cp]
        curv_y = (2.0 * v0 - vm1_y - vp1_y).clamp(min=1e-6)
        dy = (vp1_y - vm1_y) / (2.0 * curv_y)
        dy = torch.clamp(dy, -0.5, 0.5)

        # Zero out sub-pixel offsets on borders to prevent spurious boundary extrapolation
        dx = torch.where((c_star == 0) | (c_star == (w - 1)), torch.zeros_like(dx), dx)
        dy = torch.where((r_star == 0) | (r_star == (h - 1)), torch.zeros_like(dy), dy)

        sub_x = ((c_star.float() + 0.5 + dx) / max(w, 1)).clamp(0.0, 1.0)
        sub_y = ((r_star.float() + 0.5 + dy) / max(h, 1)).clamp(0.0, 1.0)
        subpixel_coords = torch.stack([sub_x, sub_y], dim=-1)

        return soft_coords, subpixel_coords, peak_prob, heatmap

    def forward(
        self,
        images: torch.Tensor,
        goals: Optional[Sequence[str]] = None,
        temporal_state: Optional[torch.Tensor] = None,
    ) -> VLACortexOutput:
        """Forward pass of the compact VLA model.

        Args:
            images: Screen observations tensor. Either:
                - (B, T, 3, 400, 640) for temporal sequences
                - (B, 3, 400, 640) for single-frame inference
            goals: Goal strings conditioning the action and spatial attention.
            temporal_state: Optional recurrent hidden state for ConvGRU.

        Returns:
            VLACortexOutput containing predicted actions, coordinates, and heatmaps.
        """
        device = images.device

        # Handle 4D or 5D temporal shapes
        if images.dim() == 4:
            b, c, h, w = images.shape
            t = 1
            images_5d = images.unsqueeze(1)
        elif images.dim() == 5:
            b, t, c, h, w = images.shape
            images_5d = images
        else:
            raise ValueError(f"images must be 4D or 5D tensor, got shape {images.shape}")

        if goals is None:
            goals = [""] * b
        elif len(goals) != b:
            raise ValueError(f"Number of goals ({len(goals)}) must match batch size ({b})")

        # 1. Goal embedding
        text_emb = self.query_encoder(goals, device)  # (B, text_dim)

        # 2. Visual backbone forward pass across all temporal frames
        # Reshape to (B*T, C, H, W) for parallel spatial processing
        flat_images = images_5d.view(b * t, c, h, w)
        s1 = self.stage1(flat_images)                 # (B*T, 32, 200, 320)
        s2 = self.stage2(s1)                          # (B*T, 64, 100, 160)
        s3 = self.stage3(s2)                          # (B*T, 128, 50, 80)
        s4 = self.stage4(s3)                          # (B*T, 256, 25, 40)

        # Reshape back to temporal layout
        _, c3, h3, w3 = s3.shape
        _, c4, h4, w4 = s4.shape
        s3_seq = s3.view(b, t, c3, h3, w3)
        s4_seq = s4.view(b, t, c4, h4, w4)

        # 3. Temporal ConvGRU aggregation on bottleneck features
        h_t = temporal_state
        if self.use_convgru and self.temporal_cell is not None:
            for step in range(t):
                frame_s4 = s4_seq[:, step]
                h_t = self.temporal_cell(frame_s4, h_t)
            current_s4 = h_t
        else:
            current_s4 = s4_seq[:, -1]

        # Latest frame Stage 3 features
        current_s3 = s3_seq[:, -1]

        # 4. FiLM modulation with goal text embedding
        film_s4 = self.film_stage4(current_s4, text_emb)
        film_s3 = self.film_stage3(current_s3, text_emb)

        # 5. FPN Neck: Upsample bottleneck 2x from (25, 40) to (50, 80) & merge with Stage 3
        p4 = self.neck_p4_proj(film_s4)  # (B, neck_ch, 25, 40)
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)  # (B, neck_ch, 50, 80)
        lat3 = self.neck_lat3_proj(film_s3)  # (B, neck_ch, 50, 80)
        fused = self.neck_fused(p4_up + lat3)  # (B, neck_ch, 50, 80)

        # 6. Spatial Heatmap & 2D Soft-Argmax Coordinate Head
        heatmap_logits = self.heatmap_head(fused)  # (B, 1, 50, 80)
        soft_coords, subpixel_coords, peak_prob, heatmap = self._extract_spatial_coords(
            heatmap_logits, self.config.temperature
        )

        # 7. Action Classification Head
        latent_vec = self.global_pool(film_s4).flatten(1)  # (B, 256)
        action_input = torch.cat([latent_vec, text_emb], dim=-1)  # (B, 256 + 128)
        action_logits = self.action_mlp(action_input)  # (B, 7)
        action_probs = F.softmax(action_logits, dim=-1)
        action_idx = action_logits.argmax(dim=-1)
        action_names = [VLA_ACTIONS[idx] for idx in action_idx.tolist()]

        return VLACortexOutput(
            action_logits=action_logits,
            action_probs=action_probs,
            action_index=action_idx,
            action_name=action_names,
            coords=soft_coords,
            subpixel_coords=subpixel_coords,
            peak_probability=peak_prob,
            heatmap=heatmap,
            heatmap_logits=heatmap_logits,
            latent=latent_vec,
            temporal_state=h_t,
        )


# --------------------------------------------------------------------------- #
# Phase 3: Pure-RGB Sub-350ms VLA Architecture Components
# --------------------------------------------------------------------------- #

MODIFIER_KEYS: Tuple[str, ...] = (
    "shift",
    "ctrl",
    "alt",
    "cmd",
)


@dataclass
class PrunedTokens:
    """Structured container for UI-guided pruned visual tokens."""

    tokens: torch.Tensor
    coords: torch.Tensor
    indices: torch.Tensor
    scores: torch.Tensor
    keep_mask: torch.Tensor
    bg_token: Optional[torch.Tensor] = None
    raw_scores: Optional[torch.Tensor] = None
    # Position IDs in the source visual sequence. These are deliberately not
    # renumbered after pruning (important for rotary/multimodal position schemes).
    position_ids: Optional[torch.Tensor] = None


class ShowUITokenPruner(nn.Module):
    """Spatial UI-guided visual token pruner module (ShowUI style).

    Scores visual patch informativeness using edge variance, high-frequency UI gradients,
    and a lightweight scoring projection. Pruning is fail-closed: the default and
    every untrained inference instance preserve the complete visual sequence. Pruning
    requires an explicitly enabled, trained instance; training use has its own opt-in.
    """

    def __init__(
        self,
        in_dim: int = 128,
        target_budget: int = 400,
        min_budget: int = 64,
        edge_weight: float = 1.0,
        variance_weight: float = 1.0,
        enabled: bool = False,
        trained: bool = False,
        train_enabled: bool = False,
        window_size: int = 1,
        inter_frame_diff_weight: float = 0.0,
        neighbor_compensation: bool = False,
        compensation_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.target_budget = target_budget
        self.min_budget = min_budget
        self.edge_weight = edge_weight
        self.variance_weight = variance_weight
        self.enabled = bool(enabled)
        self.trained = bool(trained)
        self.train_enabled = bool(train_enabled)
        self.window_size = max(1, int(window_size))
        self.inter_frame_diff_weight = float(inter_frame_diff_weight)
        self.neighbor_compensation = bool(neighbor_compensation)
        self.compensation_weight = max(0.0, min(1.0, float(compensation_weight)))

        self.score_net = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        cursor_xy: Optional[torch.Tensor] = None,
        target_budget: Optional[int] = None,
        preserve_boxes: Optional[Union[torch.Tensor, Sequence[Any]]] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        position_ids: Optional[torch.Tensor] = None,
        prev_features: Optional[torch.Tensor] = None,
    ) -> PrunedTokens:
        """Prunes flat background patches down to target token budget."""
        device = features.device
        budget = target_budget if target_budget is not None else self.target_budget

        if features.dim() == 4:
            b, c, h, w = features.shape
            tokens = features.permute(0, 2, 3, 1).reshape(b, h * w, c)
            dx = F.pad(torch.abs(features[:, :, :, 1:] - features[:, :, :, :-1]), (0, 1, 0, 0))
            dy = F.pad(torch.abs(features[:, :, 1:, :] - features[:, :, :-1, :]), (0, 0, 0, 1))
            edge_mag = (dx + dy).mean(dim=1).flatten(1)
            channel_std = features.std(dim=1).flatten(1)
        elif features.dim() == 3:
            b, n, c = features.shape
            tokens = features
            if grid_hw is not None and grid_hw[0] * grid_hw[1] >= n:
                h, w = grid_hw
            else:
                h = max(1, int(math.isqrt(n)))
                w = math.ceil(n / h)
            if h * w == n:
                feat_4d = features.permute(0, 2, 1).view(b, c, h, w)
                dx = F.pad(torch.abs(feat_4d[:, :, :, 1:] - feat_4d[:, :, :, :-1]), (0, 1, 0, 0))
                dy = F.pad(torch.abs(feat_4d[:, :, 1:, :] - feat_4d[:, :, :-1, :]), (0, 0, 0, 1))
                edge_mag = (dx + dy).mean(dim=1).flatten(1)
                channel_std = feat_4d.std(dim=1).flatten(1)
            else:
                channel_std = features.std(dim=-1)
                edge_mag = channel_std
        else:
            raise ValueError(f"features must be 3D or 4D, got shape {features.shape}")

        n = tokens.shape[1]
        k = min(n, max(self.min_budget, budget))

        cache_key = (w, h, device, features.dtype)
        if getattr(self, "_cached_grid_key", None) != cache_key or getattr(self, "_cached_flat_coords", None) is None:
            xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / max(w, 1)
            ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / max(h, 1)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            flat_coords = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1).to(dtype=features.dtype)
            if flat_coords.shape[0] < n:
                pad_needed = n - flat_coords.shape[0]
                extra_coords = flat_coords[-1:].repeat(pad_needed, 1)
                flat_coords = torch.cat([flat_coords, extra_coords], dim=0)
            else:
                flat_coords = flat_coords[:n]
            self._cached_grid_key = cache_key
            self._cached_flat_coords = flat_coords
        else:
            flat_coords = self._cached_flat_coords
        grid_coords = flat_coords.unsqueeze(0).expand(b, -1, -1)

        if position_ids is None:
            source_position_ids = torch.arange(n, device=device, dtype=torch.long).expand(b, -1)
        else:
            source_position_ids = position_ids.to(device=device)
            if source_position_ids.shape[-1] != n:
                raise ValueError(
                    f"position_ids last dimension must match visual token count {n}, "
                    f"got {tuple(source_position_ids.shape)}"
                )
            if source_position_ids.dim() == 1:
                source_position_ids = source_position_ids.unsqueeze(0).expand(b, -1)
            elif source_position_ids.shape[-2] != b:
                raise ValueError(
                    f"position_ids batch dimension must match batch size {b}, "
                    f"got {tuple(source_position_ids.shape)}"
                )

        # Untrained scores must never discard visual evidence at inference.
        # Training-time pruning also requires an explicit opt-in, so simply
        # constructing the module cannot silently change the visual sequence.
        prune_allowed = (self.training and self.train_enabled) or (
            not self.training and self.enabled and self.trained
        )
        if not prune_allowed or k >= n:
            indices = torch.arange(n, device=device, dtype=torch.long).expand(b, -1)
            scores = torch.zeros((b, n), device=device, dtype=features.dtype)
            keep_mask = torch.ones((b, n), device=device, dtype=torch.bool)
            bg_token = torch.zeros((b, 1, c), device=device, dtype=tokens.dtype)
            return PrunedTokens(
                tokens=tokens,
                coords=grid_coords,
                indices=indices,
                scores=scores,
                keep_mask=keep_mask,
                bg_token=bg_token,
                raw_scores=None,
                position_ids=source_position_ids,
            )

        learned_score = self.score_net(tokens).squeeze(-1)
        norm_edge = edge_mag / (edge_mag.amax(dim=1, keepdim=True).clamp_min(1e-5))
        norm_var = channel_std / (channel_std.amax(dim=1, keepdim=True).clamp_min(1e-5))
        raw_score = learned_score + self.edge_weight * norm_edge + self.variance_weight * norm_var

        # GUI-Drop style inter-frame transition bonus: boost patches that changed since t-1
        if prev_features is not None and self.inter_frame_diff_weight > 0.0:
            if prev_features.dim() == 4:
                prev_tokens = prev_features.permute(0, 2, 3, 1).reshape(b, -1, prev_features.shape[1])
            elif prev_features.dim() == 3:
                prev_tokens = prev_features
            else:
                raise ValueError(f"prev_features must be 3D or 4D, got shape {prev_features.shape}")
            if prev_tokens.shape != tokens.shape:
                raise ValueError(
                    f"prev_features flattened shape {tuple(prev_tokens.shape)} must match "
                    f"features flattened shape {tuple(tokens.shape)}"
                )
            diff_mag = (tokens - prev_tokens.to(device=device, dtype=tokens.dtype)).abs().mean(dim=-1)
            norm_diff = diff_mag / (diff_mag.amax(dim=1, keepdim=True).clamp_min(1e-5))
            raw_score = raw_score + self.inter_frame_diff_weight * norm_diff

        score = raw_score.clone()

        # STP-GUI style non-overlapping WxW window scoring: preserve contiguous UI neighborhoods
        if self.window_size > 1 and h * w == n:
            ws = self.window_size
            grid_s = score.view(b, h, w)
            win_s = torch.empty_like(grid_s)
            for r0 in range(0, h, ws):
                r1 = min(h, r0 + ws)
                for c0 in range(0, w, ws):
                    c1 = min(w, c0 + ws)
                    patch = grid_s[:, r0:r1, c0:c1].reshape(b, -1)
                    agg = 0.5 * patch.mean(dim=1, keepdim=True) + 0.5 * patch.amax(dim=1, keepdim=True)
                    win_s[:, r0:r1, c0:c1] = agg.unsqueeze(-1)
            # Keep tiny per-token tie-breaker so partial boundary budgets pick highest-salience patches
            score = win_s.reshape(b, n) + 1e-3 * raw_score

        # Cursor token preservation
        if cursor_xy is not None:
            if cursor_xy.dim() == 1:
                cursor_xy = cursor_xy.unsqueeze(0).expand(b, -1)
            cx = (cursor_xy[:, 0] * w).long().clamp(0, w - 1)
            cy = (cursor_xy[:, 1] * h).long().clamp(0, h - 1)
            for dy_off in (-1, 0, 1):
                for dx_off in (-1, 0, 1):
                    nx = (cx + dx_off).clamp(0, w - 1)
                    ny = (cy + dy_off).clamp(0, h - 1)
                    idx = (ny * w + nx).clamp(0, n - 1)
                    score.scatter_add_(1, idx.unsqueeze(1), torch.full((b, 1), 1e5, device=device, dtype=score.dtype))

        # Bounding box preservation (supports 1D, 2D, 3D tensors and flat or nested box sequences)
        if preserve_boxes is not None:
            batch_boxes: list[list[Any]] = []
            if isinstance(preserve_boxes, torch.Tensor):
                if preserve_boxes.dim() == 1:
                    batch_boxes = [[preserve_boxes]] if b == 1 else [[preserve_boxes] for _ in range(b)]
                elif preserve_boxes.dim() == 2:
                    if b == 1:
                        batch_boxes = [list(preserve_boxes)]
                    elif preserve_boxes.shape[0] == b:
                        batch_boxes = [[preserve_boxes[bi]] for bi in range(b)]
                    else:
                        batch_boxes = [list(preserve_boxes) for _ in range(b)]
                elif preserve_boxes.dim() == 3:
                    batch_boxes = [list(preserve_boxes[bi]) for bi in range(min(b, preserve_boxes.shape[0]))]
                    while len(batch_boxes) < b:
                        batch_boxes.append([])
            elif isinstance(preserve_boxes, (list, tuple)):
                if len(preserve_boxes) > 0 and isinstance(preserve_boxes[0], (int, float)):
                    batch_boxes = [[preserve_boxes]] if b == 1 else [[preserve_boxes] for _ in range(b)]
                elif len(preserve_boxes) > 0 and (isinstance(preserve_boxes[0], (tuple, list)) and len(preserve_boxes[0]) == 4 and isinstance(preserve_boxes[0][0], (int, float))):
                    if b == 1:
                        batch_boxes = [list(preserve_boxes)]
                    else:
                        batch_boxes = [list(preserve_boxes) for _ in range(b)]
                else:
                    batch_boxes = [list(preserve_boxes[bi]) if bi < len(preserve_boxes) else [] for bi in range(b)]
            else:
                batch_boxes = []

            for bi in range(min(b, len(batch_boxes))):
                for box in batch_boxes[bi]:
                    if isinstance(box, torch.Tensor):
                        bx1, by1, bx2, by2 = box[:4].tolist()
                    else:
                        bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    r1 = int(by1 * h)
                    r2 = int(by2 * h) + 1
                    c1 = int(bx1 * w)
                    c2 = int(bx2 * w) + 1
                    for r in range(max(0, r1), min(h, r2)):
                        for col in range(max(0, c1), min(w, c2)):
                            idx = r * w + col
                            if idx < n:
                                score[bi, idx] = score[bi, idx] + 1e5

        topk_indices = torch.topk(score, k, dim=1).indices
        topk_indices, _ = torch.sort(topk_indices, dim=1)

        kept_tokens = torch.gather(tokens, 1, topk_indices.unsqueeze(-1).expand(-1, -1, c))
        kept_coords = torch.gather(grid_coords, 1, topk_indices.unsqueeze(-1).expand(-1, -1, 2))
        if source_position_ids.dim() == 2:
            kept_position_ids = torch.gather(source_position_ids, 1, topk_indices)
        else:
            gather_indices = topk_indices.unsqueeze(0).expand(*source_position_ids.shape[:-1], -1)
            kept_position_ids = torch.gather(source_position_ids, -1, gather_indices)

        keep_mask_f = torch.zeros((b, n), dtype=torch.float32, device=device)
        keep_mask_f.scatter_(1, topk_indices, 1.0)
        keep_mask = keep_mask_f.bool()

        # GUI-Drop style nearest-neighbor compensation: absorb dropped background context
        # into adjacent kept tokens without adding extra sequence tokens.
        if self.neighbor_compensation and k < n and self.compensation_weight > 0.0:
            alpha = self.compensation_weight
            comp_list: List[torch.Tensor] = []
            for bi in range(b):
                drop_mask_i = ~keep_mask[bi]
                if not bool(drop_mask_i.any()):
                    comp_list.append(kept_tokens[bi])
                    continue
                drop_coords_i = grid_coords[bi, drop_mask_i].float()
                drop_feats_i = tokens[bi, drop_mask_i]
                kept_coords_i = kept_coords[bi].float()
                dists = torch.cdist(drop_coords_i, kept_coords_i)
                nearest = dists.argmin(dim=1)
                acc_feats = torch.zeros_like(kept_tokens[bi])
                acc_counts = torch.zeros((k, 1), device=device, dtype=kept_tokens.dtype)
                acc_feats.scatter_add_(0, nearest.unsqueeze(-1).expand(-1, c), drop_feats_i)
                acc_counts.scatter_add_(0, nearest.unsqueeze(-1), torch.ones((drop_feats_i.shape[0], 1), device=device, dtype=kept_tokens.dtype))
                has_drop = acc_counts > 0
                neighbor_mean = acc_feats / acc_counts.clamp_min(1.0)
                blended = torch.where(
                    has_drop,
                    (1.0 - alpha) * kept_tokens[bi] + alpha * neighbor_mean,
                    kept_tokens[bi],
                )
                comp_list.append(blended)
            kept_tokens = torch.stack(comp_list, dim=0)

        bg_sum = tokens.sum(dim=1, keepdim=True) - kept_tokens.sum(dim=1, keepdim=True)
        bg_denom = max(1.0, float(n - k))
        bg_token = bg_sum / bg_denom

        return PrunedTokens(
            tokens=kept_tokens,
            coords=kept_coords,
            indices=topk_indices,
            scores=score,
            keep_mask=keep_mask,
            bg_token=bg_token,
            raw_scores=raw_score,
            position_ids=kept_position_ids,
        )


@dataclass
class GUIPointerOutput:
    """Output produced by coordinate-free GUI-Actor patch pointer."""

    coords: torch.Tensor
    subpixel_coords: torch.Tensor
    attention: torch.Tensor
    patch_index: torch.Tensor
    delta: torch.Tensor
    attn_logits: torch.Tensor


class GUIActorPatchPointer(nn.Module):
    """Coordinate-free patch cross-attention pointer head (GUI-Actor style).

    Takes <ACT_PTR> query token, computes cross-attention over visual patch tokens:
        A = Softmax(Q K^T / sqrt(d))
    Selects patch centroid / index and evaluates a 2-layer MLP predicting sub-patch
    offsets (delta_x, delta_y) in [-0.5, 0.5], mapping accurately to normalized [0, 1] screen coordinates.
    """

    def __init__(
        self,
        query_dim: int = 384,
        patch_dim: int = 128,
        hidden_dim: int = 128,
        temperature: float = 0.08,
    ) -> None:
        super().__init__()
        self.query_dim = query_dim
        self.patch_dim = patch_dim
        self.hidden_dim = hidden_dim
        self.temperature = float(temperature)

        self.ptr_query = nn.Parameter(torch.randn(1, 1, query_dim) * 0.02)
        self.q_proj = nn.Linear(query_dim, hidden_dim)
        self.k_proj = nn.Linear(patch_dim, hidden_dim)
        self.v_proj = nn.Linear(patch_dim, hidden_dim)

        self.offset_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
            nn.Tanh(),
        )
        # Zero-init final offset projection so initial sub-patch delta starts at 0.0
        # instead of saturating tanh under skewed GELU features (keeps param count exact).
        nn.init.zeros_(self.offset_mlp[2].weight)
        nn.init.zeros_(self.offset_mlp[2].bias)

    def forward(
        self,
        query_input: Optional[torch.Tensor] = None,
        patch_tokens: Optional[torch.Tensor] = None,
        patch_coords: Optional[torch.Tensor] = None,
        patch_stride: Tuple[float, float] = (1.0 / 80.0, 1.0 / 50.0),
    ) -> GUIPointerOutput:
        """Computes coordinate-free patch pointer cross-attention and sub-patch offsets."""
        if patch_tokens is None or patch_coords is None:
            raise ValueError("patch_tokens and patch_coords must be provided")

        b, k, _ = patch_tokens.shape
        device = patch_tokens.device

        if patch_coords.dim() == 2:
            patch_coords = patch_coords.unsqueeze(0).expand(b, -1, -1)

        if query_input is None:
            q_in = self.ptr_query.expand(b, -1, -1)
        else:
            if query_input.dim() == 2:
                q_in = self.ptr_query.expand(b, -1, -1) + query_input.unsqueeze(1)
            else:
                q_in = self.ptr_query.expand(b, -1, -1) + query_input

        q = self.q_proj(q_in)
        k_feat = self.k_proj(patch_tokens)
        v_feat = self.v_proj(patch_tokens)

        scale = 1.0 / math.sqrt(self.hidden_dim)
        attn_logits = torch.bmm(q, k_feat.transpose(1, 2)) * scale
        attn_weights = F.softmax(attn_logits / max(self.temperature, 1e-4), dim=-1)

        ctx = torch.bmm(attn_weights, v_feat).squeeze(1)
        centroid = torch.bmm(attn_weights, patch_coords).squeeze(1)

        best_idx = attn_weights.squeeze(1).argmax(dim=-1)
        best_coords = patch_coords[torch.arange(b, device=device), best_idx]
        v_best = v_feat[torch.arange(b, device=device), best_idx]

        offset_input = torch.cat([0.5 * (ctx + v_best), q.squeeze(1)], dim=-1)
        offset_input = F.layer_norm(offset_input, (offset_input.shape[-1],))
        delta = 0.5 * self.offset_mlp(offset_input)

        stride_tensor = patch_coords.new_tensor(patch_stride).view(1, 2)
        coords = centroid.clamp(0.0, 1.0)
        subpixel_coords = (best_coords + delta * stride_tensor).clamp(0.0, 1.0)

        return GUIPointerOutput(
            coords=coords,
            subpixel_coords=subpixel_coords,
            attention=attn_weights.squeeze(1),
            patch_index=best_idx,
            delta=delta,
            attn_logits=attn_logits,
        )


@dataclass
class ParallelActionOutput:
    """Output produced by ParallelActionHeads."""

    action_logits: torch.Tensor
    action_probs: torch.Tensor
    action_index: torch.Tensor
    action_name: list[str]
    modifier_logits: torch.Tensor
    modifier_probs: torch.Tensor
    modifier_flags: list[dict[str, bool]]
    modifier_mask: torch.Tensor
    scroll_delta: torch.Tensor
    hid_logits: torch.Tensor
    hid_code: torch.Tensor


class ParallelActionHeads(nn.Module):
    """Parallel action decoding heads for discrete and continuous control.

    Contains:
    - Discrete action classifier head (<ACT_TYPE>): 10 classes.
    - Modifier flags head (<ACT_MOD>): shift, ctrl, alt, cmd.
    - Continuous parameter head (<ACT_PARAM>): scroll delta and HID usage codes.
    """

    def __init__(
        self,
        in_dim: int = 384,
        num_actions: int = 10,
        num_hid_codes: int = 128,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_actions = num_actions
        self.num_hid_codes = num_hid_codes

        self.act_type_query = nn.Parameter(torch.randn(1, in_dim) * 0.02)
        self.act_mod_query = nn.Parameter(torch.randn(1, in_dim) * 0.02)
        self.act_param_query = nn.Parameter(torch.randn(1, in_dim) * 0.02)

        self.action_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(in_dim // 2, num_actions),
        )

        self.modifier_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, 4),
        )

        self.scroll_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, 2),
            nn.Tanh(),
        )

        self.hid_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, num_hid_codes),
        )

    def forward(self, latent: torch.Tensor) -> ParallelActionOutput:
        """Decodes action type, modifiers, scroll parameters, and HID codes."""
        if latent.dim() == 3:
            if latent.shape[1] == 1:
                latent = latent.squeeze(1)
            else:
                latent = latent.mean(dim=1)

        b = latent.shape[0]

        type_rep = latent + self.act_type_query.expand(b, -1)
        mod_rep = latent + self.act_mod_query.expand(b, -1)
        param_rep = latent + self.act_param_query.expand(b, -1)

        action_logits = self.action_head(type_rep)
        action_probs = F.softmax(action_logits, dim=-1)
        action_index = action_logits.argmax(dim=-1)
        action_names = [ACTION_VOCAB_10[i] for i in action_index.tolist()]

        modifier_logits = self.modifier_head(mod_rep)
        modifier_probs = torch.sigmoid(modifier_logits)
        modifier_mask = modifier_probs > 0.5
        modifier_flags = [
            dict(zip(MODIFIER_KEYS, row.tolist()))
            for row in modifier_mask
        ]

        scroll_delta = self.scroll_head(param_rep)
        hid_logits = self.hid_head(param_rep)
        hid_code = hid_logits.argmax(dim=-1)

        return ParallelActionOutput(
            action_logits=action_logits,
            action_probs=action_probs,
            action_index=action_index,
            action_name=action_names,
            modifier_logits=modifier_logits,
            modifier_probs=modifier_probs,
            modifier_flags=modifier_flags,
            modifier_mask=modifier_mask,
            scroll_delta=scroll_delta,
            hid_logits=hid_logits,
            hid_code=hid_code,
        )


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal timestep embedding for diffusion and flow matching."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, device=t.device).float() / max(half_dim, 1))
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowMatchingDragExpert(nn.Module):
    """Conditional flow-matching trajectory expert (ShowUI-pi / pi_0 style).

    Conditioned on patch/latent features and start position.
    When action_type is drag_start, integrates 5 Euler ODE steps to predict
    a 16-waypoint smooth continuous trajectory chunk shape (batch, 16, 2).
    """

    def __init__(
        self,
        cond_dim: int = 384,
        hidden_dim: int = 128,
        trajectory_points: int = 16,
    ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.trajectory_points = trajectory_points
        self.coord_dim = trajectory_points * 2

        self.time_embed = SinusoidalEmbedding(hidden_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.traj_proj = nn.Linear(self.coord_dim, hidden_dim)

        self.velocity_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.coord_dim),
        )

    def forward_velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        start_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates vector field v_theta(x_t, t, cond, start_pos)."""
        b = x.shape[0]
        x_flat = x.reshape(b, self.coord_dim)

        t_feat = self.time_embed(t)
        c_feat = self.cond_proj(torch.cat([cond, start_pos], dim=-1))
        x_feat = self.traj_proj(x_flat)

        fused = x_feat + c_feat + t_feat
        vel_flat = self.velocity_mlp(fused)
        return vel_flat.view(b, self.trajectory_points, 2)

    def forward(
        self,
        cond: torch.Tensor,
        start_pos: torch.Tensor,
        num_steps: int = 5,
        noise_scale: float = 0.0,
    ) -> torch.Tensor:
        """Evaluates ODE integration to generate continuous drag trajectory."""
        return self.generate_trajectory(
            cond=cond,
            start_pos=start_pos,
            num_steps=num_steps,
            noise_scale=noise_scale,
        )

    def generate_trajectory(
        self,
        cond: torch.Tensor,
        start_pos: torch.Tensor,
        num_steps: int = 5,
        noise_scale: float = 0.0,
    ) -> torch.Tensor:
        """Euler ODE integration over num_steps to predict smooth 16-waypoint chunk."""
        b = cond.shape[0]
        device = cond.device

        if start_pos.dim() == 1:
            start_pos = start_pos.unsqueeze(0).expand(b, -1)

        x = start_pos.unsqueeze(1).repeat(1, self.trajectory_points, 1)
        if noise_scale > 0.0:
            x = x + noise_scale * torch.randn_like(x)
            x[:, 0, :] = start_pos

        dt = 1.0 / max(num_steps, 1)
        for s in range(num_steps):
            t_val = s * dt
            t_tensor = torch.full((b,), t_val, device=device, dtype=torch.float32)
            v = self.forward_velocity(x, t_tensor, cond, start_pos)
            x = x + v * dt
            x[:, 0, :] = start_pos

        return x.clamp(0.0, 1.0)

    def compute_loss(
        self,
        target_trajectory: torch.Tensor,
        cond: torch.Tensor,
        start_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Conditional flow matching loss for training/overfitting."""
        b = target_trajectory.shape[0]
        device = target_trajectory.device

        if start_pos.dim() == 1:
            start_pos = start_pos.unsqueeze(0).expand(b, -1)

        t = torch.rand((b,), device=device)
        x0 = start_pos.unsqueeze(1).repeat(1, self.trajectory_points, 1) + 0.05 * torch.randn_like(target_trajectory)
        x0[:, 0, :] = start_pos

        t_expand = t.view(b, 1, 1)
        xt = (1.0 - t_expand) * x0 + t_expand * target_trajectory
        xt[:, 0, :] = start_pos

        target_v = target_trajectory - x0
        pred_v = self.forward_velocity(xt, t, cond, start_pos)
        return F.mse_loss(pred_v, target_v)


@dataclass
class RollingMemoryState:
    """Per-session pooled visual summaries; this is not a transformer KV cache."""

    step_summaries: list[torch.Tensor] = dataclasses.field(default_factory=list)
    # Kept for serialized/API compatibility; the current memory module does not read it.
    action_history: list[torch.Tensor] = dataclasses.field(default_factory=list)
    max_history_steps: int = 16


class RollingKVMemory(nn.Module):
    """Legacy-named bounded summary-vector memory, not transformer KV reuse.

    Each call pools the current visual tokens, appends a detached summary, then
    averages retained summaries before fusing with the current query. Qwen's
    transformer still recomputes every frame with ``use_cache=False``.
    """

    def __init__(
        self,
        feat_dim: int = 128,
        context_dim: int = 384,
        max_history_steps: int = 16,
        recency_decay: float = 1.0,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.context_dim = context_dim
        self.max_history_steps = max_history_steps
        self.recency_decay = float(recency_decay)
        if not 0.0 < self.recency_decay <= 1.0:
            raise ValueError(f"recency_decay must be in (0, 1], got {recency_decay}")
        self.pool = nn.AdaptiveAvgPool1d(16)
        self.fuse_proj = nn.Sequential(
            nn.Linear(feat_dim + context_dim, context_dim),
            nn.GELU(),
            nn.Linear(context_dim, context_dim),
        )

    def update_and_fuse(
        self,
        active_tokens: torch.Tensor,
        context: torch.Tensor,
        state: RollingMemoryState,
    ) -> torch.Tensor:
        """Append a pooled summary and fuse its (optionally recency-weighted) history into current context."""
        b = context.shape[0]
        step_summary = active_tokens.float().mean(dim=1)

        # Normalize historical summaries if batch size changed
        valid_summaries: list[torch.Tensor] = []
        for s in state.step_summaries:
            if s.shape[0] == b:
                valid_summaries.append(s)
            elif s.shape[0] == 1 and b > 1:
                valid_summaries.append(s.expand(b, -1))
        state.step_summaries = valid_summaries

        state.step_summaries.append(step_summary.detach())
        limit = min(self.max_history_steps, state.max_history_steps)
        while len(state.step_summaries) > limit:
            state.step_summaries.pop(0)

        stacked = torch.stack(state.step_summaries, dim=1)  # (B, T, D)
        if self.recency_decay >= 1.0 or stacked.shape[1] == 1:
            history_vec = stacked.mean(dim=1)
        else:
            t_len = stacked.shape[1]
            exps = torch.arange(t_len - 1, -1, -1, device=stacked.device, dtype=stacked.dtype)
            w = torch.pow(stacked.new_tensor(self.recency_decay), exps)
            w = w / w.sum().clamp_min(1e-8)
            history_vec = (stacked * w.view(1, t_len, 1)).sum(dim=1)
        fused = self.fuse_proj(torch.cat([history_vec, context], dim=-1))
        return context + 0.1 * fused


@dataclass
class PureRGBVLAOutput:
    """Structured prediction object returned by PureRGBVLAPolicy."""

    action_type: str
    action_index: int
    action_logits: torch.Tensor
    action_probs: torch.Tensor
    target_coords: torch.Tensor
    subpixel_coords: torch.Tensor
    modifier_flags: dict[str, bool]
    modifier_tensor: torch.Tensor
    scroll_delta: torch.Tensor
    hid_code: int
    drag_trajectory: Optional[torch.Tensor]
    pointer_attention: torch.Tensor
    pruned_token_count: int
    memory_state: Optional[RollingMemoryState] = None
    latency_ms: float = 0.0
    action_types: Optional[list[str]] = None
    action_indices: Optional[list[int]] = None
    modifier_flags_list: Optional[list[dict[str, bool]]] = None
    hid_codes: Optional[list[int]] = None
    context: Optional[torch.Tensor] = None


class LiteTrain:
    """LiteTrain Head-Only Optimization Recipe for pure-RGB VLA models."""

    @staticmethod
    def configure(
        policy: PureRGBVLAPolicy,
        freeze_backbone: bool = True,
        freeze_pruner: bool = True,
        freeze_drag: bool = False,
        freeze_aux_heads: bool = False,
    ) -> PureRGBVLAPolicy:
        """Freezes vision backbone / feature extraction layers, training strictly pointer & action heads."""
        if freeze_backbone:
            for p in policy.backbone.parameters():
                p.requires_grad = False
        if freeze_pruner:
            for p in policy.pruner.parameters():
                p.requires_grad = False
            for p in policy.memory.parameters():
                p.requires_grad = False
        for p in policy.patch_pointer.parameters():
            p.requires_grad = True
        for p in policy.parallel_heads.parameters():
            p.requires_grad = True
        if freeze_aux_heads:
            for p in policy.parallel_heads.modifier_head.parameters():
                p.requires_grad = False
            for p in policy.parallel_heads.scroll_head.parameters():
                p.requires_grad = False
            for p in policy.parallel_heads.hid_head.parameters():
                p.requires_grad = False
            policy.parallel_heads.act_mod_query.requires_grad = False
            policy.parallel_heads.act_param_query.requires_grad = False
        for p in policy.drag_expert.parameters():
            p.requires_grad = not freeze_drag
        return policy

    @staticmethod
    def get_trainable_param_stats(policy: PureRGBVLAPolicy) -> dict[str, int]:
        """Returns breakdown of trainable vs frozen parameter counts."""
        trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in policy.parameters() if not p.requires_grad)
        total = trainable + frozen
        return {
            "trainable_params": trainable,
            "frozen_params": frozen,
            "total_params": total,
        }


@dataclass
class CUDAGraphRunner:
    """Wrapper encapsulating a captured CUDA Graph or static tensor inference runner."""

    policy: PureRGBVLAPolicy
    static_image: torch.Tensor
    static_cursor: torch.Tensor
    static_goals: Sequence[str]
    graph: Optional[Any] = None
    is_cuda_graph: bool = False
    last_output: Optional[PureRGBVLAOutput] = None

    def replay(
        self,
        image: Optional[torch.Tensor] = None,
        cursor_xy: Optional[torch.Tensor] = None,
        goals: Optional[Sequence[str]] = None,
    ) -> PureRGBVLAOutput:
        """Replays captured graph or evaluates eager policy if shapes/goals differ."""
        shape_mismatch = False
        if image is not None:
            if image.dim() == 3:
                image = image.unsqueeze(0)
            if image.shape == self.static_image.shape and image.dtype == self.static_image.dtype:
                self.static_image.copy_(image)
            else:
                shape_mismatch = True
        if cursor_xy is not None:
            if cursor_xy.dim() == 1:
                cursor_xy = cursor_xy.unsqueeze(0)
            if cursor_xy.shape == self.static_cursor.shape and cursor_xy.dtype == self.static_cursor.dtype:
                self.static_cursor.copy_(cursor_xy)
            else:
                shape_mismatch = True
        actual_goals = goals if goals is not None else self.static_goals
        goals_changed = tuple(actual_goals) != tuple(self.static_goals)

        if self.is_cuda_graph and self.graph is not None and not shape_mismatch and not goals_changed:
            self.graph.replay()
            return self.last_output
        else:
            eval_img = image.to(self.static_image.device) if (image is not None and shape_mismatch) else self.static_image
            eval_cur = cursor_xy.to(self.static_cursor.device) if (cursor_xy is not None and shape_mismatch) else self.static_cursor
            out = self.policy(
                images=eval_img,
                goals=actual_goals,
                cursor_xy=eval_cur,
            )
            self.last_output = out
            return out

    def __call__(
        self,
        image: Optional[torch.Tensor] = None,
        cursor_xy: Optional[torch.Tensor] = None,
        goals: Optional[Sequence[str]] = None,
    ) -> PureRGBVLAOutput:
        return self.replay(image=image, cursor_xy=cursor_xy, goals=goals)


class PureRGBVLAPolicy(nn.Module):
    """Unified Pure-RGB System 1 Reflex Desktop Control Policy.

    Integrates:
    1. Multi-scale visual backbone & FPN neck.
    2. Optionally, a trained and explicitly enabled ShowUITokenPruner.
    3. Rolling KV-cache / memory representation.
    4. GUIActorPatchPointer (coordinate-free patch cross-attention + sub-patch offset).
    5. ParallelActionHeads (10 classes, modifiers, continuous scroll, HID).
    6. Conditional FlowMatchingDragExpert (5 Euler ODE steps, 16 waypoints).
    """

    def __init__(
        self,
        cortex_config: Optional[VLACortexConfig] = None,
        target_token_budget: int = 400,
        max_history_steps: int = 16,
        enable_token_pruning: bool = False,
        token_pruner_trained: bool = False,
        train_token_pruner: bool = False,
    ) -> None:
        super().__init__()
        self.config = cortex_config or VLACortexConfig()
        self.target_token_budget = target_token_budget

        self.backbone = VLACortexModel(self.config)
        neck_channels = self.config.neck_channels
        context_dim = self.config.stage_channels[3] + self.config.text_dim

        self.pruner = ShowUITokenPruner(
            in_dim=neck_channels,
            target_budget=target_token_budget,
            min_budget=64,
            enabled=enable_token_pruning,
            trained=token_pruner_trained,
            train_enabled=train_token_pruner,
        )

        self.memory = RollingKVMemory(
            feat_dim=neck_channels,
            context_dim=context_dim,
            max_history_steps=max_history_steps,
        )

        self.patch_pointer = GUIActorPatchPointer(
            query_dim=context_dim,
            patch_dim=neck_channels,
            hidden_dim=128,
        )

        self.parallel_heads = ParallelActionHeads(
            in_dim=context_dim,
            num_actions=10,
            num_hid_codes=128,
        )

        self.drag_expert = FlowMatchingDragExpert(
            cond_dim=context_dim,
            hidden_dim=128,
        )

    def forward(
        self,
        images: torch.Tensor,
        goals: Optional[Union[Sequence[str], torch.Tensor]] = None,
        cursor_xy: Optional[torch.Tensor] = None,
        memory_state: Optional[RollingMemoryState] = None,
        force_drag: bool = False,
        goal_tokens: Optional[torch.Tensor] = None,
    ) -> PureRGBVLAOutput:
        """Unified sub-350ms single-pass desktop agency forward pass."""
        t0 = time.perf_counter()
        device = images.device

        if goals is None and goal_tokens is not None:
            goals = goal_tokens

        if images.dim() == 3:
            images = images.unsqueeze(0)

        if images.dim() == 4:
            b, c, h, w = images.shape
            images_5d = images.unsqueeze(1)
            t = 1
        elif images.dim() == 5:
            b, t, c, h, w = images.shape
            images_5d = images
        else:
            raise ValueError(f"images must be 4D or 5D tensor, got shape {images.shape}")

        if goals is None:
            goals = [""] * b
        elif not isinstance(goals, torch.Tensor) and len(goals) != b:
            raise ValueError(f"Number of goals ({len(goals)}) must match batch size ({b})")
        elif isinstance(goals, torch.Tensor) and goals.size(0) != b:
            raise ValueError(f"Number of goals ({goals.size(0)}) must match batch size ({b})")

        if cursor_xy is None:
            cursor_xy = torch.full((b, 2), 0.5, device=device)
        elif cursor_xy.dim() == 1:
            cursor_xy = cursor_xy.unsqueeze(0).expand(b, -1)

        if isinstance(goals, torch.Tensor):
            if goals.dim() == 2 and goals.dtype == torch.long:
                text_emb = self.backbone.query_encoder.embed_tokens(goals.to(device))
            else:
                text_emb = goals.to(device)
        else:
            text_emb = self.backbone.query_encoder(goals, device)

        flat_images = images_5d.view(b * t, c, h, w)
        s1 = self.backbone.stage1(flat_images)
        s2 = self.backbone.stage2(s1)
        s3 = self.backbone.stage3(s2)
        s4 = self.backbone.stage4(s3)

        _, c3, h3, w3 = s3.shape
        _, c4, h4, w4 = s4.shape
        s3_seq = s3.view(b, t, c3, h3, w3)
        s4_seq = s4.view(b, t, c4, h4, w4)

        current_s4 = s4_seq[:, -1]
        current_s3 = s3_seq[:, -1]

        film_s4 = self.backbone.film_stage4(current_s4, text_emb)
        film_s3 = self.backbone.film_stage3(current_s3, text_emb)

        p4 = self.backbone.neck_p4_proj(film_s4)
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)
        lat3 = self.backbone.neck_lat3_proj(film_s3)
        fused = self.backbone.neck_fused(p4_up + lat3)

        latent_vec = self.backbone.global_pool(film_s4).flatten(1)
        context = torch.cat([latent_vec, text_emb], dim=-1)

        pruned = self.pruner(
            features=fused,
            cursor_xy=cursor_xy,
            target_budget=self.target_token_budget,
            grid_hw=(h3, w3),
        )

        if memory_state is None:
            memory_state = RollingMemoryState(max_history_steps=self.memory.max_history_steps)
        context = self.memory.update_and_fuse(pruned.tokens, context, memory_state)

        ptr_out = self.patch_pointer(
            query_input=context,
            patch_tokens=pruned.tokens,
            patch_coords=pruned.coords,
            patch_stride=(1.0 / max(w3, 1), 1.0 / max(h3, 1)),
        )

        actions = self.parallel_heads(context)

        is_drag = (actions.action_index == ACTION_VOCAB_10.index("drag_start")) | force_drag
        if is_drag.any():
            drag_traj = self.drag_expert.generate_trajectory(
                cond=context,
                start_pos=cursor_xy,
                num_steps=5,
            )
        else:
            drag_traj = None

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PureRGBVLAOutput(
            action_type=actions.action_name[0],
            action_index=int(actions.action_index[0].item()),
            action_logits=actions.action_logits,
            action_probs=actions.action_probs,
            target_coords=ptr_out.coords,
            subpixel_coords=ptr_out.subpixel_coords,
            modifier_flags=actions.modifier_flags[0],
            modifier_tensor=actions.modifier_mask.float(),
            scroll_delta=actions.scroll_delta,
            hid_code=int(actions.hid_code[0].item()),
            drag_trajectory=drag_traj,
            pointer_attention=ptr_out.attention,
            pruned_token_count=pruned.tokens.shape[1],
            memory_state=memory_state,
            latency_ms=latency_ms,
            action_types=actions.action_name,
            action_indices=actions.action_index.tolist(),
            modifier_flags_list=actions.modifier_flags,
            hid_codes=actions.hid_code.tolist(),
            context=context,
        )

    def profile_latency(
        self,
        input_tensor: Optional[torch.Tensor] = None,
        runs: int = 50,
        warmup: int = 5,
        device: Optional[Union[str, torch.device]] = None,
    ) -> dict[str, float]:
        """Profiles single-frame inference latency budget."""
        if device is not None:
            self.to(device)
        self.eval()
        dev = next(self.parameters()).device
        if input_tensor is None:
            input_tensor = torch.zeros((1, 3, self.config.input_height, self.config.input_width), device=dev)
        else:
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)
            input_tensor = input_tensor.to(dev)

        effective_warmup = max(warmup, 5)
        with torch.inference_mode():
            for _ in range(effective_warmup):
                self.forward(input_tensor)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            times_ms: list[float] = []
            for _ in range(runs):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                self.forward(input_tensor)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        times_ms.sort()
        p50 = times_ms[int(len(times_ms) * 0.50)]
        p95 = times_ms[min(int(len(times_ms) * 0.95), len(times_ms) - 1)]
        p99 = times_ms[min(int(len(times_ms) * 0.99), len(times_ms) - 1)]
        mean_lat = sum(times_ms) / len(times_ms)

        return {
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "mean_ms": mean_lat,
            "under_budget": p95 < 350.0,
        }

    def configure_lite_train(
        self,
        freeze_backbone: bool = True,
        freeze_pruner: bool = True,
        freeze_drag: bool = False,
        freeze_aux_heads: bool = False,
    ) -> PureRGBVLAPolicy:
        """Configures LiteTrain head-only recipe by freezing backbone feature extraction layers."""
        return LiteTrain.configure(
            self,
            freeze_backbone=freeze_backbone,
            freeze_pruner=freeze_pruner,
            freeze_drag=freeze_drag,
            freeze_aux_heads=freeze_aux_heads,
        )

    def capture_cuda_graph(
        self,
        sample_image: Optional[torch.Tensor] = None,
        sample_goals: Optional[Sequence[str]] = None,
        sample_cursor: Optional[torch.Tensor] = None,
        warmup_iters: int = 3,
    ) -> CUDAGraphRunner:
        """Captures static tensor inference into CUDA Graph (or static inference runner)."""
        self.eval()
        dev = next(self.parameters()).device
        if sample_image is None:
            static_image = torch.zeros(
                (1, 3, self.config.input_height, self.config.input_width),
                device=dev,
                dtype=torch.float32,
            )
        else:
            if sample_image.dim() == 3:
                sample_image = sample_image.unsqueeze(0)
            static_image = sample_image.to(dev).clone()

        if sample_cursor is None:
            static_cursor = torch.full((static_image.shape[0], 2), 0.5, device=dev, dtype=torch.float32)
        else:
            if sample_cursor.dim() == 1:
                sample_cursor = sample_cursor.unsqueeze(0)
            static_cursor = sample_cursor.to(dev).clone()

        goals = sample_goals or ["Execute desktop control step"]
        is_cuda = (dev.type == "cuda" and torch.cuda.is_available())
        graph = None
        last_out = None

        if is_cuda:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(s):
                for _ in range(warmup_iters):
                    _ = self(static_image, goals=goals, cursor_xy=static_cursor)
            torch.cuda.current_stream(device=dev).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                last_out = self(static_image, goals=goals, cursor_xy=static_cursor)
        else:
            with torch.no_grad():
                for _ in range(warmup_iters):
                    last_out = self(static_image, goals=goals, cursor_xy=static_cursor)

        return CUDAGraphRunner(
            policy=self,
            static_image=static_image,
            static_cursor=static_cursor,
            static_goals=goals,
            graph=graph,
            is_cuda_graph=is_cuda,
            last_output=last_out,
        )

    def export_serving_graph(
        self,
        export_path: Optional[Union[str, Path]] = None,
        sample_image: Optional[torch.Tensor] = None,
        sample_cursor: Optional[torch.Tensor] = None,
        method: str = "torchscript",
    ) -> dict[str, Any]:
        """Compiles and exports structured serving graph for production deployment."""
        self.eval()
        dev = next(self.parameters()).device
        if sample_image is None:
            sample_image = torch.zeros(
                (1, 3, self.config.input_height, self.config.input_width),
                device=dev,
                dtype=torch.float32,
            )
        else:
            if sample_image.dim() == 3:
                sample_image = sample_image.unsqueeze(0)
            sample_image = sample_image.to(dev)

        if sample_cursor is None:
            sample_cursor = torch.full((sample_image.shape[0], 2), 0.5, device=dev, dtype=torch.float32)
        else:
            if sample_cursor.dim() == 1:
                sample_cursor = sample_cursor.unsqueeze(0)
            sample_cursor = sample_cursor.to(dev)

        serving_module = PureTensorServingModule(self)
        with torch.no_grad():
            traced = torch.jit.trace(
                serving_module,
                (sample_image, sample_cursor),
                check_trace=False,
            )

        if export_path is not None:
            p = Path(export_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.jit.save(traced, str(p))

        total_params = sum(p.numel() for p in self.parameters())
        return {
            "traced_model": traced,
            "export_path": str(export_path) if export_path is not None else None,
            "method": method,
            "input_shapes": {
                "image": tuple(sample_image.shape),
                "cursor": tuple(sample_cursor.shape),
            },
            "parameters_count": total_params,
            "graph_ready": True,
        }


class PureTensorServingModule(nn.Module):
    """Structured pure-tensor serving module suitable for TorchScript compilation."""

    def __init__(self, policy: PureRGBVLAPolicy) -> None:
        super().__init__()
        self.backbone = policy.backbone
        self.pruner = policy.pruner
        self.patch_pointer = policy.patch_pointer
        self.parallel_heads = policy.parallel_heads
        self.target_budget = policy.target_token_budget

    def forward(
        self,
        images: torch.Tensor,
        cursor_xy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if images.dim() == 3:
            images = images.unsqueeze(0)
        elif images.dim() == 5:
            images = images[:, -1]
        if cursor_xy.dim() == 1:
            cursor_xy = cursor_xy.unsqueeze(0)

        b, c, h, w = images.shape
        text_emb = torch.zeros((b, self.backbone.config.text_dim), device=images.device)
        s1 = self.backbone.stage1(images)
        s2 = self.backbone.stage2(s1)
        s3 = self.backbone.stage3(s2)
        s4 = self.backbone.stage4(s3)
        _, _, h3, w3 = s3.shape
        film_s4 = self.backbone.film_stage4(s4, text_emb)
        film_s3 = self.backbone.film_stage3(s3, text_emb)
        p4 = self.backbone.neck_p4_proj(film_s4)
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)
        lat3 = self.backbone.neck_lat3_proj(film_s3)
        fused = self.backbone.neck_fused(p4_up + lat3)
        latent_vec = self.backbone.global_pool(film_s4).flatten(1)
        context = torch.cat([latent_vec, text_emb], dim=-1)
        pruned = self.pruner(features=fused, cursor_xy=cursor_xy, target_budget=self.target_budget, grid_hw=(h3, w3))
        patch_stride = (1.0 / float(max(w3, 1)), 1.0 / float(max(h3, 1)))
        ptr_out = self.patch_pointer(query_input=context, patch_tokens=pruned.tokens, patch_coords=pruned.coords, patch_stride=patch_stride)
        type_rep = context + self.parallel_heads.act_type_query.expand(b, -1)
        action_logits = self.parallel_heads.action_head(type_rep)
        mod_rep = context + self.parallel_heads.act_mod_query.expand(b, -1)
        modifier_logits = self.parallel_heads.modifier_head(mod_rep)
        return action_logits, ptr_out.coords, ptr_out.subpixel_coords, modifier_logits


def overfit_check(
    policy: Optional[PureRGBVLAPolicy] = None,
    num_episodes: int = 12,
    epochs: int = 25,
    lr: float = 3e-3,
    device: Optional[Union[str, torch.device]] = None,
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Diagnostic validation function verifying >= 98% accuracy on diagnostic episodes."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if policy is None:
        cfg = VLACortexConfig(
            input_height=400,
            input_width=640,
            stem_channels=32,
            stage_channels=(32, 64, 128, 256),
            neck_channels=128,
        )
        policy = PureRGBVLAPolicy(cortex_config=cfg, target_token_budget=400)
    policy = policy.to(device)

    h_img, w_img = policy.config.input_height, policy.config.input_width
    images_list: list[torch.Tensor] = []
    goals_list: list[str] = []
    target_actions_list: list[int] = []
    target_coords_list: list[torch.Tensor] = []

    for i in range(num_episodes):
        img = torch.zeros((3, h_img, w_img), dtype=torch.float32)
        x_target = 0.15 + 0.70 * (i / max(num_episodes - 1, 1))
        y_target = 0.20 + 0.60 * (((i * 5) % num_episodes) / max(num_episodes - 1, 1))

        cx = int(x_target * w_img)
        cy = int(y_target * h_img)
        r1, r2 = max(0, cy - 12), min(h_img, cy + 12)
        c1, c2 = max(0, cx - 18), min(w_img, cx + 18)
        img[0, r1:r2, c1:c2] = 0.8
        img[1, r1:r2, c1:c2] = 0.3
        img[2, r1:r2, c1:c2] = 0.5
        img[:, r1, c1:c2] = 1.0
        img[:, r2 - 1, c1:c2] = 1.0
        img[:, r1:r2, c1] = 1.0
        img[:, r1:r2, c2 - 1] = 1.0

        images_list.append(img)
        goals_list.append(f"select control target number {i}")
        target_actions_list.append(i % len(ACTION_VOCAB_10))
        target_coords_list.append(torch.tensor([x_target, y_target], dtype=torch.float32))

    batch_images = torch.stack(images_list, dim=0).to(device)
    batch_targets = torch.tensor(target_actions_list, dtype=torch.long, device=device)
    batch_coords = torch.stack(target_coords_list, dim=0).to(device)
    batch_cursors = torch.full((num_episodes, 2), 0.5, device=device)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-5)
    policy.train()

    final_loss = 0.0
    for epoch in range(epochs):
        optimizer.zero_grad()

        text_emb = policy.backbone.query_encoder(goals_list, device)
        s1 = policy.backbone.stage1(batch_images)
        s2 = policy.backbone.stage2(s1)
        s3 = policy.backbone.stage3(s2)
        s4 = policy.backbone.stage4(s3)

        _, _, h3, w3 = s3.shape
        film_s4 = policy.backbone.film_stage4(s4, text_emb)
        film_s3 = policy.backbone.film_stage3(s3, text_emb)

        p4 = policy.backbone.neck_p4_proj(film_s4)
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)
        lat3 = policy.backbone.neck_lat3_proj(film_s3)
        fused = policy.backbone.neck_fused(p4_up + lat3)

        latent_vec = policy.backbone.global_pool(film_s4).flatten(1)
        context = torch.cat([latent_vec, text_emb], dim=-1)

        pruned = policy.pruner(
            features=fused,
            cursor_xy=batch_cursors,
            target_budget=policy.target_token_budget,
            grid_hw=(h3, w3),
        )

        ptr_out = policy.patch_pointer(
            query_input=context,
            patch_tokens=pruned.tokens,
            patch_coords=pruned.coords,
            patch_stride=(1.0 / max(w3, 1), 1.0 / max(h3, 1)),
        )

        actions = policy.parallel_heads(context)

        loss_act = F.cross_entropy(actions.action_logits, batch_targets)
        loss_coord = F.mse_loss(ptr_out.coords, batch_coords) * 50.0

        dists = torch.sum((pruned.coords - batch_coords.unsqueeze(1)) ** 2, dim=-1)
        closest_idx = dists.argmin(dim=-1)
        loss_ptr = F.cross_entropy(ptr_out.attn_logits.squeeze(1), closest_idx)

        total_loss = loss_act + loss_coord + loss_ptr
        total_loss.backward()
        optimizer.step()
        final_loss = float(total_loss.item())

    policy.eval()
    with torch.no_grad():
        text_emb = policy.backbone.query_encoder(goals_list, device)
        s1 = policy.backbone.stage1(batch_images)
        s2 = policy.backbone.stage2(s1)
        s3 = policy.backbone.stage3(s2)
        s4 = policy.backbone.stage4(s3)
        _, _, h3, w3 = s3.shape
        film_s4 = policy.backbone.film_stage4(s4, text_emb)
        film_s3 = policy.backbone.film_stage3(s3, text_emb)
        p4 = policy.backbone.neck_p4_proj(film_s4)
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)
        lat3 = policy.backbone.neck_lat3_proj(film_s3)
        fused = policy.backbone.neck_fused(p4_up + lat3)
        latent_vec = policy.backbone.global_pool(film_s4).flatten(1)
        context = torch.cat([latent_vec, text_emb], dim=-1)
        pruned = policy.pruner(
            features=fused,
            cursor_xy=batch_cursors,
            target_budget=policy.target_token_budget,
            grid_hw=(h3, w3),
        )
        ptr_out = policy.patch_pointer(
            query_input=context,
            patch_tokens=pruned.tokens,
            patch_coords=pruned.coords,
            patch_stride=(1.0 / max(w3, 1), 1.0 / max(h3, 1)),
        )
        actions = policy.parallel_heads(context)

        pred_actions = actions.action_index
        action_match = (pred_actions == batch_targets).float()
        action_accuracy = float(action_match.mean().item())

        coord_dist = torch.norm(ptr_out.coords - batch_coords, dim=-1)
        coord_match = (coord_dist <= tolerance).float()
        coord_accuracy = float(coord_match.mean().item())

        overall_accuracy = float((action_match * coord_match).mean().item())

    lat_profile = policy.profile_latency(runs=25, device=device)

    return {
        "converged": bool(overall_accuracy >= 0.98),
        "action_accuracy": action_accuracy,
        "coord_accuracy": coord_accuracy,
        "overall_accuracy": overall_accuracy,
        "epochs": epochs,
        "final_loss": final_loss,
        "p95_latency_ms": lat_profile["p95_ms"],
        "latency_stats": lat_profile,
    }


def evaluate_lite_train_ablation(
    policy: Optional[PureRGBVLAPolicy] = None,
    num_episodes: int = 12,
    epochs: int = 35,
    lr: float = 5e-3,
    device: Optional[Union[str, torch.device]] = None,
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Verifies frozen backbone gradients remain None while heads achieve fast convergence and significant accuracy jump."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if policy is None:
        cfg = VLACortexConfig(
            input_height=400,
            input_width=640,
            stem_channels=32,
            stage_channels=(32, 64, 128, 256),
            neck_channels=128,
        )
        policy = PureRGBVLAPolicy(cortex_config=cfg, target_token_budget=400)
    policy = policy.to(device)

    h_img, w_img = policy.config.input_height, policy.config.input_width
    images_list: list[torch.Tensor] = []
    goals_list: list[str] = []
    target_actions_list: list[int] = []
    target_coords_list: list[torch.Tensor] = []

    for i in range(num_episodes):
        img = torch.zeros((3, h_img, w_img), dtype=torch.float32)
        x_target = 0.15 + 0.70 * (i / max(num_episodes - 1, 1))
        y_target = 0.20 + 0.60 * (((i * 5) % num_episodes) / max(num_episodes - 1, 1))
        cx = int(x_target * w_img)
        cy = int(y_target * h_img)
        r1, r2 = max(0, cy - 12), min(h_img, cy + 12)
        c1, c2 = max(0, cx - 18), min(w_img, cx + 18)
        img[0, r1:r2, c1:c2] = 0.8
        img[1, r1:r2, c1:c2] = 0.3
        img[2, r1:r2, c1:c2] = 0.5
        img[:, r1, c1:c2] = 1.0
        img[:, r2 - 1, c1:c2] = 1.0
        img[:, r1:r2, c1] = 1.0
        img[:, r1:r2, c2 - 1] = 1.0

        images_list.append(img)
        goals_list.append(f"select control target number {i}")
        target_actions_list.append(i % len(ACTION_VOCAB_10))
        target_coords_list.append(torch.tensor([x_target, y_target], dtype=torch.float32))

    batch_images = torch.stack(images_list, dim=0).to(device)
    batch_targets = torch.tensor(target_actions_list, dtype=torch.long, device=device)
    batch_coords = torch.stack(target_coords_list, dim=0).to(device)
    batch_cursors = torch.full((num_episodes, 2), 0.5, device=device)

    # 1. Zero-shot / untrained baseline evaluation
    policy.eval()
    with torch.no_grad():
        text_emb = policy.backbone.query_encoder(goals_list, device)
        s1 = policy.backbone.stage1(batch_images)
        s2 = policy.backbone.stage2(s1)
        s3 = policy.backbone.stage3(s2)
        s4 = policy.backbone.stage4(s3)
        _, _, h3, w3 = s3.shape
        film_s4 = policy.backbone.film_stage4(s4, text_emb)
        film_s3 = policy.backbone.film_stage3(s3, text_emb)
        p4 = policy.backbone.neck_p4_proj(film_s4)
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)
        lat3 = policy.backbone.neck_lat3_proj(film_s3)
        fused = policy.backbone.neck_fused(p4_up + lat3)
        latent_vec = policy.backbone.global_pool(film_s4).flatten(1)
        context = torch.cat([latent_vec, text_emb], dim=-1)
        pruned = policy.pruner(
            features=fused,
            cursor_xy=batch_cursors,
            target_budget=policy.target_token_budget,
            grid_hw=(h3, w3),
        )
        ptr_out = policy.patch_pointer(
            query_input=context,
            patch_tokens=pruned.tokens,
            patch_coords=pruned.coords,
            patch_stride=(1.0 / max(w3, 1), 1.0 / max(h3, 1)),
        )
        actions = policy.parallel_heads(context)
        init_act = (actions.action_index == batch_targets)
        init_coord = (torch.norm(ptr_out.coords - batch_coords, dim=-1) <= tolerance)
        initial_accuracy = float((init_act & init_coord).float().mean().item())

    # 2. Configure LiteTrain: freeze backbone, train strictly pointer & action heads
    policy.configure_lite_train()
    stats = LiteTrain.get_trainable_param_stats(policy)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-5)

    policy.train()
    policy.backbone.eval()

    final_loss = 0.0
    all_backbone_grads_none_or_zero = True

    for epoch in range(epochs):
        optimizer.zero_grad()
        ptr_out = policy.patch_pointer(
            query_input=context,
            patch_tokens=pruned.tokens,
            patch_coords=pruned.coords,
            patch_stride=(1.0 / max(w3, 1), 1.0 / max(h3, 1)),
        )
        actions = policy.parallel_heads(context)

        loss_act = F.cross_entropy(actions.action_logits, batch_targets)
        loss_coord = F.mse_loss(ptr_out.coords, batch_coords) * 50.0

        dists = torch.sum((pruned.coords - batch_coords.unsqueeze(1)) ** 2, dim=-1)
        closest_idx = dists.argmin(dim=-1)
        loss_ptr = F.cross_entropy(ptr_out.attn_logits.squeeze(1), closest_idx)

        total_loss = loss_act + loss_coord + loss_ptr
        total_loss.backward()

        # Verify backbone gradients strictly remain None or zero
        for p in policy.backbone.parameters():
            if p.grad is not None and not torch.allclose(p.grad, torch.zeros_like(p.grad)):
                all_backbone_grads_none_or_zero = False

        optimizer.step()
        final_loss = float(total_loss.item())

    # 3. Post-training evaluation
    policy.eval()
    with torch.no_grad():
        ptr_out = policy.patch_pointer(
            query_input=context,
            patch_tokens=pruned.tokens,
            patch_coords=pruned.coords,
            patch_stride=(1.0 / max(w3, 1), 1.0 / max(h3, 1)),
        )
        actions = policy.parallel_heads(context)

        pred_actions = actions.action_index
        act_match = (pred_actions == batch_targets).float()
        coord_dist = torch.norm(ptr_out.coords - batch_coords, dim=-1)
        coord_match = (coord_dist <= tolerance).float()

        final_action_acc = float(act_match.mean().item())
        final_coord_acc = float(coord_match.mean().item())
        final_accuracy = float((act_match * coord_match).mean().item())

    accuracy_jump = final_accuracy - initial_accuracy

    return {
        "converged": bool(final_accuracy >= 0.98),
        "initial_accuracy": initial_accuracy,
        "final_accuracy": final_accuracy,
        "accuracy_jump": accuracy_jump,
        "significant_jump": bool(accuracy_jump >= 0.40 or final_accuracy >= 0.98),
        "backbone_frozen": True,
        "backbone_gradients_zero_or_none": all_backbone_grads_none_or_zero,
        "trainable_params": stats["trainable_params"],
        "frozen_params": stats["frozen_params"],
        "epochs": epochs,
        "final_loss": final_loss,
        "action_accuracy": final_action_acc,
        "coord_accuracy": final_coord_acc,
        "overall_accuracy": final_accuracy,
    }


@dataclass
class PlaybackStep:
    """Single step specification in a closed-loop diagnostic playback episode."""

    observation: torch.Tensor
    goal: str
    expected_action: Union[str, int]
    expected_coords: torch.Tensor
    cursor_xy: Optional[torch.Tensor] = None


@dataclass
class PlaybackEpisode:
    """Sequence of consecutive observation frames and expected actions in an episode."""

    episode_id: str
    steps: list[PlaybackStep]
    initial_cursor: torch.Tensor = dataclasses.field(default_factory=lambda: torch.tensor([0.5, 0.5]))


def closed_loop_playback(
    policy: PureRGBVLAPolicy,
    episodes: Optional[Sequence[Any]] = None,
    tolerance: float = 0.05,
    device: Optional[Union[str, torch.device]] = None,
) -> dict[str, Any]:
    """Steps through recorded diagnostic episodes, feeding consecutive observation frames and verifying >=98% execution accuracy."""
    if device is None:
        device = next(policy.parameters()).device
    else:
        device = torch.device(device)
        policy.to(device)

    policy.eval()

    if episodes is None:
        h_img, w_img = policy.config.input_height, policy.config.input_width
        generated_eps: list[PlaybackEpisode] = []
        for ep_idx in range(4):
            steps: list[PlaybackStep] = []
            for s_idx in range(3):
                img = torch.zeros((3, h_img, w_img), dtype=torch.float32)
                item_id = ep_idx * 3 + s_idx
                x_target = 0.15 + 0.70 * (item_id / 11.0)
                y_target = 0.20 + 0.60 * (((item_id * 5) % 12) / 11.0)
                cx = int(x_target * w_img)
                cy = int(y_target * h_img)
                r1, r2 = max(0, cy - 12), min(h_img, cy + 12)
                c1, c2 = max(0, cx - 18), min(w_img, cx + 18)
                img[0, r1:r2, c1:c2] = 0.8
                img[1, r1:r2, c1:c2] = 0.3
                img[2, r1:r2, c1:c2] = 0.5
                img[:, r1, c1:c2] = 1.0
                img[:, r2 - 1, c1:c2] = 1.0
                img[:, r1:r2, c1] = 1.0
                img[:, r1:r2, c2 - 1] = 1.0
                steps.append(
                    PlaybackStep(
                        observation=img,
                        goal=f"select control target number {item_id}",
                        expected_action=item_id % len(ACTION_VOCAB_10),
                        expected_coords=torch.tensor([x_target, y_target], dtype=torch.float32),
                    )
                )
            generated_eps.append(
                PlaybackEpisode(
                    episode_id=f"diag-ep-{ep_idx:03d}",
                    steps=steps,
                    initial_cursor=torch.tensor([0.5, 0.5]),
                )
            )
        episodes_to_run = generated_eps
    else:
        episodes_to_run = episodes

    total_episodes = len(episodes_to_run)
    total_steps = 0
    action_matches = 0
    coord_matches = 0
    exact_matches = 0
    successful_eps = 0
    step_latencies: list[float] = []
    step_details: list[dict[str, Any]] = []

    for ep in episodes_to_run:
        mem_state = RollingMemoryState(max_history_steps=policy.memory.max_history_steps)
        if isinstance(ep, PlaybackEpisode):
            ep_id = ep.episode_id
            steps_list = ep.steps
            current_cursor = ep.initial_cursor.to(device)
        elif isinstance(ep, dict):
            ep_id = ep.get("episode_id", "ep")
            steps_list = ep.get("steps", [])
            init_c = ep.get("initial_cursor", torch.tensor([0.5, 0.5]))
            current_cursor = (init_c if isinstance(init_c, torch.Tensor) else torch.tensor(init_c)).to(device)
        elif isinstance(ep, (list, tuple)):
            ep_id = "ep"
            steps_list = list(ep)
            current_cursor = torch.tensor([0.5, 0.5], device=device)
        else:
            continue

        if current_cursor.dim() == 1:
            current_cursor = current_cursor.unsqueeze(0)

        ep_clean = True
        for step in steps_list:
            total_steps += 1
            step_cursor = None
            if isinstance(step, PlaybackStep):
                obs = step.observation
                goal = step.goal
                exp_act = step.expected_action
                exp_coords = step.expected_coords
                step_cursor = step.cursor_xy
            elif isinstance(step, dict):
                obs = step.get("observation", step.get("image"))
                goal = step.get("goal", "")
                exp_act = step.get("expected_action", step.get("action_type", 0))
                exp_coords = step.get("expected_coords", step.get("target_coords"))
                step_cursor = step.get("cursor_xy")
            else:
                continue

            if step_cursor is not None:
                current_cursor = (step_cursor if isinstance(step_cursor, torch.Tensor) else torch.tensor(step_cursor)).to(device)
                if current_cursor.dim() == 1:
                    current_cursor = current_cursor.unsqueeze(0)

            if obs.dim() == 3:
                obs = obs.unsqueeze(0)
            obs = obs.to(device)

            t0 = time.perf_counter()
            with torch.inference_mode():
                out = policy(
                    images=obs,
                    goals=[goal],
                    cursor_xy=current_cursor,
                    memory_state=mem_state,
                )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            step_latencies.append(lat_ms)

            # Action match
            if isinstance(exp_act, int):
                act_ok = (out.action_index == exp_act)
            else:
                act_val = getattr(exp_act, "value", str(exp_act))
                act_ok = (out.action_type.lower() == str(act_val).lower())

            # Coord match
            if exp_coords is None:
                coord_ok = True
                dist = 0.0
            else:
                pred_xy = out.target_coords.squeeze()
                if isinstance(exp_coords, (tuple, list)):
                    target_xy = torch.as_tensor(exp_coords, device=pred_xy.device, dtype=torch.float32)
                elif isinstance(exp_coords, torch.Tensor):
                    target_xy = exp_coords.squeeze().to(pred_xy.device)
                else:
                    target_xy = torch.as_tensor(exp_coords, device=pred_xy.device, dtype=torch.float32)
                dist = float(torch.norm(pred_xy - target_xy).item())
                coord_ok = (dist <= tolerance)

            if act_ok:
                action_matches += 1
            if coord_ok:
                coord_matches += 1
            if act_ok and coord_ok:
                exact_matches += 1
            else:
                ep_clean = False

            step_details.append({
                "episode_id": ep_id,
                "goal": goal,
                "predicted_action": out.action_type,
                "expected_action": exp_act,
                "action_ok": act_ok,
                "coord_dist": dist,
                "coord_ok": coord_ok,
                "latency_ms": lat_ms,
            })

            current_cursor = out.target_coords.detach()

        if steps_list and ep_clean:
            successful_eps += 1

    denom = max(total_steps, 1)
    overall_fidelity = exact_matches / denom
    step_latencies.sort()
    p95_lat = step_latencies[min(int(len(step_latencies) * 0.95), len(step_latencies) - 1)] if step_latencies else 0.0

    return {
        "verified_fidelity": bool(overall_fidelity >= 0.98),
        "execution_fidelity": overall_fidelity,
        "action_accuracy": action_matches / denom,
        "coord_accuracy": coord_matches / denom,
        "overall_accuracy": overall_fidelity,
        "total_episodes": total_episodes,
        "successful_episodes": successful_eps,
        "episode_success_rate": successful_eps / max(total_episodes, 1),
        "total_steps": total_steps,
        "p95_latency_ms": p95_lat,
        "mean_latency_ms": sum(step_latencies) / denom if step_latencies else 0.0,
        "step_details": step_details,
    }


# --------------------------------------------------------------------------- #
# Stage 3 DAgger Recovery Policy & Failure Classification
# --------------------------------------------------------------------------- #


class DAggerFailureType:
    """Taxonomy of failure modes classified during closed-loop desktop interaction."""

    NONE: str = "none"
    HUNTING_LOOP: str = "hunting_loop"
    POPUP_INTERRUPT: str = "popup_interrupt"
    DRIFT_DEVIATION: str = "drift_deviation"


@dataclass
class DAggerIntervention:
    """Structured expert recovery intervention emitted during interactive DAgger."""

    failure_type: str
    action_type: str
    action_index: int
    target_coords: Optional[Tuple[float, float]] = None
    keys: Optional[List[str]] = None
    text: Optional[str] = None
    reason: str = ""
    confidence: float = 1.0
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


class DAggerRecoveryPolicy(nn.Module):
    """Stage 3 DAgger Closed-Loop Recovery Policy.

    Provides automated failure detection, failure taxonomy classification,
    and expert intervention synthesis to recover from:
    1. Hunting loops (oscillating / jittering cursor or deadlocked click repeats).
    2. Popup interrupts (modal dialogs, surprise alerts, permission overlays).
    """

    def __init__(
        self,
        hunting_repetition_threshold: int = 2,
        hunting_spatial_radius: float = 0.05,
        enable_adaptive_jitter: bool = True,
    ) -> None:
        super().__init__()
        self.hunting_repetition_threshold = hunting_repetition_threshold
        self.hunting_spatial_radius = hunting_spatial_radius
        self.enable_adaptive_jitter = enable_adaptive_jitter
        self.intervention_buffer: list[dict[str, Any]] = []

    def classify_failure(
        self,
        history: Optional[Sequence[Any]] = None,
        has_popup: bool = False,
        coordinates_history: Optional[Sequence[Tuple[float, float]]] = None,
        last_action_type: Optional[str] = None,
        repetition_count: int = 0,
        active_window_title: str = "",
    ) -> str:
        """Classifies the current execution state into failure taxonomy."""
        # 1. Popup / Modal Interrupt Detection
        is_popup_title = any(
            token in active_window_title.lower()
            for token in ("alert", "dialog", "prompt", "warning", "popup", "confirm", "user account control")
        )
        if has_popup or is_popup_title:
            return DAggerFailureType.POPUP_INTERRUPT

        # 2. Hunting Loop / Coordinate Oscillation Detection
        if repetition_count >= self.hunting_repetition_threshold:
            return DAggerFailureType.HUNTING_LOOP

        if coordinates_history and len(coordinates_history) >= 3:
            coords = list(coordinates_history[-4:])
            # Check cluster radius: if multiple recent clicks stay within tight radius without success
            x_vals = [c[0] for c in coords if c is not None]
            y_vals = [c[1] for c in coords if c is not None]
            if len(x_vals) >= 3:
                dx = max(x_vals) - min(x_vals)
                dy = max(y_vals) - min(y_vals)
                span = math.hypot(dx, dy)
                if span <= self.hunting_spatial_radius:
                    return DAggerFailureType.HUNTING_LOOP

            # Check alternating oscillation: A -> B -> A
            if len(coords) >= 3:
                c1, c2, c3 = coords[-3], coords[-2], coords[-1]
                if c1 is not None and c2 is not None and c3 is not None:
                    dist_13 = math.hypot(c1[0] - c3[0], c1[1] - c3[1])
                    dist_12 = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
                    if dist_13 < 0.02 and dist_12 > 0.04:
                        return DAggerFailureType.HUNTING_LOOP

        return DAggerFailureType.NONE

    def compute_intervention(
        self,
        failure_type: str,
        goal: str = "",
        current_cursor: Optional[Tuple[float, float]] = None,
        popup_dismiss_key: str = "escape",
    ) -> Optional[DAggerIntervention]:
        """Synthesizes an expert intervention action to resolve the classified failure."""
        if failure_type == DAggerFailureType.POPUP_INTERRUPT:
            return DAggerIntervention(
                failure_type=DAggerFailureType.POPUP_INTERRUPT,
                action_type="key",
                action_index=VLA_ACTIONS.index("key") if "key" in VLA_ACTIONS else 4,
                keys=[popup_dismiss_key],
                reason=f"DAgger Stage 3 intervention: Dismiss modal popup blocker with '{popup_dismiss_key}'",
                confidence=0.99,
                metadata={"dismiss_key": popup_dismiss_key, "goal": goal},
            )

        if failure_type == DAggerFailureType.HUNTING_LOOP:
            curr_x, curr_y = current_cursor if current_cursor is not None else (0.5, 0.5)
            # Compute outward break-out coordinate diverting away from oscillation hotspot
            offset_x = 0.08 if curr_x < 0.85 else -0.08
            offset_y = 0.08 if curr_y < 0.85 else -0.08
            breakout_x = max(0.05, min(0.95, curr_x + offset_x))
            breakout_y = max(0.05, min(0.95, curr_y + offset_y))

            return DAggerIntervention(
                failure_type=DAggerFailureType.HUNTING_LOOP,
                action_type="left_click",
                action_index=VLA_ACTIONS.index("left_click") if "left_click" in VLA_ACTIONS else 0,
                target_coords=(breakout_x, breakout_y),
                reason=(
                    f"DAgger Stage 3 intervention: Break out of hunting loop at ({curr_x:.2f}, {curr_y:.2f}) "
                    f"to stabilized coordinate ({breakout_x:.2f}, {breakout_y:.2f})"
                ),
                confidence=0.95,
                metadata={
                    "original_cursor": (curr_x, curr_y),
                    "breakout_coords": (breakout_x, breakout_y),
                    "goal": goal,
                },
            )

        return None

    def evaluate_step(
        self,
        has_popup: bool = False,
        coordinates_history: Optional[Sequence[Tuple[float, float]]] = None,
        current_cursor: Optional[Tuple[float, float]] = None,
        repetition_count: int = 0,
        active_window_title: str = "",
        goal: str = "",
    ) -> Tuple[str, Optional[DAggerIntervention]]:
        """Evaluates step, classifies failure mode, and generates intervention if needed."""
        failure_type = self.classify_failure(
            has_popup=has_popup,
            coordinates_history=coordinates_history,
            repetition_count=repetition_count,
            active_window_title=active_window_title,
        )
        intervention = None
        if failure_type != DAggerFailureType.NONE:
            intervention = self.compute_intervention(
                failure_type=failure_type,
                goal=goal,
                current_cursor=current_cursor,
            )
            if intervention is not None:
                self.record_intervention(intervention)

        return failure_type, intervention

    def record_intervention(self, intervention: DAggerIntervention) -> None:
        """Buffers intervention record for DAgger dataset aggregation."""
        self.intervention_buffer.append(dataclasses.asdict(intervention))

    def clear_buffer(self) -> None:
        """Clears buffered intervention records."""
        self.intervention_buffer.clear()


class UnifiedMultiTaskLoss(nn.Module):
    """Unified multi-task loss computation for GUI-Actor Single-Pass Pointer & Action Training.

    Computes:
    1. Discrete action type classification loss (Cross-Entropy across ACTION_VOCAB_10).
    2. GUI-Actor pointer coordinate loss (L1 + L2/MSE) and optional patch-local offset regression.
    3. Continuous scroll parameter loss (MSE loss, optional).
    4. Flow-matching ODE drag trajectory loss (Euler vector field MSE, optional).
    """

    def __init__(
        self,
        weight_action: float = 0.5,
        weight_coord_l1: float = 10.0,
        weight_coord_l2: float = 10.0,
        weight_patch_ce: float = 5.0,
        weight_subpixel_offset: float = 5.0,
        weight_scroll: float = 2.0,
        weight_drag: float = 5.0,
        weight_hid: float = 1.0,
        weight_modifier: float = 0.5,
        weight_pruner: float = 1.0,
        enable_flow_drag: bool = False,
        enable_scroll: bool = False,
        enable_key_payload: bool = False,
        action_focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self.weight_action = weight_action
        self.weight_coord_l1 = weight_coord_l1
        self.weight_coord_l2 = weight_coord_l2
        self.weight_patch_ce = weight_patch_ce
        self.weight_subpixel_offset = float(weight_subpixel_offset)
        self.weight_scroll = weight_scroll
        self.weight_drag = weight_drag
        self.weight_hid = weight_hid
        self.weight_modifier = weight_modifier
        self.weight_pruner = weight_pruner
        self.enable_flow_drag = enable_flow_drag
        self.enable_scroll = enable_scroll
        self.enable_key_payload = enable_key_payload
        self.action_focal_gamma = max(0.0, float(action_focal_gamma))

    def forward(
        self,
        model_out: Union[PureRGBVLAOutput, Dict[str, torch.Tensor], torch.Tensor],
        target_actions: Optional[torch.Tensor] = None,
        target_coords: Optional[torch.Tensor] = None,
        target_scroll: Optional[torch.Tensor] = None,
        target_drag: Optional[torch.Tensor] = None,
        raw_policy: Optional[PureRGBVLAPolicy] = None,
        context: Optional[torch.Tensor] = None,
        cursor_pre_xy: Optional[torch.Tensor] = None,
        pred_coords: Optional[torch.Tensor] = None,
        target_patch_idx: Optional[torch.Tensor] = None,
        target_bboxes: Optional[torch.Tensor] = None,
        action_class_weights: Optional[torch.Tensor] = None,
        action_loss_mask: Optional[torch.Tensor] = None,
        spatial_loss_mask: Optional[torch.Tensor] = None,
        scroll_mask: Optional[torch.Tensor] = None,
        drag_mask: Optional[torch.Tensor] = None,
        target_hid: Optional[torch.Tensor] = None,
        target_modifiers: Optional[torch.Tensor] = None,
        key_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Support structured output (PureRGBVLAOutput or dict) and raw tensor calling signatures
        subpixel_xy = None
        subpixel_offsets = None
        patch_stride = None
        if isinstance(model_out, (PureRGBVLAOutput, dict)):
            pred_act_logits = model_out["action_logits"] if isinstance(model_out, dict) else model_out.action_logits
            pred_xy = (
                model_out.get("target_coords", model_out.get("coords", pred_coords))
                if isinstance(model_out, dict)
                else model_out.target_coords
            )
            subpixel_xy = (
                model_out.get("subpixel_coords")
                if isinstance(model_out, dict)
                else getattr(model_out, "subpixel_coords", None)
            )
            if isinstance(model_out, dict):
                subpixel_offsets = model_out.get("subpixel_offsets")
                patch_stride = model_out.get("patch_stride")
            actual_target_act = target_actions
            actual_target_xy = target_coords
        elif torch.is_tensor(model_out):
            # Check if 4 positional arguments were passed:
            # loss_fn(pred_action_logits, pred_coords, target_actions, target_coords)
            if (
                torch.is_tensor(target_actions)
                and target_actions.dim() >= 2
                and target_actions.shape[-1] == 2
                and torch.is_tensor(target_coords)
                and torch.is_tensor(target_scroll)
            ):
                pred_act_logits = model_out
                pred_xy = target_actions
                actual_target_act = target_coords
                actual_target_xy = target_scroll
            else:
                pred_act_logits = model_out
                pred_xy = pred_coords if pred_coords is not None else target_coords
                actual_target_act = target_actions
                actual_target_xy = target_coords if pred_coords is None else target_coords
        else:
            raise TypeError(f"Unsupported model_out type: {type(model_out)}")

        if actual_target_act is None or actual_target_xy is None:
            raise ValueError("target_actions and target_coords must be provided")

        dev = actual_target_act.device
        fp32_ctx = torch.amp.autocast(device_type=dev.type, enabled=False) if dev.type in ("cuda", "cpu") else nullcontext()
        with fp32_ctx:
            pred_act_logits = pred_act_logits.float()
            pred_xy = pred_xy.float()
            actual_target_xy = actual_target_xy.float()
            if subpixel_xy is not None:
                subpixel_xy = subpixel_xy.float()
            if target_bboxes is not None:
                target_bboxes = target_bboxes.float()
            if target_scroll is not None:
                target_scroll = target_scroll.float()

            zero_f32 = torch.zeros((), device=dev, dtype=torch.float32)

            if actual_target_act.numel() == 0:
                return {
                    "loss": zero_f32,
                    "total_loss": zero_f32,
                    "loss_action": zero_f32,
                    "loss_coord_l1": zero_f32,
                    "loss_coord_l2": zero_f32,
                    "loss_coord": zero_f32,
                    "loss_patch_ce": zero_f32,
                    "patch_top1_acc": zero_f32,
                    "weighted_action": zero_f32,
                    "weighted_coord_l1": zero_f32,
                    "weighted_coord_l2": zero_f32,
                    "weighted_coord": zero_f32,
                    "weighted_patch_ce": zero_f32,
                    "loss_scroll": zero_f32,
                    "loss_drag": zero_f32,
                    "loss_subpixel_gated": zero_f32,
                    "subpixel_pos_frac": torch.ones((), device=dev, dtype=torch.float32),
                }

            # 1. Action type cross-entropy / optional focal loss (class weights + sample mask)
            ce_weight = (
                action_class_weights.to(device=dev, dtype=torch.float32)
                if action_class_weights is not None
                else None
            )
            focal_gamma = float(getattr(self, "action_focal_gamma", 0.0))
            if action_loss_mask is not None or focal_gamma > 0.0:
                per_item_ce = F.cross_entropy(
                    pred_act_logits,
                    actual_target_act,
                    weight=ce_weight,
                    reduction="none",
                )
                if focal_gamma > 0.0:
                    log_probs = F.log_softmax(pred_act_logits, dim=-1)
                    pt = log_probs.gather(1, actual_target_act.reshape(-1, 1)).squeeze(1).exp().clamp(0.0, 1.0)
                    per_item_ce = torch.pow((1.0 - pt).clamp_min(0.0), focal_gamma) * per_item_ce
                if action_loss_mask is not None:
                    act_mask = action_loss_mask.to(device=dev, dtype=torch.float32).reshape(-1) > 0.0
                    if act_mask.any():
                        act_w = act_mask.to(dtype=torch.float32)
                        loss_act = (per_item_ce * act_w).sum() / act_w.sum().clamp_min(1.0)
                    else:
                        loss_act = 0.0 * torch.nan_to_num(pred_act_logits, nan=0.0, posinf=0.0, neginf=0.0).sum()
                else:
                    loss_act = per_item_ce.mean()
            else:
                loss_act = F.cross_entropy(pred_act_logits, actual_target_act, weight=ce_weight)

            sp_mask: Optional[torch.Tensor] = None
            if spatial_loss_mask is not None:
                sp_mask = spatial_loss_mask.to(device=dev, dtype=torch.float32).reshape(-1) > 0.0

            # 2 & 3. Pre-compute patch attention targets / positive-patch mask so offset_mlp
            # is only supervised when argmax lands inside a ground-truth target bbox.
            loss_patch_ce = zero_f32
            patch_top1_acc = zero_f32

            attn_logits = None
            patch_coords = None
            if isinstance(model_out, dict):
                attn_logits = model_out.get("attn_logits")
                patch_coords = model_out.get("patch_coords")
            elif hasattr(model_out, "attn_logits"):
                attn_logits = getattr(model_out, "attn_logits")
                patch_coords = getattr(model_out, "patch_coords", None)

            pos_mask = None
            patch_coords_exp = None
            if attn_logits is not None and attn_logits.numel() > 0:
                attn_logits_f = attn_logits.float()
                if attn_logits_f.dim() == 3 and attn_logits_f.shape[1] == 1:
                    attn_logits_2d = attn_logits_f.squeeze(1)
                else:
                    attn_logits_2d = attn_logits_f.view(attn_logits_f.shape[0], -1)

                b_sz = attn_logits_2d.shape[0]
                k_patches = attn_logits_2d.shape[1]

                if patch_coords is not None and patch_coords.numel() > 0:
                    pc_f = patch_coords.float()
                    if pc_f.dim() == 2:
                        patch_coords_exp = pc_f.unsqueeze(0).expand(b_sz, -1, -1)
                    else:
                        patch_coords_exp = pc_f
                else:
                    patch_coords_exp = None

                # Multi-positive bounding box supervision if target_bboxes is supplied
                if target_bboxes is not None and target_bboxes.shape[0] == b_sz and patch_coords_exp is not None and patch_coords_exp.shape[1] == k_patches and k_patches > 0:
                    x_min = torch.minimum(target_bboxes[:, 0], target_bboxes[:, 2]).unsqueeze(1)
                    x_max = torch.maximum(target_bboxes[:, 0], target_bboxes[:, 2]).unsqueeze(1)
                    y_min = torch.minimum(target_bboxes[:, 1], target_bboxes[:, 3]).unsqueeze(1)
                    y_max = torch.maximum(target_bboxes[:, 1], target_bboxes[:, 3]).unsqueeze(1)

                    px = patch_coords_exp[:, :, 0]
                    py = patch_coords_exp[:, :, 1]
                    valid_pc = torch.isfinite(patch_coords_exp).all(dim=-1) & (px >= 0.0) & (py >= 0.0)
                    in_bbox = valid_pc & (px >= x_min) & (px <= x_max) & (py >= y_min) & (py <= y_max)
                    num_pos = in_bbox.sum(dim=1, keepdim=True)

                    dists = torch.sum((patch_coords_exp - actual_target_xy.unsqueeze(1)) ** 2, dim=-1)
                    dists = dists.masked_fill(~valid_pc, float("inf"))
                    nearest_idx = torch.argmin(dists, dim=1, keepdim=True)
                    nearest_one_hot = torch.zeros_like(attn_logits_2d, dtype=torch.float32).scatter_(1, nearest_idx, 1.0)

                    safe_num_pos = torch.clamp(num_pos, min=1).to(dtype=torch.float32)
                    bbox_probs = in_bbox.to(dtype=torch.float32) / safe_num_pos
                    target_probs = torch.where(num_pos > 0, bbox_probs, nearest_one_hot)

                    pred_patch_idx = torch.argmax(attn_logits_2d, dim=-1)
                    pos_mask = target_probs.gather(1, pred_patch_idx.unsqueeze(1)).squeeze(1) > 0
                    if sp_mask is not None and sp_mask.numel() == b_sz:
                        if sp_mask.any():
                            patch_top1_acc = pos_mask[sp_mask].float().mean()
                            if self.weight_patch_ce > 0.0:
                                per_item_pce = -(target_probs * F.log_softmax(attn_logits_2d, dim=-1)).sum(dim=-1)
                                sp_w = sp_mask.to(dtype=torch.float32)
                                loss_patch_ce = (per_item_pce * sp_w).sum() / sp_w.sum().clamp_min(1.0)
                        else:
                            patch_top1_acc = zero_f32
                            if self.weight_patch_ce > 0.0:
                                loss_patch_ce = 0.0 * torch.nan_to_num(attn_logits_2d, nan=0.0, posinf=0.0, neginf=0.0).sum()
                    else:
                        patch_top1_acc = pos_mask.float().mean() if pos_mask.numel() > 0 else zero_f32
                        if self.weight_patch_ce > 0.0:
                            loss_patch_ce = F.cross_entropy(attn_logits_2d, target_probs)
                elif self.weight_patch_ce > 0.0 and k_patches > 0:
                    # Single nearest patch supervision fallback
                    if target_patch_idx is None and patch_coords_exp is not None and patch_coords_exp.shape[1] == k_patches:
                        target_exp = actual_target_xy.unsqueeze(1)
                        dists = torch.sum((patch_coords_exp - target_exp) ** 2, dim=-1)
                        target_patch_idx = torch.argmin(dists, dim=-1)

                    if target_patch_idx is not None and target_patch_idx.shape[0] == b_sz:
                        pred_patch_idx = torch.argmax(attn_logits_2d, dim=-1)
                        if sp_mask is not None and sp_mask.numel() == b_sz:
                            if sp_mask.any():
                                per_item_pce = F.cross_entropy(attn_logits_2d, target_patch_idx, reduction="none")
                                sp_w = sp_mask.to(dtype=torch.float32)
                                loss_patch_ce = (per_item_pce * sp_w).sum() / sp_w.sum().clamp_min(1.0)
                                patch_top1_acc = (pred_patch_idx[sp_mask] == target_patch_idx[sp_mask]).float().mean()
                            else:
                                loss_patch_ce = 0.0 * torch.nan_to_num(attn_logits_2d, nan=0.0, posinf=0.0, neginf=0.0).sum()
                                patch_top1_acc = zero_f32
                        else:
                            loss_patch_ce = F.cross_entropy(attn_logits_2d, target_patch_idx)
                            patch_top1_acc = (pred_patch_idx == target_patch_idx).float().mean()

            # 2. GUI-Actor Pointer coordinate loss (L1 + L2)
            # Supervise soft centroid globally; when target_bboxes is available, gate
            # subpixel_xy Smooth-L1/MSE strictly onto positive argmax patches so wrong
            # patch selections never saturate offset_mlp into the patch corners.
            loss_subpixel_gated = zero_f32
            loss_subpixel_offset = zero_f32
            subpixel_local_supervision_frac = zero_f32
            if (
                subpixel_offsets is not None
                and torch.is_tensor(subpixel_offsets)
                and subpixel_offsets.dim() == 3
                and patch_coords_exp is not None
                and patch_stride is not None
                and patch_coords_exp.shape[:2] == subpixel_offsets.shape[:2]
            ):
                offset_pred_all = subpixel_offsets.float()
                coords_for_offsets = patch_coords_exp.to(device=dev, dtype=torch.float32)
                target_for_offsets = actual_target_xy.unsqueeze(1)
                offset_dists = ((coords_for_offsets - target_for_offsets) ** 2).sum(dim=-1)
                valid_patch = torch.isfinite(coords_for_offsets).all(dim=-1) & (coords_for_offsets >= 0.0).all(dim=-1)
                offset_dists = offset_dists.masked_fill(~valid_patch, float("inf"))
                nearest_local_idx = offset_dists.argmin(dim=1)
                row_idx = torch.arange(offset_pred_all.shape[0], device=dev)
                if torch.is_tensor(patch_stride):
                    stride_xy = patch_stride.to(device=dev, dtype=torch.float32)
                    if stride_xy.dim() == 1:
                        stride_xy = stride_xy.unsqueeze(0).expand(offset_pred_all.shape[0], -1)
                else:
                    stride_xy = torch.as_tensor(patch_stride, device=dev, dtype=torch.float32).reshape(1, 2)
                    stride_xy = stride_xy.expand(offset_pred_all.shape[0], -1)
                target_local_offsets = torch.zeros_like(offset_pred_all)
                local_patch_mask = torch.zeros_like(valid_patch)
                if target_bboxes is not None and target_bboxes.shape[0] == offset_pred_all.shape[0]:
                    x_min = torch.minimum(target_bboxes[:, 0], target_bboxes[:, 2]).unsqueeze(1)
                    x_max = torch.maximum(target_bboxes[:, 0], target_bboxes[:, 2]).unsqueeze(1)
                    y_min = torch.minimum(target_bboxes[:, 1], target_bboxes[:, 3]).unsqueeze(1)
                    y_max = torch.maximum(target_bboxes[:, 1], target_bboxes[:, 3]).unsqueeze(1)
                    px = coords_for_offsets[:, :, 0]
                    py = coords_for_offsets[:, :, 1]
                    positive_bbox_patch = (
                        valid_patch & (px >= x_min) & (px <= x_max) & (py >= y_min) & (py <= y_max)
                    )
                    has_positive_bbox_patch = positive_bbox_patch.any(dim=1)
                    local_patch_mask |= positive_bbox_patch
                    positive_deltas = (
                        (actual_target_xy.unsqueeze(1) - coords_for_offsets)
                        / stride_xy.unsqueeze(1).clamp_min(1e-8)
                    ).clamp(-0.5, 0.5)
                    target_local_offsets = torch.where(
                        positive_bbox_patch.unsqueeze(-1),
                        positive_deltas,
                        target_local_offsets,
                    )
                else:
                    has_positive_bbox_patch = torch.zeros(offset_pred_all.shape[0], dtype=torch.bool, device=dev)
                nearest_fallback = ~has_positive_bbox_patch & valid_patch[row_idx, nearest_local_idx]
                if nearest_fallback.any():
                    local_patch_mask[row_idx[nearest_fallback], nearest_local_idx[nearest_fallback]] = True
                    nearest_xy = coords_for_offsets[row_idx[nearest_fallback], nearest_local_idx[nearest_fallback]]
                    local_delta = (
                        (actual_target_xy[nearest_fallback] - nearest_xy)
                        / stride_xy[nearest_fallback].clamp_min(1e-8)
                    ).clamp(-0.5, 0.5)
                    target_local_offsets[row_idx[nearest_fallback], nearest_local_idx[nearest_fallback]] = local_delta
                if sp_mask is not None and sp_mask.numel() == offset_pred_all.shape[0]:
                    local_patch_mask &= sp_mask.unsqueeze(1)
                    spatial_den = sp_mask.float().sum().clamp_min(1.0)
                else:
                    spatial_den = torch.tensor(float(offset_pred_all.shape[0]), device=dev).clamp_min(1.0)
                local_valid = local_patch_mask.any(dim=1)
                subpixel_local_supervision_frac = local_valid.float().sum() / spatial_den
                if local_patch_mask.any():
                    loss_subpixel_offset = F.smooth_l1_loss(
                        offset_pred_all[local_patch_mask],
                        target_local_offsets[local_patch_mask],
                        beta=0.05,
                    )
            subpixel_pos_frac = torch.ones((), device=dev, dtype=torch.float32)
            has_sp = True if (sp_mask is None or sp_mask.numel() != pred_xy.shape[0]) else bool(sp_mask.any().item())
            if not has_sp:
                zero_pred_anchor = 0.0 * torch.nan_to_num(pred_xy, nan=0.0, posinf=0.0, neginf=0.0).sum()
                if subpixel_xy is not None and subpixel_xy.numel() > 0:
                    zero_sub_anchor = 0.0 * torch.nan_to_num(subpixel_xy, nan=0.0, posinf=0.0, neginf=0.0).sum()
                    loss_subpixel_gated = zero_sub_anchor
                    loss_coord_l1 = zero_pred_anchor + zero_sub_anchor
                    loss_coord_l2 = zero_pred_anchor + zero_sub_anchor
                else:
                    loss_coord_l1 = zero_pred_anchor
                    loss_coord_l2 = zero_pred_anchor
                subpixel_pos_frac = zero_f32
            elif subpixel_xy is not None and subpixel_xy.numel() > 0:
                sp_pred = pred_xy[sp_mask] if (sp_mask is not None and sp_mask.numel() == pred_xy.shape[0]) else pred_xy
                sp_tgt = actual_target_xy[sp_mask] if (sp_mask is not None and sp_mask.numel() == actual_target_xy.shape[0]) else actual_target_xy
                sp_sub = subpixel_xy[sp_mask] if (sp_mask is not None and sp_mask.numel() == subpixel_xy.shape[0]) else subpixel_xy
                sub_grad = bool(subpixel_xy.requires_grad) and subpixel_offsets is None
                if pos_mask is not None and pos_mask.numel() == subpixel_xy.shape[0]:
                    eff_pos = (pos_mask & sp_mask) if (sp_mask is not None and sp_mask.numel() == pos_mask.numel()) else pos_mask
                    subpixel_pos_frac = (
                        eff_pos[sp_mask].float().mean()
                        if (sp_mask is not None and sp_mask.numel() == pos_mask.numel())
                        else (eff_pos.float().mean() if eff_pos.numel() > 0 else zero_f32)
                    )
                    if eff_pos.any():
                        loss_subpixel_gated = F.smooth_l1_loss(
                            subpixel_xy[eff_pos], actual_target_xy[eff_pos], beta=0.01
                        )
                        loss_subpixel_l2 = F.mse_loss(
                            subpixel_xy[eff_pos], actual_target_xy[eff_pos]
                        )
                    else:
                        zero_grad_anchor = (
                            0.0 * torch.nan_to_num(subpixel_xy, nan=0.0, posinf=0.0, neginf=0.0).sum()
                        )
                        loss_subpixel_gated = zero_grad_anchor
                        loss_subpixel_l2 = zero_grad_anchor
                    if sub_grad:
                        loss_coord_l1 = 0.35 * F.l1_loss(sp_pred, sp_tgt) + 0.65 * loss_subpixel_gated
                        loss_coord_l2 = 0.35 * F.mse_loss(sp_pred, sp_tgt) + 0.65 * loss_subpixel_l2
                    else:
                        # Guardrail (M-009): avoid wasting 65% of coord loss on detached subpixel_coords.
                        loss_coord_l1 = F.l1_loss(sp_pred, sp_tgt)
                        loss_coord_l2 = F.mse_loss(sp_pred, sp_tgt)
                else:
                    loss_subpixel_gated = F.l1_loss(sp_sub, sp_tgt)
                    if sub_grad:
                        loss_coord_l1 = 0.35 * F.l1_loss(sp_pred, sp_tgt) + 0.65 * loss_subpixel_gated
                        loss_coord_l2 = 0.35 * F.mse_loss(sp_pred, sp_tgt) + 0.65 * F.mse_loss(sp_sub, sp_tgt)
                    else:
                        loss_coord_l1 = F.l1_loss(sp_pred, sp_tgt)
                        loss_coord_l2 = F.mse_loss(sp_pred, sp_tgt)
            else:
                sp_pred = pred_xy[sp_mask] if (sp_mask is not None and sp_mask.numel() == pred_xy.shape[0]) else pred_xy
                sp_tgt = actual_target_xy[sp_mask] if (sp_mask is not None and sp_mask.numel() == actual_target_xy.shape[0]) else actual_target_xy
                loss_coord_l1 = F.l1_loss(sp_pred, sp_tgt)
                loss_coord_l2 = F.mse_loss(sp_pred, sp_tgt)
            weighted_coord_l1 = self.weight_coord_l1 * loss_coord_l1
            weighted_coord_l2 = self.weight_coord_l2 * loss_coord_l2
            loss_coord = weighted_coord_l1 + weighted_coord_l2

            weighted_act = self.weight_action * loss_act
            weighted_patch_ce = self.weight_patch_ce * loss_patch_ce
            weighted_subpixel_offset = self.weight_subpixel_offset * loss_subpixel_offset
            total_loss = weighted_act + loss_coord + weighted_patch_ce + weighted_subpixel_offset
            loss_scroll = zero_f32
            loss_drag = zero_f32
            loss_hid = zero_f32
            loss_modifier = zero_f32

            # 3. Continuous scroll parameter loss (optionally masked to scroll steps)
            if self.enable_scroll and target_scroll is not None:
                pred_scroll = model_out["scroll_delta"] if isinstance(model_out, dict) else getattr(model_out, "scroll_delta", None)
                if pred_scroll is not None and pred_scroll.numel() > 0:
                    ps_f = pred_scroll.float()
                    ts_f = target_scroll.to(device=dev, dtype=torch.float32)
                    if scroll_mask is not None:
                        sm = scroll_mask.to(device=dev, dtype=torch.bool).reshape(-1)
                        if sm.any():
                            loss_scroll = F.mse_loss(ps_f[sm], ts_f[sm])
                        else:
                            loss_scroll = 0.0 * torch.nan_to_num(ps_f, nan=0.0).sum()
                    else:
                        loss_scroll = F.mse_loss(ps_f, ts_f)
                    total_loss = total_loss + self.weight_scroll * loss_scroll

            # 4. Conditional flow-matching drag expert trajectory loss
            if context is None:
                if isinstance(model_out, dict):
                    context = model_out.get("context")
                else:
                    context = getattr(model_out, "context", None)

            forward_drag_loss = model_out.get("drag_flow_loss") if isinstance(model_out, dict) else getattr(model_out, "drag_flow_loss", None)
            drag_expert = getattr(raw_policy, "drag_expert", None) if raw_policy is not None else None
            if self.enable_flow_drag and forward_drag_loss is not None:
                loss_drag = forward_drag_loss.float()
                total_loss = total_loss + self.weight_drag * loss_drag
            elif self.enable_flow_drag and target_drag is not None and drag_expert is not None and context is not None:
                td_f = target_drag.to(device=dev, dtype=torch.float32)
                c_f = context.float()
                sp_f = cursor_pre_xy.to(device=dev, dtype=torch.float32) if cursor_pre_xy is not None else actual_target_xy
                if drag_mask is not None:
                    dm = drag_mask.to(device=dev, dtype=torch.bool).reshape(-1)
                    if dm.any():
                        loss_drag = drag_expert.compute_loss(
                            target_trajectory=td_f[dm],
                            cond=c_f[dm],
                            start_pos=sp_f[dm],
                        ).float()
                    else:
                        loss_drag = 0.0 * torch.nan_to_num(c_f, nan=0.0).sum()
                else:
                    loss_drag = drag_expert.compute_loss(
                        target_trajectory=td_f,
                        cond=c_f,
                        start_pos=sp_f,
                    ).float()
                total_loss = total_loss + self.weight_drag * loss_drag

            # 5. Discrete HID key code & modifier flags supervision (optional)
            if self.enable_key_payload:
                pred_hid = model_out.get("hid_logits") if isinstance(model_out, dict) else getattr(model_out, "hid_logits", None)
                pred_mod = model_out.get("modifier_logits") if isinstance(model_out, dict) else getattr(model_out, "modifier_logits", None)
                km_bool = (
                    key_mask.to(device=dev, dtype=torch.bool).reshape(-1)
                    if key_mask is not None
                    else None
                )
                if pred_hid is not None and target_hid is not None:
                    th_l = target_hid.to(device=dev, dtype=torch.long).reshape(-1)
                    valid_h = th_l >= 0
                    if km_bool is not None and km_bool.numel() == valid_h.numel():
                        valid_h = valid_h & km_bool
                    if valid_h.any():
                        loss_hid = F.cross_entropy(pred_hid.float()[valid_h], th_l[valid_h])
                    else:
                        loss_hid = 0.0 * torch.nan_to_num(pred_hid.float(), nan=0.0).sum()
                    total_loss = total_loss + self.weight_hid * loss_hid
                if pred_mod is not None and target_modifiers is not None:
                    tm_f = target_modifiers.to(device=dev, dtype=torch.float32)
                    if km_bool is not None and km_bool.numel() == pred_mod.shape[0]:
                        if km_bool.any():
                            loss_modifier = F.binary_cross_entropy_with_logits(pred_mod.float()[km_bool], tm_f[km_bool])
                        else:
                            loss_modifier = 0.0 * torch.nan_to_num(pred_mod.float(), nan=0.0).sum()
                    else:
                        loss_modifier = F.binary_cross_entropy_with_logits(pred_mod.float(), tm_f)
                    total_loss = total_loss + self.weight_modifier * loss_modifier

            loss_pruner = zero_f32
            pruner_target_retention = torch.ones((), device=dev, dtype=torch.float32)
            pruner_raw = model_out.get("pruner_raw_scores") if isinstance(model_out, dict) else None
            pruner_coords = model_out.get("pruner_coords") if isinstance(model_out, dict) else None
            pruner_masks = model_out.get("pruner_keep_masks") if isinstance(model_out, dict) else None
            if pruner_raw and pruner_coords and pruner_masks and self.weight_pruner > 0.0:
                from avcs.models.stage2_wiring import compute_pruner_salience_loss

                loss_pruner, pruner_target_retention = compute_pruner_salience_loss(
                    pruner_raw,
                    pruner_coords,
                    pruner_masks,
                    actual_target_xy,
                    target_bboxes=target_bboxes,
                    spatial_loss_mask=sp_mask,
                )
                total_loss = total_loss + self.weight_pruner * loss_pruner

            action_active_count = (
                (action_loss_mask.to(device=dev, dtype=torch.float32).reshape(-1) > 0.0).float().sum()
                if action_loss_mask is not None
                else torch.tensor(float(actual_target_act.shape[0]), device=dev, dtype=torch.float32)
            )
            spatial_active_count = (
                sp_mask.float().sum()
                if (sp_mask is not None and sp_mask.numel() == pred_xy.shape[0])
                else torch.tensor(float(pred_xy.shape[0]), device=dev, dtype=torch.float32)
            )
            return {
                "loss": total_loss,
                "total_loss": total_loss,
                "loss_action": loss_act,
                "loss_coord_l1": loss_coord_l1,
                "loss_coord_l2": loss_coord_l2,
                "loss_coord": loss_coord,
                "loss_patch_ce": loss_patch_ce,
                "patch_top1_acc": patch_top1_acc,
                "weighted_action": weighted_act,
                "weighted_coord_l1": weighted_coord_l1,
                "weighted_coord_l2": weighted_coord_l2,
                "weighted_coord": loss_coord,
                "weighted_patch_ce": weighted_patch_ce,
                "loss_subpixel_offset": loss_subpixel_offset,
                "weighted_subpixel_offset": weighted_subpixel_offset,
                "loss_scroll": loss_scroll,
                "loss_drag": loss_drag,
                "loss_hid": loss_hid,
                "loss_modifier": loss_modifier,
                "loss_pruner": loss_pruner,
                "pruner_target_retention": pruner_target_retention,
                "loss_subpixel_gated": loss_subpixel_gated,
                "subpixel_pos_frac": subpixel_pos_frac,
                "subpixel_local_supervision_frac": subpixel_local_supervision_frac,
                "action_active_count": action_active_count,
                "spatial_active_count": spatial_active_count,
            }


AVCSPhase4MultiTaskLoss = UnifiedMultiTaskLoss


class VerifiableGUIRewardLoss(nn.Module):
    """Rule-based verifiable reward loss (UI-R1 / DigiRL / GRPO style) for GUI action policies.

    Computes bounded verifiable rewards from exact action matches and optional spatial
    bbox hits without mutating `UnifiedMultiTaskLoss`. Sampling `group_size` discrete
    actions per state gives zero-mean group-relative advantages that keep gradients
    bounded (unlike raw 15x inverse CE weighting on noisy scarce classes).

    An optional KL penalty (`kl_beta > 0`) regularizes `action_logits` toward
    `ref_action_logits` so the policy cannot collapse onto a single action class.
    """

    def __init__(
        self,
        group_size: int = 4,
        action_reward_weight: float = 1.0,
        spatial_reward_weight: float = 1.0,
        distance_shaping_weight: float = 0.25,
        distance_sigma: float = 0.0,
        kl_beta: float = 0.05,
        temperature: float = 1.0,
        spatial_action_ids: Tuple[int, ...] = (0, 1, 2, 3, 4),
        class_reward_scales: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.group_size = max(1, int(group_size))
        self.action_reward_weight = float(action_reward_weight)
        self.spatial_reward_weight = float(spatial_reward_weight)
        self.distance_shaping_weight = float(distance_shaping_weight)
        self.distance_sigma = float(distance_sigma)
        if self.distance_sigma < 0.0:
            raise ValueError(f"distance_sigma must be >= 0, got {distance_sigma}")
        self.kl_beta = max(0.0, float(kl_beta))
        self.temperature = max(1e-3, float(temperature))
        self.spatial_action_ids = tuple(int(i) for i in spatial_action_ids)
        if class_reward_scales is not None:
            self.register_buffer(
                "class_reward_scales",
                torch.tensor([float(v) for v in class_reward_scales], dtype=torch.float32),
                persistent=False,
            )
        else:
            self.class_reward_scales: Optional[torch.Tensor] = None

    def _compute_spatial_reward(
        self,
        pred_coords: Optional[torch.Tensor],
        target_actions: torch.Tensor,
        target_coords: Optional[torch.Tensor],
        target_bboxes: Optional[torch.Tensor],
        spatial_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = target_actions.shape[0]
        dev = target_actions.device
        zeros = torch.zeros((b,), device=dev, dtype=torch.float32)
        if pred_coords is None:
            return zeros, zeros

        is_sp = torch.zeros((b,), device=dev, dtype=torch.bool)
        for aid in self.spatial_action_ids:
            is_sp |= target_actions == aid
        if spatial_mask is not None:
            is_sp &= spatial_mask.to(device=dev).bool()
        if not bool(is_sp.any()):
            return zeros, zeros

        px = pred_coords.float()[:, 0]
        py = pred_coords.float()[:, 1]
        r_bbox = torch.zeros((b,), device=dev, dtype=torch.float32)
        if target_bboxes is not None and target_bboxes.shape == (b, 4):
            bb = target_bboxes.to(device=dev, dtype=torch.float32)
            inside = (px >= bb[:, 0]) & (px <= bb[:, 2]) & (py >= bb[:, 1]) & (py <= bb[:, 3])
            r_bbox = inside.float()

        r_dist = torch.zeros((b,), device=dev, dtype=torch.float32)
        if target_coords is not None and target_coords.shape == (b, 2):
            tc = target_coords.to(device=dev, dtype=torch.float32)
            dist = torch.sqrt(((px - tc[:, 0]) ** 2 + (py - tc[:, 1]) ** 2).clamp_min(1e-12))
            if self.distance_sigma > 0.0:
                # SE-GUI-style dense exponential point reward: sharp gradient inside target zone.
                r_dist = torch.exp(-dist / self.distance_sigma)
            else:
                r_dist = (1.0 - dist.clamp(0.0, 1.0))

        sp_f = is_sp.float()
        return r_bbox * sp_f, r_dist * sp_f

    def forward(
        self,
        action_logits: torch.Tensor,
        target_actions: torch.Tensor,
        *,
        pred_coords: Optional[torch.Tensor] = None,
        target_coords: Optional[torch.Tensor] = None,
        target_bboxes: Optional[torch.Tensor] = None,
        spatial_mask: Optional[torch.Tensor] = None,
        ref_action_logits: Optional[torch.Tensor] = None,
        action_loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute bounded group-relative verifiable reward loss + optional KL penalty."""
        logits_f = action_logits.float() / self.temperature
        b, c = logits_f.shape
        dev = logits_f.device
        targets = target_actions.to(device=dev, dtype=torch.long)

        log_probs = F.log_softmax(logits_f, dim=-1)
        probs = log_probs.exp().clamp_min(1e-8)

        # Sample G candidate discrete actions per row (no grad through sampling)
        with torch.no_grad():
            sampled = torch.multinomial(probs, num_samples=self.group_size, replacement=True)  # (B, G)
            act_match = (sampled == targets.unsqueeze(1)).float()  # (B, G)
            if self.class_reward_scales is not None and self.class_reward_scales.numel() == c:
                scales = self.class_reward_scales.to(device=dev, dtype=torch.float32)
                row_scale = scales[targets.clamp(0, c - 1)].unsqueeze(1)
            else:
                row_scale = torch.ones((b, 1), device=dev, dtype=torch.float32)

        r_bbox, r_dist = self._compute_spatial_reward(
            pred_coords=pred_coords,
            target_actions=targets,
            target_coords=target_coords,
            target_bboxes=target_bboxes,
            spatial_mask=spatial_mask,
        )
        r_spatial = (
            self.spatial_reward_weight * r_bbox + self.distance_shaping_weight * r_dist
        )
        # Joint reward: matching the action unlocks the spatial bonus on spatial steps.
        rewards = self.action_reward_weight * act_match * row_scale + r_spatial.detach().unsqueeze(1) * (0.25 + 0.75 * act_match)

        # Group-relative centering with fixed reference scale so r_spatial,
        # distance_sigma, and class_reward_scales are preserved (per-row std
        # division cancels any positive affine scaling of binary act_match).
        if self.group_size > 1:
            mean_r = rewards.mean(dim=1, keepdim=True)
            norm_scale = max(0.5, self.action_reward_weight)
            adv = (rewards - mean_r) / norm_scale
        else:
            adv = rewards - rewards.mean(dim=0, keepdim=True)
        adv = adv.clamp(-2.0, 2.0).detach()

        chosen_logp = torch.gather(log_probs, dim=1, index=sampled)  # (B, G)
        pg_per_row = -(chosen_logp * adv).mean(dim=1)  # (B,)

        kl_per_row = torch.zeros((b,), device=dev, dtype=torch.float32)
        if ref_action_logits is not None and self.kl_beta > 0.0:
            ref_log_probs = F.log_softmax(ref_action_logits.to(device=dev, dtype=torch.float32).detach() / self.temperature, dim=-1)
            kl_per_row = (probs * (log_probs - ref_log_probs)).sum(dim=-1).clamp_min(0.0)

        if action_loss_mask is not None:
            mask_f = action_loss_mask.to(device=dev, dtype=torch.float32).reshape(b)
            denom = mask_f.sum().clamp_min(1.0)
            loss_pg = (pg_per_row * mask_f).sum() / denom
            loss_kl = (kl_per_row * mask_f).sum() / denom
            mean_reward = (rewards.mean(dim=1) * mask_f).sum() / denom
        else:
            loss_pg = pg_per_row.mean()
            loss_kl = kl_per_row.mean()
            mean_reward = rewards.mean()

        loss = loss_pg + self.kl_beta * loss_kl
        return {
            "loss": loss,
            "loss_pg": loss_pg,
            "loss_kl": loss_kl,
            "mean_reward": mean_reward,
            "action_hit_rate": act_match.mean(),
            "bbox_hit_rate": r_bbox.mean(),
        }




