"""GUI-KV: Training-free Spatio-Temporal KV Cache Compressor for GUI VLAs.

Implements the core mechanism inspired by Salesforce AI Research's GUI-KV
(uniform per-layer budget motivated by uniformly high >0.99 GUI attention
sparsity, paired with spatial saliency guidance and temporal key redundancy
scoring across multi-frame desktop streams).

Properties:
- Training-free and plug-and-play (works with both transformers v4 DynamicCache
  ``.key_cache/.value_cache`` and v5 ``.layers[i].keys/.values``).
- Always protects designated non-visual tokens (system/instruction prompt,
  ``<ACTOR>`` token, attention sinks) and preserves exact sequence ordering.
- Fail-closed: never drops below ``min_visual_per_frame`` tokens and never
  mutates caller tensors in place.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GUIKVStats:
    """Measured compression accounting for one KV cache compression pass."""

    layers: int
    seq_len_before: int
    seq_len_after: int
    protected_tokens: int
    visual_tokens_before: int
    visual_tokens_after: int
    retention_ratio: float
    kv_bytes_before: int
    kv_bytes_after: int
    bytes_saved_pct: float


class GUIKVCompressor:
    """Uniform-budget spatio-temporal KV cache compressor for multi-frame GUI streams."""

    def __init__(
        self,
        *,
        keep_ratio: float = 0.45,
        spatial_weight: float = 0.65,
        temporal_weight: float = 0.35,
        min_visual_per_frame: int = 32,
        latest_frame_keep_ratio: float = 0.85,
        eps: float = 1e-6,
    ) -> None:
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        if not 0.0 < latest_frame_keep_ratio <= 1.0:
            raise ValueError("latest_frame_keep_ratio must be in (0, 1]")
        if spatial_weight < 0.0 or temporal_weight < 0.0:
            raise ValueError("weights must be non-negative")
        if spatial_weight + temporal_weight <= 0.0:
            raise ValueError("at least one of spatial_weight/temporal_weight must be positive")
        if min_visual_per_frame < 1:
            raise ValueError("min_visual_per_frame must be >= 1")

        self.keep_ratio = float(keep_ratio)
        self.spatial_weight = float(spatial_weight)
        self.temporal_weight = float(temporal_weight)
        self.min_visual_per_frame = int(min_visual_per_frame)
        self.latest_frame_keep_ratio = float(latest_frame_keep_ratio)
        self.eps = float(eps)

    @staticmethod
    def _extract_layers(kv_cache: Any) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], str]:
        if hasattr(kv_cache, "layers") and kv_cache.layers:
            layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for idx, layer in enumerate(kv_cache.layers):
                k = getattr(layer, "keys", None)
                v = getattr(layer, "values", None)
                if not (torch.is_tensor(k) and torch.is_tensor(v)):
                    raise ValueError(f"KV cache layer {idx} is uninitialized or non-tensor")
                if k.shape != v.shape:
                    raise ValueError(f"KV shape mismatch at layer {idx}: {tuple(k.shape)} vs {tuple(v.shape)}")
                layers.append((k, v))
            return layers, "v5_layers"
        if hasattr(kv_cache, "key_cache") and hasattr(kv_cache, "value_cache"):
            kc, vc = kv_cache.key_cache, kv_cache.value_cache
            if len(kc) != len(vc):
                raise ValueError(f"KV cache length mismatch: {len(kc)} keys vs {len(vc)} values")
            layers = []
            for idx, (k, v) in enumerate(zip(kc, vc)):
                if not (torch.is_tensor(k) and torch.is_tensor(v)) or k.shape != v.shape:
                    raise ValueError(f"Invalid KV pair at layer {idx}")
                layers.append((k, v))
            return layers, "v4_lists"
        if isinstance(kv_cache, (list, tuple)):
            layers = []
            for idx, entry in enumerate(kv_cache):
                if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                    raise ValueError(f"Invalid KV tuple at layer {idx}")
                k, v = entry[0], entry[1]
                if not (torch.is_tensor(k) and torch.is_tensor(v)) or k.shape != v.shape:
                    raise ValueError(f"Invalid KV tensors at layer {idx}")
                layers.append((k, v))
            return layers, "tuples"
        raise TypeError(f"Unsupported KV cache type: {type(kv_cache).__name__}")

    def _compute_layer_scores(
        self,
        keys: torch.Tensor,  # (B, H, T, D)
        visual_ranges: Sequence[Tuple[int, int]],
        hidden_norms: Optional[torch.Tensor] = None,  # (B, T) optional residual L2 norms
    ) -> List[torch.Tensor]:
        """Return per-frame importance scores shaped ``(len_frame,)`` for batch item 0."""
        seq_len = int(keys.shape[2])
        if hidden_norms is not None:
            if hidden_norms.ndim != 2 or hidden_norms.shape[0] < 1 or hidden_norms.shape[1] != seq_len:
                raise ValueError(
                    f"Expected hidden_norms shape (B, {seq_len}), got {tuple(hidden_norms.shape)}"
                )
            saliency_src = hidden_norms[0].detach()
        else:
            saliency_src = None

        # Slice only visual spans before FP32 cast; score cosine novelty per-head
        # (never average opposite-sign KV heads before normalization).
        cur_start, cur_end = visual_ranges[-1]
        cur_kh = F.normalize(keys[0, :, cur_start:cur_end, :].detach().float(), dim=-1, eps=self.eps)  # (H, Tc, D)
        cur_kh_t = cur_kh.transpose(1, 2)  # (H, D, Tc)

        # Complexity: O(H * T_past * T_cur * D), chunked over Tc to bound temp memory.
        frame_scores: List[torch.Tensor] = []
        n_frames = len(visual_ranges)
        for idx, (st, en) in enumerate(visual_ranges):
            if saliency_src is not None:
                sal = saliency_src[st:en].float()
            else:
                sal = keys[0, :, st:en, :].detach().float().norm(dim=-1).mean(dim=0)
            sal_min, sal_max = sal.min(), sal.max()
            sal_n = (sal - sal_min) / (sal_max - sal_min + self.eps)

            if idx == n_frames - 1:
                # Latest frame carries zero temporal redundancy penalty.
                nov_n = torch.ones_like(sal_n)
            else:
                past_kh = F.normalize(keys[0, :, st:en, :].detach().float(), dim=-1, eps=self.eps)  # (H, Tp, D)
                max_sim = torch.full((past_kh.shape[0], past_kh.shape[1]), -1.0, device=past_kh.device, dtype=past_kh.dtype)
                chunk = 256
                for c0 in range(0, cur_kh_t.shape[2], chunk):
                    sim = torch.bmm(past_kh, cur_kh_t[:, :, c0 : c0 + chunk])  # (H, Tp, chunk)
                    max_sim = torch.maximum(max_sim, sim.max(dim=2).values)
                nov = (1.0 - max_sim.mean(dim=0)).clamp(min=0.0)
                nov_min, nov_max = nov.min(), nov.max()
                nov_n = (nov - nov_min) / (nov_max - nov_min + self.eps)

            total = self.spatial_weight * sal_n + self.temporal_weight * nov_n
            frame_scores.append(total)
        return frame_scores

    def select_indices_for_layer(
        self,
        keys: torch.Tensor,
        visual_ranges: Sequence[Tuple[int, int]],
        hidden_norms: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Select sorted 1D token indices to keep for a single layer (uniform budget)."""
        if keys.ndim != 4 or keys.shape[0] != 1:
            raise ValueError(f"GUIKVCompressor expects keys shaped (1, H, T, D), got {tuple(keys.shape)}")
        seq_len = int(keys.shape[2])
        if not visual_ranges:
            return torch.arange(seq_len, device=keys.device, dtype=torch.long)

        # Validate & sort non-overlapping visual frame ranges.
        ranges = sorted((int(s), int(e)) for s, e in visual_ranges)
        prev_end = 0
        for s, e in ranges:
            if s < prev_end or e <= s or e > seq_len:
                raise ValueError(f"Invalid or overlapping visual range {(s, e)} for seq_len={seq_len}")
            prev_end = e

        keep_mask = torch.ones(seq_len, device=keys.device, dtype=torch.bool)
        for s, e in ranges:
            keep_mask[s:e] = False

        scores = self._compute_layer_scores(keys, ranges, hidden_norms=hidden_norms)
        n_frames = len(ranges)
        for idx, ((s, e), sc) in enumerate(zip(ranges, scores)):
            length = e - s
            ratio = self.latest_frame_keep_ratio if idx == n_frames - 1 else self.keep_ratio
            k = max(min(self.min_visual_per_frame, length), int(round(length * ratio)))
            k = min(k, length)
            if k >= length:
                keep_mask[s:e] = True
            else:
                topk_rel = torch.topk(sc, k=k, sorted=False).indices
                keep_mask[s + topk_rel] = True

        return torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)

    def compress_with_indices(
        self,
        kv_cache: Any,
        visual_ranges: Sequence[Tuple[int, int]],
        hidden_norms: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor], GUIKVStats]:
        """Compress a multi-frame KV cache and also return per-layer kept token indices."""
        layers, _ = self._extract_layers(kv_cache)
        if not layers:
            raise ValueError("KV cache contains zero layers")

        seq_len_before = int(layers[0][0].shape[2])
        vis_before = sum(int(e) - int(s) for s, e in visual_ranges)
        protected = seq_len_before - vis_before
        bytes_before = 0
        bytes_after = 0
        out_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        kept_indices: List[torch.Tensor] = []
        ref_kept_len = 0

        for i, (k, v) in enumerate(layers):
            hn = hidden_norms[i] if (hidden_norms is not None and i < len(hidden_norms)) else None
            idx = self.select_indices_for_layer(k, visual_ranges, hidden_norms=hn)
            k_new = k.index_select(2, idx).contiguous()
            v_new = v.index_select(2, idx).contiguous()
            out_layers.append((k_new, v_new))
            kept_indices.append(idx)
            bytes_before += k.numel() * k.element_size() + v.numel() * v.element_size()
            bytes_after += k_new.numel() * k_new.element_size() + v_new.numel() * v_new.element_size()
            if i == 0:
                ref_kept_len = int(idx.numel())

        vis_after = max(0, ref_kept_len - protected)
        stats = GUIKVStats(
            layers=len(layers),
            seq_len_before=seq_len_before,
            seq_len_after=ref_kept_len,
            protected_tokens=protected,
            visual_tokens_before=vis_before,
            visual_tokens_after=vis_after,
            retention_ratio=round(vis_after / max(1, vis_before), 4),
            kv_bytes_before=bytes_before,
            kv_bytes_after=bytes_after,
            bytes_saved_pct=round(100.0 * (1.0 - bytes_after / max(1, bytes_before)), 2),
        )
        return out_layers, kept_indices, stats

    def compress(
        self,
        kv_cache: Any,
        visual_ranges: Sequence[Tuple[int, int]],
        hidden_norms: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], GUIKVStats]:
        """Compress a multi-frame KV cache with uniform per-layer budget.

        Returns ``(compressed_layer_tuples, stats)`` without mutating inputs.
        """
        out_layers, _kept_indices, stats = self.compress_with_indices(
            kv_cache, visual_ranges, hidden_norms=hidden_norms
        )
        return out_layers, stats


__all__ = ["GUIKVCompressor", "GUIKVStats"]
