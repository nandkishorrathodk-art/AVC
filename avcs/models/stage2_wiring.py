"""Small contracts for opt-in Stage 2 sequence pruning and text bursts."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger("avcs.models.stage2_wiring")


@dataclass
class CompressedVisualSequence:
    input_ids: torch.Tensor
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    original_visual_tokens: list[int]
    kept_visual_tokens: list[int]


def compress_visual_sequence(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    image_token_id: int,
    keep_indices: Sequence[torch.Tensor],
    pad_token_id: int = 0,
) -> CompressedVisualSequence:
    """Remove pruned image tokens while preserving original multimodal RoPE positions.

    ``position_ids`` must be computed from the unpruned image grid first. Kept image
    embeddings stay in raster order, and text tokens retain their original RoPE ids.
    This makes the LM prefill sequence shorter without inventing a new image grid.
    """
    if input_ids.ndim != 2 or inputs_embeds.ndim != 3 or attention_mask.shape != input_ids.shape:
        raise ValueError("Expected input_ids/attention_mask [B,S] and inputs_embeds [B,S,D]")
    if inputs_embeds.shape[:2] != input_ids.shape:
        raise ValueError("inputs_embeds sequence dimensions must match input_ids")
    if position_ids.ndim != 3 or position_ids.shape[1:] != input_ids.shape:
        raise ValueError("position_ids must have shape [3,B,S] matching input_ids")
    if (
        attention_mask.device != input_ids.device
        or inputs_embeds.device != input_ids.device
        or position_ids.device != input_ids.device
    ):
        raise ValueError("input_ids, inputs_embeds, attention_mask, and position_ids must be on the same device")
    if len(keep_indices) != input_ids.shape[0]:
        raise ValueError("keep_indices must contain one index tensor per batch row")

    row_ids: list[torch.Tensor] = []
    row_embeds: list[torch.Tensor] = []
    row_masks: list[torch.Tensor] = []
    row_positions: list[torch.Tensor] = []
    original_counts: list[int] = []
    kept_counts: list[int] = []
    for batch_index, selected in enumerate(keep_indices):
        image_positions = torch.nonzero(input_ids[batch_index] == int(image_token_id), as_tuple=False).flatten()
        selected = torch.as_tensor(selected, dtype=torch.long, device=input_ids.device).flatten()
        if image_positions.numel() == 0:
            raise ValueError(f"Batch row {batch_index} contains no image tokens")
        if selected.numel() == 0:
            raise ValueError("Pruning must retain at least one visual token")
        if bool(((selected < 0) | (selected >= image_positions.numel())).any()):
            raise ValueError(f"Selected visual token index is out of range for row {batch_index}")
        selected = torch.unique(selected, sorted=True)

        keep_sequence = attention_mask[batch_index].bool().clone()
        keep_visual = torch.zeros(image_positions.numel(), dtype=torch.bool, device=input_ids.device)
        keep_visual[selected] = True
        keep_sequence[image_positions] &= keep_visual

        row_ids.append(input_ids[batch_index, keep_sequence])
        row_embeds.append(inputs_embeds[batch_index, keep_sequence])
        row_masks.append(torch.ones(int(keep_sequence.sum().item()), dtype=attention_mask.dtype, device=attention_mask.device))
        row_positions.append(position_ids[:, batch_index, keep_sequence])
        original_counts.append(int(image_positions.numel()))
        kept_counts.append(int(selected.numel()))

    max_length = max(int(row.shape[0]) for row in row_ids)
    batch_size, _, hidden_size = inputs_embeds.shape
    padded_ids = torch.full(
        (batch_size, max_length), int(pad_token_id), dtype=input_ids.dtype, device=input_ids.device
    )
    padded_embeds = inputs_embeds.new_zeros((batch_size, max_length, hidden_size))
    padded_mask = torch.zeros((batch_size, max_length), dtype=attention_mask.dtype, device=attention_mask.device)
    padded_positions = torch.zeros((position_ids.shape[0], batch_size, max_length), dtype=position_ids.dtype, device=position_ids.device)
    for batch_index, ids in enumerate(row_ids):
        length = int(ids.shape[0])
        padded_ids[batch_index, :length] = ids
        padded_embeds[batch_index, :length] = row_embeds[batch_index]
        padded_mask[batch_index, :length] = row_masks[batch_index]
        padded_positions[:, batch_index, :length] = row_positions[batch_index]

    return CompressedVisualSequence(
        input_ids=padded_ids,
        inputs_embeds=padded_embeds,
        attention_mask=padded_mask,
        position_ids=padded_positions,
        original_visual_tokens=original_counts,
        kept_visual_tokens=kept_counts,
    )


@dataclass
class TypeTextBurstResult:
    text: Optional[str]
    status: str
    decoder_calls: int


class ConditionalTypeTextBurst:
    """Call a local decoder only for a selected ``type_text`` action."""

    def __init__(
        self,
        decoder: Optional[Callable[[torch.Tensor, str], str]] = None,
        *,
        max_chars: int = 256,
        allow_newlines_tabs: bool = False,
    ) -> None:
        self.decoder = decoder
        self.max_chars = max(1, int(max_chars))
        self.allow_newlines_tabs = bool(allow_newlines_tabs)
        self.calls = 0
        self._lock = threading.Lock()

    def decode_if_needed(self, action: str, context: torch.Tensor, instruction: str) -> TypeTextBurstResult:
        if action != "type_text":
            return TypeTextBurstResult(None, "skipped_non_typing_action", 0)
        if self.decoder is None:
            return TypeTextBurstResult(None, "decoder_unavailable", 0)
        try:
            with self._lock:
                self.calls += 1
            raw = self.decoder(context, instruction)
            if not isinstance(raw, str):
                return TypeTextBurstResult(None, "invalid_output_type", 1)
            text = raw.strip()
            if not text:
                return TypeTextBurstResult(None, "empty_output", 1)
            for ch in text:
                code = ord(ch)
                is_c0 = (code < 32 and (not self.allow_newlines_tabs or ch not in "\n\t"))
                is_del_or_c1 = code == 127 or (0x80 <= code <= 0x9F)
                is_bidi = (0x202A <= code <= 0x202E) or (0x2066 <= code <= 0x2069) or code in (0x200E, 0x200F)
                if is_c0 or is_del_or_c1 or is_bidi:
                    return TypeTextBurstResult(None, "invalid_control_character", 1)
            if len(text) > self.max_chars:
                return TypeTextBurstResult(None, "output_too_long", 1)
            return TypeTextBurstResult(text, "ok", 1)
        except Exception as exc:
            logger.warning("ConditionalTypeTextBurst decoder failed: %s", exc)
            return TypeTextBurstResult(None, "decoder_error", 1)


__all__ = [
    "CompressedVisualSequence",
    "ConditionalTypeTextBurst",
    "TypeTextBurstResult",
    "compress_visual_sequence",
    "compute_pruner_salience_loss",
]


def compute_pruner_salience_loss(
    raw_scores: Sequence[torch.Tensor],
    grid_coords: Sequence[torch.Tensor],
    keep_masks: Sequence[torch.Tensor],
    target_coords: torch.Tensor,
    target_bboxes: Optional[torch.Tensor] = None,
    spatial_loss_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable retention loss + target recall for ShowUITokenPruner.

    Supervises `raw_scores` (before discrete top-k selection) so patches inside
    each sample's ground-truth target box/neighborhood receive positive logits.
    Returns `(loss_scalar, retained_rate_scalar)`.
    """
    if not raw_scores or len(raw_scores) != len(grid_coords):
        z = target_coords.new_zeros((), dtype=torch.float32)
        return z, torch.ones((), device=target_coords.device, dtype=torch.float32)

    dev = target_coords.device
    losses: list[torch.Tensor] = []
    retained_hits: list[float] = []
    batch_n = min(len(raw_scores), int(target_coords.shape[0]))
    for idx in range(batch_n):
        if spatial_loss_mask is not None and idx < spatial_loss_mask.numel():
            if not bool(spatial_loss_mask.reshape(-1)[idx].item() > 0.0):
                continue
        scores_i = raw_scores[idx].to(device=dev, dtype=torch.float32).reshape(-1)
        coords_i = grid_coords[idx].to(device=dev, dtype=torch.float32).reshape(-1, 2)
        n_patches = min(int(scores_i.shape[0]), int(coords_i.shape[0]))
        if n_patches == 0:
            continue
        scores_i = scores_i[:n_patches]
        coords_i = coords_i[:n_patches]
        tgt_xy = target_coords[idx].to(device=dev, dtype=torch.float32)
        if not bool(torch.isfinite(tgt_xy).all()):
            continue

        pos_mask: Optional[torch.Tensor] = None
        if target_bboxes is not None and idx < target_bboxes.shape[0]:
            bb_i = target_bboxes[idx].to(device=dev, dtype=torch.float32)[:4]
            if bool(torch.isfinite(bb_i).all()):
                bx1, by1, bx2, by2 = bb_i
                x_min, x_max = torch.minimum(bx1, bx2), torch.maximum(bx1, bx2)
                y_min, y_max = torch.minimum(by1, by2), torch.maximum(by1, by2)
                if float((x_max - x_min).item()) > 1e-4 and float((y_max - y_min).item()) > 1e-4:
                    in_box = (
                        (coords_i[:, 0] >= x_min)
                        & (coords_i[:, 0] <= x_max)
                        & (coords_i[:, 1] >= y_min)
                        & (coords_i[:, 1] <= y_max)
                    )
                    if in_box.any():
                        pos_mask = in_box

        if pos_mask is None:
            dists = torch.sum((coords_i - tgt_xy.unsqueeze(0)) ** 2, dim=-1)
            nearest = int(torch.argmin(dists).item())
            # Tight ~0.04 normalized radius avoids smearing salience across ~307px spans.
            pos_mask = dists <= (0.04 ** 2)
            pos_mask[nearest] = True

        labels = pos_mask.to(dtype=torch.float32)
        pos_cnt = float(labels.sum().item())
        neg_cnt = max(0.0, float(n_patches) - pos_cnt)
        pos_w = torch.tensor(min(25.0, max(1.0, neg_cnt / max(1.0, pos_cnt))), device=dev, dtype=torch.float32)
        bce = F.binary_cross_entropy_with_logits(scores_i, labels, pos_weight=pos_w)
        losses.append(bce)

        if idx < len(keep_masks):
            km = keep_masks[idx].to(device=dev, dtype=torch.bool).reshape(-1)[:n_patches]
            retained_hits.append(1.0 if bool((km & pos_mask).any().item()) else 0.0)

    if not losses:
        anchor = sum(
            (0.0 * s.to(device=dev, dtype=torch.float32).sum() for s in raw_scores if torch.is_tensor(s)),
            target_coords.new_zeros((), dtype=torch.float32),
        )
        return anchor, torch.ones((), device=dev, dtype=torch.float32)

    loss_val = torch.stack(losses).mean()
    ret_rate = torch.tensor(
        sum(retained_hits) / float(max(1, len(retained_hits))),
        device=dev,
        dtype=torch.float32,
    )
    return loss_val, ret_rate
