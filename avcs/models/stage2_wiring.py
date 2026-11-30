"""Small contracts for opt-in Stage 2 sequence pruning and text bursts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch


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
        keep_sequence[image_positions] = keep_visual

        row_ids.append(input_ids[batch_index, keep_sequence])
        row_embeds.append(inputs_embeds[batch_index, keep_sequence])
        row_masks.append(torch.ones(int(keep_sequence.sum().item()), dtype=attention_mask.dtype, device=attention_mask.device))
        row_positions.append(position_ids[:, batch_index, keep_sequence])
        original_counts.append(int(image_positions.numel()))
        kept_counts.append(int(selected.numel()))

    max_length = max(int(row.shape[0]) for row in row_ids)
    batch_size, _, hidden_size = inputs_embeds.shape
    padded_ids = torch.zeros((batch_size, max_length), dtype=input_ids.dtype, device=input_ids.device)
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

    def __init__(self, decoder: Optional[Callable[[torch.Tensor, str], str]] = None, *, max_chars: int = 256) -> None:
        self.decoder = decoder
        self.max_chars = max(1, int(max_chars))
        self.calls = 0

    def decode_if_needed(self, action: str, context: torch.Tensor, instruction: str) -> TypeTextBurstResult:
        if action != "type_text":
            return TypeTextBurstResult(None, "skipped_non_typing_action", 0)
        if self.decoder is None:
            return TypeTextBurstResult(None, "decoder_unavailable", 0)
        try:
            self.calls += 1
            raw = self.decoder(context, instruction)
            if not isinstance(raw, str):
                return TypeTextBurstResult(None, "invalid_output_type", 1)
            text = raw.strip()
            if not text:
                return TypeTextBurstResult(None, "empty_output", 1)
            if any((ord(ch) < 32 and ch not in "\n\t") or ord(ch) == 127 for ch in text):
                return TypeTextBurstResult(None, "invalid_control_character", 1)
            if len(text) > self.max_chars:
                return TypeTextBurstResult(None, "output_too_long", 1)
            return TypeTextBurstResult(text, "ok", 1)
        except Exception:
            return TypeTextBurstResult(None, "decoder_error", 1)


__all__ = ["CompressedVisualSequence", "ConditionalTypeTextBurst", "TypeTextBurstResult", "compress_visual_sequence"]
