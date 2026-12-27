"""OpenVINO Hybrid Single-Pass VLA Loader (INT4 LM + FP16/INT8 Vision + FP32 Heads).

Splits ``microsoft/GUI-Actor-3B-Qwen2.5-VL`` into:
1. OpenVINO ``embed_tokens`` + ``visual`` (FP16/INT8, dynamic patch shapes).
2. OpenVINO ``language_model`` (INT4 via NNCF, returning raw ``last_hidden_state``).
3. PyTorch FP32 ``VisionHeadMultiPatch``, patch-local offsets, ``RollingKVMemory``,
   ``ParallelActionHeads``, and ``FlowMatchingDragExpert`` loaded from checkpoints.

Pure-RGB invariant: consumes RGB screenshots + goal text only. Zero DOM/OCR/a11y.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from avcs.models.gui_actor_singlepass import (
    MSGUIActorSinglePassVLA,
    MS_GUI_ACTOR_CHAT_TEMPLATE,
    MS_GUI_ACTOR_SYSTEM_PROMPT,
    MS_POINTER_ASSISTANT_PREFIX,
    PatchLocalOffsetHead,
    _standardize_pil_batch,
    build_temporal_residual_head,
    ms_region_point_from_attn,
    prepare_qwen25vl_inputs,
)
from avcs.models.vla_cortex import (
    ACTION_VOCAB_10,
    FlowMatchingDragExpert,
    ParallelActionHeads,
    RollingKVMemory,
    RollingMemoryState,
    ShowUITokenPruner,
)
from avcs.models.stage2_wiring import ConditionalTypeTextBurst, compress_visual_sequence

logger = logging.getLogger("avcs.runtime.openvino_vla")

SUPPORTED_OV_DEVICES = ("CPU", "GPU", "NPU", "AUTO")


def _make_normalized_grid_coords(height: int, width: int) -> torch.Tensor:
    xs = (torch.arange(width, dtype=torch.float32) + 0.5) / max(width, 1)
    ys = (torch.arange(height, dtype=torch.float32) + 0.5) / max(height, 1)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_b = cos.unsqueeze(-2).to(dtype=q.dtype)
    sin_b = sin.unsqueeze(-2).to(dtype=q.dtype)
    return (q * cos_b) + (_rotate_half(q) * sin_b), (k * cos_b) + (_rotate_half(k) * sin_b)


class VisionHeadMultiPatch(nn.Module):
    """Pure-PyTorch FP32 replica of GUI-Actor's ``VisionHead_MultiPatch``."""

    def __init__(
        self,
        d_model: int,
        projection_dim: Optional[int] = None,
        num_attention_heads: int = 8,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        proj_dim = int(projection_dim if projection_dim is not None else d_model)
        n_heads = max(1, min(int(num_attention_heads), self.d_model))
        while self.d_model % n_heads != 0 and n_heads > 1:
            n_heads -= 1

        self.projection_enc = nn.Sequential(
            nn.Linear(self.d_model, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, self.d_model),
        )
        self.projection_dec = nn.Sequential(
            nn.Linear(self.d_model, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, self.d_model),
        )
        self.self_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=n_heads,
            dropout=float(dropout_rate),
            batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout_rate))

    def forward(
        self,
        hidden_state_enc: torch.Tensor,
        hidden_state_dec: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        do_single_patch: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del labels, do_single_patch
        enc_in = hidden_state_enc.unsqueeze(0)
        attn_out, _ = self.self_attention(query=enc_in, key=enc_in, value=enc_in, need_weights=False)
        enc_ctx = self.layer_norm(enc_in + self.dropout(attn_out)).squeeze(0)
        proj_enc = self.projection_enc(enc_ctx)
        proj_dec = self.projection_dec(hidden_state_dec)
        patch_logits = torch.matmul(proj_dec, proj_enc.transpose(0, 1)) / (float(self.d_model) ** 0.5)
        attn_weights = F.softmax(patch_logits, dim=-1)
        return attn_weights, None


class Qwen25VLVisualExportWrapper(nn.Module):
    """Dynamic-shape wrapper around Qwen2.5-VL's ``visual`` tower (zero ``.tolist()`` in trace).

    Replaces variable-length ``torch.split(..., cu_seqlens.tolist())`` with an explicit
    additive block-diagonal attention mask so one compiled OpenVINO IR runs cleanly at
    any native aspect ratio and patch count.
    """

    def __init__(self, visual_module: nn.Module) -> None:
        super().__init__()
        self.visual = visual_module
        self.spatial_merge_size = int(getattr(visual_module, "spatial_merge_size", 2))
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size
        self.fullatt_block_indexes = set(getattr(visual_module, "fullatt_block_indexes", (7, 15, 23, 31)))

    def forward(
        self,
        pixel_values: torch.Tensor,
        cos_perm: torch.Tensor,
        sin_perm: torch.Tensor,
        window_index: torch.Tensor,
        reverse_index: torch.Tensor,
        full_attn_mask: torch.Tensor,
        win_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.visual.patch_embed(pixel_values)
        seq_len = hidden_states.shape[0]
        hidden_states = (
            hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)[window_index, :, :]
            .reshape(seq_len, -1)
        )

        for layer_num, blk in enumerate(self.visual.blocks):
            attn_mask = full_attn_mask if layer_num in self.fullatt_block_indexes else win_attn_mask
            normed = blk.norm1(hidden_states)
            qkv = blk.attn.qkv(normed).reshape(seq_len, 3, blk.attn.num_heads, -1).permute(1, 0, 2, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q, k = _apply_rotary_pos_emb_vision(q, k, cos_perm, sin_perm)
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq_len, -1)
            hidden_states = hidden_states + blk.attn.proj(attn_out)
            hidden_states = hidden_states + blk.mlp(blk.norm2(hidden_states))

        merged = self.visual.merger(hidden_states)
        return merged[reverse_index, :]


class Qwen25VLLanguageExportWrapper(nn.Module):
    """Traces ``Qwen2_5_VLTextModel`` returning raw ``last_hidden_state`` for pointer + action heads."""

    def __init__(self, language_model: nn.Module) -> None:
        super().__init__()
        self.language_model = language_model

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state


def _segment_attention_mask(cu_seqlens: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Converts ``cu_seqlens`` into an additive float mask ``(1, 1, seq_len, seq_len)``."""
    seg_ids = torch.zeros(seq_len, dtype=torch.long)
    bounds = cu_seqlens.detach().cpu().long().tolist()
    for seg_idx in range(len(bounds) - 1):
        s0 = max(0, int(bounds[seg_idx]))
        s1 = min(seq_len, int(bounds[seg_idx + 1]))
        if s1 > s0:
            seg_ids[s0:s1] = seg_idx
    same_seg = seg_ids.unsqueeze(1) == seg_ids.unsqueeze(0)
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32)
    mask.masked_fill_(~same_seg.unsqueeze(0).unsqueeze(0), -1e9)
    return mask


def compute_qwen25vl_vision_dynamic_inputs(
    grid_thw: torch.Tensor,
    *,
    spatial_merge_size: int = 2,
    window_size: int = 112,
    patch_size: int = 14,
    vision_head_dim: int = 80,
    rope_theta: float = 10000.0,
) -> Dict[str, torch.Tensor]:
    """Computes rotary embeddings, window permutation indices, and attention masks from ``grid_thw``."""
    from types import SimpleNamespace

    g_cpu = grid_thw.detach().cpu().long()
    seq_len = int((g_cpu[:, 0] * g_cpu[:, 1] * g_cpu[:, 2]).sum().item())
    merge_unit = int(spatial_merge_size) ** 2

    try:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            get_vision_attention_seqlens,
            get_vision_position_ids,
            get_vision_window_index,
        )

        pos_ids = get_vision_position_ids(g_cpu, spatial_merge_size)
        cfg_stub = SimpleNamespace(
            spatial_merge_size=int(spatial_merge_size),
            window_size=int(window_size),
            patch_size=int(patch_size),
        )
        cu_seqlens, _ = get_vision_attention_seqlens(g_cpu, cfg_stub)
        window_index, cu_window_seqlens = get_vision_window_index(
            g_cpu,
            spatial_merge_size=int(spatial_merge_size),
            window_size=int(window_size),
            patch_size=int(patch_size),
        )
    except Exception:
        # Clean pure-PyTorch fallback matching single-frame/stacked grids
        pos_chunks: List[torch.Tensor] = []
        cu_list = [0]
        win_indices: List[torch.Tensor] = []
        cu_win_list = [0]
        win_offset = 0
        attn_window_unit = max(1, int(window_size) // max(1, int(patch_size) * int(spatial_merge_size)))
        for t, h, w in g_cpu.tolist():
            llm_h = h // spatial_merge_size
            llm_w = w // spatial_merge_size
            hpos = torch.arange(h).unsqueeze(1).expand(-1, w).reshape(llm_h, spatial_merge_size, llm_w, spatial_merge_size)
            wpos = torch.arange(w).unsqueeze(0).expand(h, -1).reshape(llm_h, spatial_merge_size, llm_w, spatial_merge_size)
            hw = torch.stack([hpos.permute(0, 2, 1, 3).flatten(), wpos.permute(0, 2, 1, 3).flatten()], dim=-1).repeat(t, 1)
            pos_chunks.append(hw)
            for _ in range(t):
                cu_list.append(cu_list[-1] + h * w)

            grid_idx = torch.arange(t * llm_h * llm_w).reshape(t, llm_h, llm_w)
            pad_h = (attn_window_unit - llm_h % attn_window_unit) % attn_window_unit
            pad_w = (attn_window_unit - llm_w % attn_window_unit) % attn_window_unit
            idx_pad = F.pad(grid_idx, (0, pad_w, 0, pad_h), value=-100)
            num_wh = idx_pad.shape[1] // attn_window_unit
            num_ww = idx_pad.shape[2] // attn_window_unit
            idx_win = (
                idx_pad.reshape(t, num_wh, attn_window_unit, num_ww, attn_window_unit)
                .permute(0, 1, 3, 2, 4)
                .reshape(t * num_wh * num_ww, attn_window_unit * attn_window_unit)
            )
            valid = idx_win != -100
            win_indices.append(idx_win[valid] + win_offset)
            counts = valid.sum(dim=-1)
            cu_w = torch.cumsum(counts * merge_unit, dim=0) + cu_win_list[-1]
            cu_win_list.extend(cu_w.tolist())
            win_offset += t * llm_h * llm_w
        pos_ids = torch.cat(pos_chunks, dim=0)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32)
        window_index = torch.cat(win_indices, dim=0).long()
        cu_window_seqlens = torch.tensor(cu_win_list, dtype=torch.int32)

    spatial_dim = max(2, int(vision_head_dim) // 2)
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / float(spatial_dim)))
    freqs = pos_ids.unsqueeze(-1).float() * inv_freq
    cos_raw = freqs.cos()
    sin_raw = freqs.sin()
    cos = torch.cat([cos_raw[:, 0], cos_raw[:, 1]], dim=-1)
    sin = torch.cat([sin_raw[:, 0], sin_raw[:, 1]], dim=-1)
    cos = torch.cat([cos, cos], dim=-1)
    sin = torch.cat([sin, sin], dim=-1)

    cos_perm = cos.reshape(seq_len // merge_unit, merge_unit, -1)[window_index.long(), :, :].reshape(seq_len, -1)
    sin_perm = sin.reshape(seq_len // merge_unit, merge_unit, -1)[window_index.long(), :, :].reshape(seq_len, -1)
    reverse_index = torch.argsort(window_index.long())

    return {
        "cos_perm": cos_perm.float(),
        "sin_perm": sin_perm.float(),
        "window_index": window_index.long(),
        "reverse_index": reverse_index.long(),
        "full_attn_mask": _segment_attention_mask(cu_seqlens, seq_len),
        "win_attn_mask": _segment_attention_mask(cu_window_seqlens, seq_len),
    }


def compute_qwen25vl_text_rope_index(
    input_ids: torch.Tensor,
    *,
    image_grid_thw: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    image_token_id: int = 151655,
    video_token_id: int = 151656,
    spatial_merge_size: int = 2,
    tokens_per_second: int = 2,
) -> torch.Tensor:
    """Qwen2.5-VL image MRoPE for the OpenVINO RGB path, including padded batches.

    Transformers 4.51 keeps get_rope_index on the generation wrapper. Later
    releases moved it to the model and changed its inputs. Derive positions
    from the actual image-token runs so both use the same spatial layout.
    """
    mask = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
    if (input_ids[mask] == video_token_id).any():
        raise ValueError("OpenVINO RGB inference requires image grids for individual desktop frames")
    grids = [] if image_grid_thw is None else torch.as_tensor(image_grid_thw).reshape(-1, 3).tolist()
    positions = torch.ones((3, *input_ids.shape), dtype=torch.long, device=input_ids.device)
    grid_index = 0
    for row, ids in enumerate(input_ids):
        valid = mask[row].nonzero().flatten()
        image_mask = ids[valid] == image_token_id
        starts = (image_mask & ~F.pad(image_mask[:-1], (1, 0))).nonzero().flatten().tolist() if valid.numel() else []
        pos = torch.arange(valid.numel(), device=ids.device).expand(3, -1).clone()
        for start in starts:
            if grid_index >= len(grids):
                raise ValueError("Missing grid for Qwen image tokens")
            t, h, w = grids[grid_index]
            grid_index += 1
            if min(t, h, w, spatial_merge_size) <= 0 or h % spatial_merge_size or w % spatial_merge_size:
                raise ValueError("Invalid merged Qwen image grid")
            h, w = h // spatial_merge_size, w // spatial_merge_size
            end = start + t * h * w
            if end > valid.numel() or not image_mask[start:end].all() or (end < valid.numel() and image_mask[end]):
                raise ValueError("Qwen image token count does not match its grid")
            offset = pos[0, start].clone()
            patches = torch.arange(end - start, device=ids.device)
            pos[0, start:end] = offset
            pos[1, start:end] = offset + (patches // w) % h
            pos[2, start:end] = offset + patches % w
            pos[:, end:] += max(h, w) - (end - start)
        positions[:, row, valid] = pos
    if grid_index != len(grids):
        raise ValueError("Unused Qwen image grid")
    return positions


class OpenVINOGUIActorSinglePassVLA(nn.Module):
    """Hybrid OpenVINO IR + PyTorch FP32 single-pass VLA matching ``MSGUIActorSinglePassVLA``."""

    def __init__(
        self,
        ov_ir_dir: Union[str, Path],
        *,
        ov_device: str = "CPU",
        max_pixels: int = 560 * 896,
        query_dim: Optional[int] = None,
        backbone_hidden_dim: Optional[int] = None,
        enable_rolling_kv: bool = False,
        enable_flow_drag: bool = False,
        max_history_steps: int = 16,
        enable_token_pruning: bool = False,
        target_token_budget: int = 400,
        min_token_budget: int = 64,
        type_text_burst_decoder: Optional[Callable[[torch.Tensor, str], str]] = None,
        collect_stage_timings: bool = False,
    ) -> None:
        super().__init__()
        import openvino as ov

        self.ov_ir_dir = Path(ov_ir_dir)
        if not self.ov_ir_dir.is_dir():
            raise FileNotFoundError(f"OpenVINO IR directory not found: {self.ov_ir_dir}")

        manifest_path = self.ov_ir_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"OpenVINO manifest.json missing in {self.ov_ir_dir}")
        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

        req_dev = (ov_device or "CPU").strip().upper()
        if req_dev not in SUPPORTED_OV_DEVICES:
            raise ValueError(f"Unsupported OpenVINO device '{ov_device}'; expected one of {SUPPORTED_OV_DEVICES}")
        self.ov_device = req_dev
        self.max_pixels = int(max_pixels)
        self.collect_stage_timings = bool(collect_stage_timings)
        self.enable_rolling_kv = bool(enable_rolling_kv)
        self.enable_action_context_fusion = False
        self.action_context_fusion = None
        self.detach_action_from_backbone = False
        self.temporal_residual_decay = 1.0
        self.enable_flow_drag = bool(enable_flow_drag)
        self.max_history_steps = int(max_history_steps)
        self.generate_calls = 0
        self.enable_token_pruning = bool(enable_token_pruning)
        self.target_token_budget = max(1, int(target_token_budget))
        self.min_token_budget = max(1, int(min_token_budget))
        self.token_pruner = (
            ShowUITokenPruner(
                in_dim=int(backbone_hidden_dim or self.manifest.get("hidden_size", 2048)),
                target_budget=self.target_token_budget,
                min_budget=self.min_token_budget,
            )
            if self.enable_token_pruning
            else None
        )
        self.type_text_burst = ConditionalTypeTextBurst(type_text_burst_decoder)
        self.type_text_burst_export = self.manifest.get("type_text_burst", {"available": False})
        self.token_pruner_weights_loaded = False

        self.backbone_hidden_dim = int(backbone_hidden_dim or self.manifest.get("hidden_size", 2048))
        self.query_dim = int(query_dim or min(512, self.backbone_hidden_dim))
        self.image_token_id = int(self.manifest.get("image_token_id", 151655))
        self.video_token_id = int(self.manifest.get("video_token_id", 151656))
        self.pointer_pad_token_id = int(self.manifest.get("pointer_pad_token_id", 151669))
        self.spatial_merge_size = int(self.manifest.get("spatial_merge_size", 2))
        self.window_size = int(self.manifest.get("window_size", 112))
        self.patch_size = int(self.manifest.get("patch_size", 14))
        self.vision_head_dim = int(self.manifest.get("vision_head_dim", 80))
        self.rope_theta = float(self.manifest.get("rope_theta", 10000.0))
        self.tokens_per_second = int(self.manifest.get("tokens_per_second", 2))
        self.synthetic_grid_hw: Tuple[int, int] = tuple(self.manifest.get("synthetic_grid_hw", [8, 12]))  # type: ignore[assignment]
        self.synthetic_patch_dim: int = int(self.manifest.get("synthetic_patch_dim", 1176))

        self.core = ov.Core()
        self.compiled_devices: Dict[str, str] = {}
        self._ov_lock = threading.Lock()

        def _compile_component(xml_name: str, preferred_dev: str, allow_cpu_fallback: bool = True) -> Any:
            xml_path = self.ov_ir_dir / xml_name
            if not xml_path.is_file():
                raise FileNotFoundError(f"OpenVINO IR file missing: {xml_path}")
            ov_model = self.core.read_model(str(xml_path))
            try:
                compiled = self.core.compile_model(ov_model, preferred_dev)
                self.compiled_devices[xml_name] = preferred_dev
                return compiled
            except Exception as exc:
                if allow_cpu_fallback and preferred_dev != "CPU":
                    logger.warning("OpenVINO compile of %s on %s failed (%s); falling back to CPU.", xml_name, preferred_dev, exc)
                    compiled = self.core.compile_model(ov_model, "CPU")
                    self.compiled_devices[xml_name] = "CPU"
                    return compiled
                raise

        embed_dev = "CPU" if self.ov_device == "NPU" else self.ov_device
        self._ov_embed = _compile_component("embed_tokens.xml", embed_dev, allow_cpu_fallback=True)
        self._ov_visual = _compile_component("visual.xml", self.ov_device, allow_cpu_fallback=True)
        self._ov_lm = _compile_component("language_model.xml", self.ov_device, allow_cpu_fallback=True)

        self.processor = None
        proc_dir = self.ov_ir_dir / "processor"
        if proc_dir.is_dir():
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(str(proc_dir), local_files_only=True)
            if self.max_pixels > 0:
                min_px = min(256 * 28 * 28, self.max_pixels)
                ip = getattr(self.processor, "image_processor", None)
                if ip is not None:
                    if hasattr(ip, "min_pixels"):
                        ip.min_pixels = min_px
                    if hasattr(ip, "max_pixels"):
                        ip.max_pixels = self.max_pixels

        # PyTorch FP32 pointer + temporal/action heads preserving MSGUIActorSinglePassVLA keys
        self.backbone = nn.Module()
        ptr_proj_dim = int(self.manifest.get("pointer_projection_dim", self.backbone_hidden_dim))
        ptr_heads = int(self.manifest.get("pointer_num_heads", 8))
        self.backbone.multi_patch_pointer_head = VisionHeadMultiPatch(
            d_model=self.backbone_hidden_dim,
            projection_dim=ptr_proj_dim,
            num_attention_heads=ptr_heads,
        ).float()
        ptr_path = self.ov_ir_dir / "pointer_head.pt"
        if ptr_path.is_file():
            ptr_state = torch.load(ptr_path, map_location="cpu", weights_only=True)
            self.backbone.multi_patch_pointer_head.load_state_dict(ptr_state, strict=True)
        self.backbone.eval()

        self.query_proj = nn.Sequential(
            nn.Linear(self.backbone_hidden_dim, self.query_dim),
            nn.LayerNorm(self.query_dim),
            nn.GELU(),
        )
        self.action_heads = ParallelActionHeads(
            in_dim=self.query_dim,
            num_actions=len(ACTION_VOCAB_10),
        )
        self.subpixel_offset_head = PatchLocalOffsetHead(self.backbone_hidden_dim)
        self.subpixel_offset_weights_loaded = False
        self.rolling_memory: Optional[RollingKVMemory] = None
        self.prev_action_embed: Optional[nn.Embedding] = None
        self.cursor_proj: Optional[nn.Linear] = None
        if self.enable_rolling_kv:
            self.rolling_memory = RollingKVMemory(
                feat_dim=self.query_dim,
                context_dim=self.query_dim,
                max_history_steps=self.max_history_steps,
            )
            self.prev_action_embed = nn.Embedding(len(ACTION_VOCAB_10) + 1, self.query_dim)
            self.cursor_proj = nn.Linear(2, self.query_dim)
        self.drag_expert: Optional[FlowMatchingDragExpert] = (
            FlowMatchingDragExpert(
                cond_dim=self.query_dim,
                hidden_dim=min(256, max(128, self.query_dim // 2)),
                trajectory_points=16,
            )
            if self.enable_flow_drag
            else None
        )

        # Temporal residual head — mirroring MSGUIActorSinglePassVLA (query_dim -> backbone_hidden_dim).
        # Loaded from checkpoint keys "temporal_residual_head.*" if present; zero-init fallback.
        self.temporal_residual_head: Optional[nn.Sequential] = (
            build_temporal_residual_head(self.query_dim, self.backbone_hidden_dim)
            if self.enable_rolling_kv
            else None
        )

    @staticmethod
    def _run_ov(compiled_model: Any, feed: Dict[str, np.ndarray]) -> np.ndarray:
        req = compiled_model.create_infer_request()
        res = req.infer(feed)
        if isinstance(res, dict):
            first_key = next(iter(res))
            return np.asarray(res[first_key])
        return np.asarray(req.get_output_tensor(0).data)

    def _prepare_inputs(
        self,
        pil_images: List[Image.Image],
        batch_queries: List[str],
    ) -> Dict[str, torch.Tensor]:
        if self.processor is not None:
            inputs = prepare_qwen25vl_inputs(
                self.processor,
                pil_images,
                batch_queries,
                max_pixels=self.max_pixels,
            )
            return {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        # Lightweight deterministic preprocessing for synthetic dummy IR verification
        gh_m, gw_m = int(self.synthetic_grid_hw[0]), int(self.synthetic_grid_hw[1])
        gh_raw = gh_m * self.spatial_merge_size
        gw_raw = gw_m * self.spatial_merge_size
        n_vis = gh_m * gw_m
        pdim = self.synthetic_patch_dim
        pix_chunks: List[torch.Tensor] = []
        ids_rows: List[torch.Tensor] = []
        thw_rows: List[List[int]] = []
        for im, q in zip(pil_images, batch_queries):
            resized = im.resize((gw_raw * self.patch_size, gh_raw * self.patch_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            patches = (
                torch.from_numpy(arr)
                .permute(2, 0, 1)
                .unfold(1, self.patch_size, self.patch_size)
                .unfold(2, self.patch_size, self.patch_size)
                .permute(1, 2, 0, 3, 4)
                .reshape(gh_raw * gw_raw, -1)
            )
            if patches.shape[-1] < pdim:
                patches = F.pad(patches, (0, pdim - patches.shape[-1]))
            elif patches.shape[-1] > pdim:
                patches = patches[:, :pdim]
            pix_chunks.append(patches.float())
            thw_rows.append([1, gh_raw, gw_raw])
            q_toks = [10 + (abs(hash(w)) % 120) for w in (q or "click").lower().split()[:4]] or [10]
            seq = (
                [1, 2]
                + [self.image_token_id] * n_vis
                + [3]
                + q_toks
                + [4, self.pointer_pad_token_id, 5]
            )
            ids_rows.append(torch.tensor(seq, dtype=torch.long))
        max_s = max(r.shape[0] for r in ids_rows)
        input_ids = torch.zeros((len(ids_rows), max_s), dtype=torch.long)
        attn_mask = torch.zeros((len(ids_rows), max_s), dtype=torch.long)
        for idx, row in enumerate(ids_rows):
            input_ids[idx, : row.shape[0]] = row
            attn_mask[idx, : row.shape[0]] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "pixel_values": torch.cat(pix_chunks, dim=0),
            "image_grid_thw": torch.tensor(thw_rows, dtype=torch.long),
        }

    def forward(
        self,
        images: Any,
        queries: Optional[Union[str, Sequence[str]]] = None,
        memory_state: Optional[RollingMemoryState] = None,
        prev_actions: Optional[torch.Tensor] = None,
        cursor_pre_xy: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        timing_start = time.perf_counter() if self.collect_stage_timings else 0.0
        stage_timings_ms: Dict[str, float] = {}

        def _mark_stage(name: str, started: float) -> None:
            if self.collect_stage_timings:
                stage_timings_ms[name] = round((time.perf_counter() - started) * 1000.0, 3)

        if isinstance(queries, str):
            batch_queries = [queries]
        elif queries is None:
            batch_queries = ["Click the target UI element"]
        else:
            batch_queries = list(queries)

        stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
        pil_images = _standardize_pil_batch(images)
        b = len(pil_images)
        while len(batch_queries) < b:
            batch_queries.append("Click the target UI element")
        batch_queries = batch_queries[:b]
        _mark_stage("rgb_normalization_ms", stage_start)

        stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
        inputs = self._prepare_inputs(pil_images, batch_queries)
        _mark_stage("preprocessing_ms", stage_start)
        input_ids = inputs["input_ids"].long()
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        with torch.no_grad(), self._ov_lock:
            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            embed_feed = {"input_ids": input_ids.cpu().numpy().astype(np.int64)}
            _mark_stage("embedding_input_transfer_ms", stage_start)
            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            emb_np = self._run_ov(self._ov_embed, embed_feed)
            _mark_stage("embedding_graph_ms", stage_start)
            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            inputs_embeds = torch.from_numpy(emb_np).float()
            _mark_stage("embedding_output_transfer_ms", stage_start)

            if pixel_values is not None and image_grid_thw is not None:
                stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
                vis_dyn = compute_qwen25vl_vision_dynamic_inputs(
                    image_grid_thw,
                    spatial_merge_size=self.spatial_merge_size,
                    window_size=self.window_size,
                    patch_size=self.patch_size,
                    vision_head_dim=self.vision_head_dim,
                    rope_theta=self.rope_theta,
                )
                vis_feed = {
                    "pixel_values": pixel_values.cpu().float().numpy(),
                    "cos_perm": vis_dyn["cos_perm"].numpy(),
                    "sin_perm": vis_dyn["sin_perm"].numpy(),
                    "window_index": vis_dyn["window_index"].numpy().astype(np.int64),
                    "reverse_index": vis_dyn["reverse_index"].numpy().astype(np.int64),
                    "full_attn_mask": vis_dyn["full_attn_mask"].numpy(),
                    "win_attn_mask": vis_dyn["win_attn_mask"].numpy(),
                }
                _mark_stage("visual_input_build_and_transfer_ms", stage_start)
                stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
                img_emb_np = self._run_ov(self._ov_visual, vis_feed)
                _mark_stage("visual_graph_ms", stage_start)
                stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
                img_emb = torch.from_numpy(img_emb_np).to(dtype=inputs_embeds.dtype)
                img_mask = (input_ids == self.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_emb)
                _mark_stage("visual_output_scatter_ms", stage_start)

            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            pos_ids = compute_qwen25vl_text_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                image_token_id=self.image_token_id,
                video_token_id=self.video_token_id,
                spatial_merge_size=self.spatial_merge_size,
                tokens_per_second=self.tokens_per_second,
            )

            # Prune selected visual tokens from the actual LM input sequence. The
            # original multimodal RoPE ids are computed first and retained, while
            # all ordinary text tokens stay in order. This is disabled by default;
            # inference construction rejects it unless trained pruner weights load.
            pruned_visual_coords: Optional[List[torch.Tensor]] = None
            original_visual_token_count = int((input_ids == self.image_token_id).sum(dim=1).max().item())
            if self.enable_token_pruning and not self.token_pruner_weights_loaded:
                raise RuntimeError("ShowUI sequence pruning is disabled until trained token_pruner weights are loaded")
            if self.token_pruner is not None and pixel_values is not None and image_grid_thw is not None:
                keep_indices: List[torch.Tensor] = []
                pruned_visual_coords = []
                for i in range(b):
                    vis_idx = torch.nonzero(input_ids[i] == self.image_token_id, as_tuple=False).flatten()
                    thw = image_grid_thw[0] if image_grid_thw.dim() == 1 else image_grid_thw[i]
                    gh = max(1, int(thw[1].item()) // self.spatial_merge_size)
                    gw = max(1, int(thw[2].item()) // self.spatial_merge_size)
                    if vis_idx.numel() != gh * gw:
                        raise RuntimeError(
                            f"ShowUI sequence pruning expected {gh * gw} visual tokens, found {vis_idx.numel()}"
                        )
                    cursor_i = None
                    if cursor_pre_xy is not None:
                        cursor_i = cursor_pre_xy[i : i + 1] if cursor_pre_xy.ndim > 1 else cursor_pre_xy.unsqueeze(0)
                    pruned = self.token_pruner(
                        inputs_embeds[i, vis_idx].unsqueeze(0),
                        cursor_xy=cursor_i,
                        target_budget=self.target_token_budget,
                        grid_hw=(gh, gw),
                    )
                    keep_indices.append(pruned.indices[0])
                    pruned_visual_coords.append(pruned.coords[0].float())

                compressed = compress_visual_sequence(
                    input_ids,
                    inputs_embeds,
                    attention_mask,
                    pos_ids,
                    image_token_id=self.image_token_id,
                    keep_indices=keep_indices,
                )
                input_ids = compressed.input_ids
                inputs_embeds = compressed.inputs_embeds
                attention_mask = compressed.attention_mask
                pos_ids = compressed.position_ids
            _mark_stage("lm_input_build_ms", stage_start)

            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            lm_feed = {
                "inputs_embeds": inputs_embeds.numpy().astype(np.float32),
                "attention_mask": attention_mask.cpu().numpy().astype(np.int64),
                "position_ids": pos_ids.cpu().numpy().astype(np.int64),
            }
            _mark_stage("language_model_input_transfer_ms", stage_start)
            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            lm_np = self._run_ov(self._ov_lm, lm_feed)
            _mark_stage("language_model_graph_ms", stage_start)
            stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
            last_hidden = torch.from_numpy(lm_np).float()
            _mark_stage("language_model_output_transfer_ms", stage_start)

        stage_start = time.perf_counter() if self.collect_stage_timings else 0.0
        overflow = bool(not torch.isfinite(inputs_embeds).all() or not torch.isfinite(last_hidden).all())
        if overflow:
            inputs_embeds = torch.nan_to_num(inputs_embeds, nan=0.0, posinf=64.0, neginf=-64.0)
            last_hidden = torch.nan_to_num(last_hidden, nan=0.0, posinf=64.0, neginf=-64.0)

        attn_list: List[torch.Tensor] = []
        sub_list: List[torch.Tensor] = []
        soft_list: List[torch.Tensor] = []
        ptr_vecs: List[torch.Tensor] = []
        coords_list: List[torch.Tensor] = []
        grid_hw_last = (1, 1)

        raw_ptr_batch: List[torch.Tensor] = []
        vis_emb_batch: List[torch.Tensor] = []
        for i in range(b):
            vis_idx = torch.nonzero(input_ids[i] == self.image_token_id, as_tuple=False).squeeze(-1)
            ptr_idx = torch.nonzero(input_ids[i] == self.pointer_pad_token_id, as_tuple=False).squeeze(-1)
            if ptr_idx.numel() == 0:
                ptr_idx = torch.tensor([input_ids.shape[1] - 1], dtype=torch.long)
            vis_emb_batch.append(inputs_embeds[i][vis_idx].float())
            raw_ptr_batch.append(last_hidden[i][ptr_idx[:1]].float())

        with torch.no_grad(), torch.amp.autocast(device_type="cpu", enabled=False):
            cur_query_stack = torch.cat(raw_ptr_batch, dim=0) if raw_ptr_batch else None
            temporal_delta = MSGUIActorSinglePassVLA._compute_temporal_pointer_residual(
                self, memory_state, b, torch.device("cpu"), current_query=cur_query_stack  # type: ignore[arg-type]
            )
            for i in range(b):
                vis_emb_i = vis_emb_batch[i]
                raw_ptr_hid_i = raw_ptr_batch[i]
                ptr_vecs.append(raw_ptr_hid_i.squeeze(0))
                ptr_query_i = (
                    raw_ptr_hid_i + temporal_delta[i : i + 1].float()
                    if temporal_delta is not None
                    else raw_ptr_hid_i
                )

                attn_i, _ = self.backbone.multi_patch_pointer_head(vis_emb_i, ptr_query_i)
                attn_f = attn_i.float()
                if not torch.isfinite(attn_f).all():
                    overflow = True
                    attn_f = torch.full_like(attn_f, 1.0 / float(max(1, attn_f.shape[-1])))

                if image_grid_thw is not None:
                    thw = image_grid_thw[0] if image_grid_thw.dim() == 1 else image_grid_thw[i]
                    gh = max(1, int(thw[1].item()) // self.spatial_merge_size)
                    gw = max(1, int(thw[2].item()) // self.spatial_merge_size)
                else:
                    gh = max(1, int(math.isqrt(vis_emb_i.shape[0])))
                    gw = max(1, vis_emb_i.shape[0] // gh)
                grid_hw_last = (gh, gw)

                coords_i = (
                    pruned_visual_coords[i]
                    if pruned_visual_coords is not None
                    else _make_normalized_grid_coords(gh, gw)
                )
                if coords_i.shape[0] != attn_f.shape[-1]:
                    k_len = attn_f.shape[-1]
                    coords_i = (
                        coords_i[:k_len]
                        if coords_i.shape[0] > k_len
                        else F.pad(coords_i, (0, 0, 0, k_len - coords_i.shape[0]), value=-1.0)
                    )

                coords_list.append(coords_i)
                attn_list.append(attn_f)
                soft_list.append(torch.matmul(attn_f, coords_i).squeeze(0))
                if pruned_visual_coords is not None:
                    dense_attn = torch.zeros((gh * gw,), dtype=attn_f.dtype)
                    keep = torch.nonzero(
                        (input_ids[i] == self.image_token_id), as_tuple=False
                    ).flatten()
                    # The retained image-token order is raster order because the
                    # pruner returns sorted indices; scatter sparse probabilities
                    # into their original grid before connected-region decoding.
                    orig_indices = keep_indices[i].detach().cpu().long()
                    dense_attn[orig_indices] = attn_f.reshape(-1).detach().cpu()
                    rx, ry = ms_region_point_from_attn(dense_attn, gw, gh)
                else:
                    rx, ry = ms_region_point_from_attn(attn_f, gw, gh)
                if self.subpixel_offset_weights_loaded:
                    local_offsets = self.subpixel_offset_head(vis_emb_i, ptr_query_i.squeeze(0))
                    best_idx = int(attn_f.reshape(-1).argmax().item())
                    stride = attn_f.new_tensor((1.0 / gw, 1.0 / gh), dtype=torch.float32)
                    sub_list.append(
                        (coords_i[best_idx].float() + local_offsets[best_idx] * stride).clamp(0.0, 1.0)
                    )
                else:
                    sub_list.append(torch.tensor([rx, ry], dtype=torch.float32))

        if b == 1 or all(a.shape[-1] == attn_list[0].shape[-1] for a in attn_list):
            attn_probs = torch.stack(attn_list, dim=0)
            patch_coords = coords_list[0] if b == 1 else torch.stack(coords_list, dim=0)
        else:
            max_k = max(a.shape[-1] for a in attn_list)
            attn_probs = torch.stack([F.pad(a, (0, max_k - a.shape[-1]), value=0.0) for a in attn_list], dim=0)
            patch_coords = torch.stack([F.pad(c, (0, 0, 0, max_k - c.shape[0]), value=-1.0) for c in coords_list], dim=0)

        attn_logits = torch.log(attn_probs + 1e-12)
        target_coords = torch.stack(soft_list, dim=0)
        subpixel_coords = torch.stack(sub_list, dim=0)
        ptr_stack = torch.stack(ptr_vecs, dim=0).float()

        out = MSGUIActorSinglePassVLA._decode_temporal_and_actions(
            self,  # type: ignore[arg-type]
            ptr_stack,
            target_coords=target_coords,
            subpixel_coords=subpixel_coords,
            attn_logits=attn_logits,
            attn_probs=attn_probs,
            grid_hw=grid_hw_last,
            patch_coords=patch_coords,
            backbone_overflow=overflow,
            memory_state=memory_state,
            prev_actions=prev_actions,
            cursor_pre_xy=cursor_pre_xy,
        )
        out["ov_device"] = self.ov_device
        out["compiled_devices"] = dict(self.compiled_devices)
        out["visual_token_count"] = int(attn_probs.shape[-1])
        out["original_visual_token_count"] = original_visual_token_count
        out["prefill_sequence_length"] = int(attention_mask.shape[-1])
        out["type_text_payload"] = None
        out["type_text_status"] = "not_requested"
        if out.get("action_names") and out["action_names"][0] == "type_text":
            type_ctx = ptr_stack[0].detach().float()
            burst = self.type_text_burst.decode_if_needed(
                "type_text", type_ctx, batch_queries[0] if batch_queries else ""
            )
            out["type_text_payload"] = burst.text
            out["type_text_status"] = burst.status
            out["type_text_decoder_calls"] = self.type_text_burst.calls
        _mark_stage("pointer_action_decode_ms", stage_start)
        if self.collect_stage_timings:
            stage_timings_ms["model_forward_total_ms"] = round((time.perf_counter() - timing_start) * 1000.0, 3)
            out["stage_timings_ms"] = stage_timings_ms
        return out


__all__ = [
    "OpenVINOGUIActorSinglePassVLA",
    "Qwen25VLLanguageExportWrapper",
    "Qwen25VLVisualExportWrapper",
    "SUPPORTED_OV_DEVICES",
    "VisionHeadMultiPatch",
    "compute_qwen25vl_text_rope_index",
    "compute_qwen25vl_vision_dynamic_inputs",
]
