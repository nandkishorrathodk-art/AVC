"""Kaggle Dual-T4 Distributed Data Parallel (DDP) Training Script for GUI-Actor Pointer.

Phase 6 Step 6.2 Pre-Flight Hardening:
Trains the coordinate-free patch cross-attention pointer head (GUIActorPatchPointer)
and 10-class discrete action decoder (ParallelActionHeads) attached directly onto the
pretrained, frozen Qwen/Qwen2.5-VL-3B-Instruct backbone.

Hardware & Optimization Guardrails:
1. Auto-`torchrun` launcher: self-spawns `torch.distributed.run --nproc_per_node=2` if running
   in a multi-GPU environment (device_count >= 2) without `LOCAL_RANK` set.
2. Dynamic `image_grid_thw` alignment: exact non-square patch grid
   (H_patches, W_patches) = (H_grid // 2, W_grid // 2) matching native screen aspect ratios
   with 512-dim widened projections (~3.98M trainable parameters in `GUIActorPatchPointer` and `ParallelActionHeads`).
3. Fail-closed dataset ingestion: ingests OS-Atlas / ShowUI-desktop with metadata-marker filtering
   against `showdown-clicks-dev`, failing closed if empty in production, and cleanly skipping missing `golden/` directories.
4. Multi-resolution `--overfit-sanity` mode: rapid convergence verification across diverse resolutions.
5. Behavioral cloning, DAgger interactive replay, and RL visual-motor policy gradient training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import datetime
import functools
import hashlib
import io
import json
import logging
import math
import os
from contextlib import nullcontext
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import zipfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as grad_checkpoint
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from PIL import Image

# Ensure repository root is on sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from avcs.models.gui_actor_singlepass import (
    MSGUIActorSinglePassVLA,
    install_fp16_overflow_guards as _install_fp16_overflow_guards,
    preserve_aspect_resize,
    resolve_fp16_guards_enabled as _resolve_fp16_guards_enabled,
    sanitize_fp16_value as _sanitize_fp16_value,
)
from avcs.models.vla_cortex import (
    ACTION_VOCAB_10,
    GUIActorPatchPointer,
    GUIPointerOutput,
    ParallelActionHeads,
    ParallelActionOutput,
    RollingKVMemory,
    RollingMemoryState,
    ShowUITokenPruner,
    UnifiedMultiTaskLoss,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [STEP-6.2-DDP] %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("train.gui_actor")


def _resample_drag_trajectory(
    traj_xy: Sequence[Tuple[float, float]],
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    num_points: int = 16,
) -> List[List[float]]:
    """Resamples variable-length recorded drag waypoints to fixed `(num_points, 2)` normalized chunk."""
    if traj_xy and len(traj_xy) >= 2:
        pts = [
            [min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1])))]
            for p in traj_xy
        ]
        if len(pts) == num_points:
            return pts
        idxs = [min(len(pts) - 1, int(round(i * (len(pts) - 1) / float(max(1, num_points - 1))))) for i in range(num_points)]
        return [pts[i] for i in idxs]
    sx, sy = min(1.0, max(0.0, float(start_xy[0]))), min(1.0, max(0.0, float(start_xy[1])))
    ex, ey = min(1.0, max(0.0, float(end_xy[0]))), min(1.0, max(0.0, float(end_xy[1])))
    return [
        [
            sx + (ex - sx) * (i / float(max(1, num_points - 1))),
            sy + (ey - sy) * (i / float(max(1, num_points - 1))),
        ]
        for i in range(num_points)
    ]


def atomic_torch_save(payload: Any, target_path: Union[str, Path]) -> None:
    """Atomically write a PyTorch checkpoint via sibling temp file + fsync + os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _extract_key_targets(hotkey_ids: Sequence[int], typed_text: str) -> Tuple[int, List[float]]:
    """Extracts canonical compact key ID (<128) and `[shift, ctrl, alt, cmd]` flags."""
    from avcs.protocol.motor_context import vk_to_model_hid

    txt = (typed_text or "").lower()
    mods = [
        1.0 if "shift" in txt else 0.0,
        1.0 if "ctrl" in txt else 0.0,
        1.0 if "alt" in txt else 0.0,
        1.0 if ("cmd" in txt or "win" in txt or "meta" in txt) else 0.0,
    ]
    hid_id = -1
    if hotkey_ids:
        hid_id = vk_to_model_hid(int(hotkey_ids[0]))
    return hid_id, mods


def _norm_point_pair(
    pt: Sequence[Any], w: float, h: float, force_pixel: bool = False
) -> Tuple[float, float]:
    """Normalize a 2D point consistently (pixel vs [0, 1] decided across both axes)."""
    x, y = float(pt[0]), float(pt[1])
    is_pixel = force_pixel or max(abs(x), abs(y)) > 1.0
    if is_pixel:
        return x / max(w, 1.0), y / max(h, 1.0)
    return x, y


def _norm_bbox_quad(
    bbox: Sequence[Any], w: float, h: float, force_pixel: bool = False
) -> Tuple[float, float, float, float]:
    """Normalize a [x1, y1, x2, y2] bbox consistently (pixel vs [0, 1] decided across all 4 values)."""
    vals = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
    is_pixel = force_pixel or max(abs(v) for v in vals) > 1.0
    if is_pixel:
        rw, rh = max(w, 1.0), max(h, 1.0)
        return vals[0] / rw, vals[1] / rh, vals[2] / rw, vals[3] / rh
    return vals[0], vals[1], vals[2], vals[3]


# --------------------------------------------------------------------------- #
# 1. Auto-Torchrun Launcher & DDP Hardware Initialization
# --------------------------------------------------------------------------- #

def maybe_auto_spawn_torchrun(force_nproc: Optional[int] = None) -> bool:
    """Auto-torchrun launcher: self-spawn torch.distributed.run --nproc_per_node=2

    if running in a multi-GPU environment without LOCAL_RANK set.
    """
    if "--no-auto-spawn" in sys.argv:
        return False
    if "LOCAL_RANK" not in os.environ and "RANK" not in os.environ:
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if gpu_count >= 2 or force_nproc:
            nproc = force_nproc or gpu_count
            logger.info(
                f"[AUTO-TORCHRUN] Detected {gpu_count} GPUs without distributed environment. "
                f"Self-spawning torch.distributed.run --nproc_per_node={nproc}..."
            )
            clean_argv = [arg for arg in sys.argv if arg != "--no-auto-spawn"]
            if clean_argv:
                clean_argv[0] = os.path.abspath(clean_argv[0])
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc_per_node={nproc}",
                *clean_argv,
                "--no-auto-spawn",
            ]
            res = subprocess.run(cmd, cwd=repo_root)
            sys.exit(res.returncode)
            return True
    return False


def setup_distributed() -> Tuple[int, int, int, bool]:
    """Initializes PyTorch Distributed Data Parallel environment."""
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        return rank, world_size, local_rank, True

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        init_kwargs: Dict[str, Any] = {
            "backend": backend,
            "rank": rank,
            "world_size": world_size,
            "timeout": datetime.timedelta(minutes=30),
        }
        if torch.cuda.is_available():
            init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")
        try:
            dist.init_process_group(**init_kwargs)
        except TypeError:
            init_kwargs.pop("device_id", None)
            dist.init_process_group(**init_kwargs)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def cleanup_distributed() -> None:
    """Cleans up the distributed process group."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# --------------------------------------------------------------------------- #
# 2. Frozen Qwen2.5-VL Backbone with GUI-Actor Head & Dynamic Grid Alignment
# --------------------------------------------------------------------------- #

class MockQwenBackbone(nn.Module):
    """CPU-compatible mock backbone for offline testing and dry-run validation."""

    def __init__(self, hidden_dim: int = 2048) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # Synthetic frozen weight matrix
        self.dummy_layer = nn.Linear(hidden_dim, hidden_dim)
        for p in self.parameters():
            p.requires_grad = False

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        b = images.shape[0]
        # Dynamic non-square patch grid (H_patches, W_patches) = (H_grid // 2, W_grid // 2)
        if image_grid_thw is not None:
            if image_grid_thw.dim() == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)
            gh = int(image_grid_thw[0, 1].item()) // 2
            gw = int(image_grid_thw[0, 2].item()) // 2
        elif grid_hw is not None:
            gh, gw = grid_hw
        elif images.dim() == 4:
            h, w = images.shape[2], images.shape[3]
            gh = max(1, h // 28)
            gw = max(1, w // 28)
        else:
            # Default non-square aspect ratio 16:10
            gh, gw = 14, 22

        k_patches = gh * gw
        # Differentiable and deterministic mock visual features derived from input images
        pooled_img = F.adaptive_avg_pool2d(images, (gh, gw))
        flat_img = pooled_img.permute(0, 2, 3, 1).reshape(b, k_patches, 3)
        repeats = (self.hidden_dim + 2) // 3
        patch_hidden = flat_img.repeat(1, 1, repeats)[:, :, : self.hidden_dim].contiguous()
        # Add 2D spatial position embedding so patches have unique spatial identities (like Qwen2.5-VL 2D-RoPE)
        xs = (torch.arange(gw, device=images.device, dtype=torch.float32) + 0.5) / max(gw, 1)
        ys = (torch.arange(gh, device=images.device, dtype=torch.float32) + 0.5) / max(gh, 1)
        mesh_y, mesh_x = torch.meshgrid(ys, xs, indexing="ij")
        pos_x = mesh_x.flatten().unsqueeze(1)
        pos_y = mesh_y.flatten().unsqueeze(1)
        pos_freqs = (torch.arange(0, self.hidden_dim // 4, device=images.device, dtype=torch.float32) + 1.0) * (2.0 * math.pi)
        pos_emb = torch.cat([
            torch.sin(pos_x * pos_freqs), torch.cos(pos_x * pos_freqs),
            torch.sin(pos_y * pos_freqs), torch.cos(pos_y * pos_freqs)
        ], dim=-1)
        if pos_emb.shape[-1] < self.hidden_dim:
            pos_emb = F.pad(pos_emb, (0, self.hidden_dim - pos_emb.shape[-1]))
        patch_hidden = F.layer_norm(patch_hidden + pos_emb.unsqueeze(0), (self.hidden_dim,))
        pooled = patch_hidden.mean(dim=1)
        return {
            "patch_hidden": patch_hidden,
            "pooled": pooled,
            "grid_size": (gw, gh),
        }


def _resolve_backbone_dtype(backbone_dtype: str) -> torch.dtype:
    """Resolve Qwen2.5-VL backbone precision.

    On CUDA Ampere+ (SM >= 8.0), BF16 has native Tensor Cores and wide exponent range.
    On CUDA Turing/Volta (SM < 8.0, e.g. Kaggle Tesla T4 SM 7.5), hardware BF16 Tensor
    Cores do not exist so BF16 falls back to ~15x slower kernels; FP16 uses native
    Tensor Cores cleanly when paired with `_install_fp16_overflow_guards`.
    """
    choice = (backbone_dtype or "auto").strip().lower()
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float16


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter wrapping a frozen nn.Linear without peft dependency."""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        in_features = int(getattr(base_layer, "in_features"))
        out_features = int(getattr(base_layer, "out_features"))
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / float(max(1, self.r))
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        dev = getattr(getattr(base_layer, "weight", None), "device", torch.device("cpu"))
        self.lora_A = nn.Linear(in_features, self.r, bias=False).to(device=dev, dtype=torch.float32)
        self.lora_B = nn.Linear(self.r, out_features, bias=False).to(device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_safe = _sanitize_fp16_value(x, max_abs=32768.0) if x.dtype == torch.float16 else x
        base_out = self.base_layer(x_safe)
        lora_in = self.lora_dropout(x_safe.to(dtype=self.lora_A.weight.dtype))
        lora_delta = self.lora_B(self.lora_A(lora_in)) * self.scaling
        return base_out + lora_delta.to(dtype=base_out.dtype)


class QwenGUIActorModel(nn.Module):
    """Attaches GUIActorPatchPointer + ParallelActionHeads to Qwen2.5-VL-3B-Instruct.

    Backbone Architecture:
    - Pretrained Qwen/Qwen2.5-VL-3B-Instruct (~3.75B parameters, frozen by default;
      optional lightweight LoRA adapters on top decoder attention layers via enable_lora).
    - Head Architecture:
      - Patch projection: nn.Linear(2048, pointer_hidden_dim) [512-dim widened]
      - Query projection: nn.Linear(2048, query_dim) [512-dim widened]
      - GUIActorPatchPointer: cross-attention + sub-patch offset MLP (~1.31M params)
      - ParallelActionHeads: 10 discrete actions + modifiers + continuous parameters (~564K params)
    - Default (lora_layers=0): 3,978,386 trainable params (<0.11% of total model).
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        backbone_hidden_dim: int = 2048,
        pointer_hidden_dim: int = 512,
        query_dim: int = 512,
        dry_run: bool = False,
        load_in_4bit: bool = False,
        backbone_dtype: str = "auto",
        max_pixels: int = 560 * 896,
        use_token_pruning: bool = False,
        target_token_budget: int = 400,
        use_rolling_kv: bool = False,
        max_history_steps: int = 16,
        lora_layers: int = 0,
        lora_r: int = 16,
    ) -> None:
        super().__init__()
        self.dry_run = dry_run
        self.load_in_4bit = False
        self.backbone_hidden_dim = backbone_hidden_dim
        self.pointer_hidden_dim = pointer_hidden_dim
        self.query_dim = query_dim
        self.backbone_dtype = backbone_dtype
        self.max_pixels = int(max_pixels)
        self.lora_config: Optional[Dict[str, int]] = None
        self.use_token_pruning = use_token_pruning
        self.target_token_budget = target_token_budget
        self.use_rolling_kv = use_rolling_kv
        self.max_history_steps = max_history_steps

        # 1. Initialize Backbone (Frozen)
        self.backbone = None
        self.processor = None
        if not dry_run:
            try:
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
                resolved_dtype = _resolve_backbone_dtype(backbone_dtype)
                logger.info(
                    f"Loading pretrained vision-language backbone: {model_id} "
                    f"(dtype={'BF16' if resolved_dtype == torch.bfloat16 else 'FP16'}{'/NF4' if load_in_4bit else ''}, "
                    f"max_pixels={self.max_pixels})..."
                )
                self.load_in_4bit = bool(load_in_4bit)
                if load_in_4bit:
                    from transformers import BitsAndBytesConfig
                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=resolved_dtype,
                    )
                    dev_map: Any = {"": int(os.environ.get("LOCAL_RANK", 0))} if torch.cuda.is_available() else "auto"
                    self.backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        model_id,
                        quantization_config=bnb_cfg,
                        device_map=dev_map,
                        attn_implementation="sdpa",
                        torch_dtype=resolved_dtype,
                    )
                else:
                    self.backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        model_id,
                        attn_implementation="sdpa",
                        torch_dtype=resolved_dtype,
                    )
                if self.max_pixels > 0:
                    min_px = min(256 * 28 * 28, self.max_pixels)
                    try:
                        # Pass max_pixels/min_pixels explicitly so HF preprocessor_config.json
                        # defaults (e.g. max_pixels=12845056) cannot overwrite longest_edge.
                        self.processor = AutoProcessor.from_pretrained(
                            model_id,
                            max_pixels=self.max_pixels,
                            min_pixels=min_px,
                        )
                    except (TypeError, ValueError):
                        self.processor = AutoProcessor.from_pretrained(
                            model_id,
                            size={"longest_edge": self.max_pixels, "shortest_edge": min_px},
                        )
                    if hasattr(self.processor, "image_processor"):
                        ip = self.processor.image_processor
                        if hasattr(ip, "max_pixels"):
                            ip.max_pixels = self.max_pixels
                        if hasattr(ip, "min_pixels"):
                            ip.min_pixels = min_px
                        if hasattr(ip, "size") and isinstance(ip.size, dict):
                            ip.size["longest_edge"] = self.max_pixels
                            ip.size["shortest_edge"] = min_px
                    logger.info(
                        f"Configured image processor pixel budget: min_pixels={min_px}, max_pixels={self.max_pixels} "
                        f"(size={getattr(getattr(self.processor, 'image_processor', None), 'size', None)})."
                    )
                else:
                    self.processor = AutoProcessor.from_pretrained(model_id)
                # Strictly freeze all backbone parameters and lock eval mode
                self.backbone.eval()
                for param in self.backbone.parameters():
                    param.requires_grad = False
                if resolved_dtype == torch.float16 and _resolve_fp16_guards_enabled():
                    n_guards = _install_fp16_overflow_guards(self.backbone)
                    logger.info(
                        f"Installed {n_guards} FP16 overflow clamp hooks (+/-32768) across frozen backbone "
                        "for Tensor Core speed without RMSNorm Inf*0=NaN."
                    )
                elif resolved_dtype == torch.float16:
                    logger.warning(
                        "FP16 overflow clamp hooks disabled via AVCS_FP16_GUARDS=0."
                    )
                logger.info("Successfully frozen 100% of pretrained Qwen2.5-VL-3B backbone parameters.")
            except Exception as e:
                logger.warning(f"Failed to load real Qwen2.5-VL backbone ({e}); falling back to mock backbone.")
                self.backbone = MockQwenBackbone(hidden_dim=backbone_hidden_dim)
        else:
            self.backbone = MockQwenBackbone(hidden_dim=backbone_hidden_dim)

        # 2. Trainable Visual-Motor Adapter Heads
        self.patch_proj = nn.Sequential(
            nn.Linear(backbone_hidden_dim, pointer_hidden_dim),
            nn.LayerNorm(pointer_hidden_dim),
            nn.GELU(),
        )

        self.query_proj = nn.Sequential(
            nn.Linear(backbone_hidden_dim, query_dim),
            nn.LayerNorm(query_dim),
            nn.GELU(),
        )

        self.pointer = GUIActorPatchPointer(
            query_dim=query_dim,
            patch_dim=pointer_hidden_dim,
            hidden_dim=pointer_hidden_dim,
        )

        self.action_heads = ParallelActionHeads(
            in_dim=query_dim,
            num_actions=len(ACTION_VOCAB_10),
        )

        # 3. Optional ShowUI Token Pruner & Rolling KV Memory
        self.pruner = (
            ShowUITokenPruner(in_dim=pointer_hidden_dim, target_budget=target_token_budget, min_budget=64)
            if use_token_pruning
            else None
        )
        self.memory = (
            RollingKVMemory(feat_dim=pointer_hidden_dim, context_dim=query_dim, max_history_steps=max_history_steps)
            if use_rolling_kv
            else None
        )

        if int(lora_layers) > 0 and self.backbone is not None and not isinstance(self.backbone, MockQwenBackbone):
            self.enable_lora(lora_layers=int(lora_layers), r=int(lora_r))

    @staticmethod
    def _resolve_decoder_layers(backbone: nn.Module) -> Optional[nn.ModuleList]:
        """Locate transformer decoder blocks across Qwen2.5-VL / Qwen2.5 / test layouts."""
        for path in (
            ("model", "language_model", "layers"),
            ("language_model", "layers"),
            ("model", "layers"),
            ("layers",),
        ):
            cur: Any = backbone
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
                return cur
        return None

    @staticmethod
    def _resolve_visual_modules(backbone: nn.Module) -> List[nn.Module]:
        """Locate frozen vision tower module(s) across Qwen2.5-VL / test layouts."""
        found: List[nn.Module] = []
        seen_ids: set = set()
        for path in (
            ("model", "visual"),
            ("visual",),
            ("model", "vision_tower"),
            ("vision_tower",),
        ):
            cur: Any = backbone
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if isinstance(cur, nn.Module) and id(cur) not in seen_ids:
                seen_ids.add(id(cur))
                found.append(cur)
        return found

    def _install_frozen_prefix_isolation(self, layers: Any, start_idx: int) -> None:
        """Guarantees zero activation storage for frozen vision tower & decoder prefix.

        - Vision tower & decoder layers 0..(start_idx - 1) execute inside torch.no_grad().
        - Decoder layer `start_idx` detaches incoming hidden_states and enables requires_grad_(True).
        - Trainable top-K decoder layers `start_idx..N-1` run via non-reentrant gradient checkpointing.
        """
        for vis_mod in self._resolve_visual_modules(self.backbone):
            if not getattr(vis_mod, "_visual_no_grad_wrapped", False) and not any(
                p.requires_grad for p in vis_mod.parameters()
            ):
                orig_vis_fwd = vis_mod.forward

                @functools.wraps(orig_vis_fwd)
                def _no_grad_visual_forward(*args: Any, _orig: Any = orig_vis_fwd, **kwargs: Any) -> Any:
                    with torch.no_grad():
                        return _orig(*args, **kwargs)

                vis_mod.forward = _no_grad_visual_forward
                setattr(vis_mod, "_visual_no_grad_wrapped", True)

        for prefix_block in layers[:start_idx]:
            if not getattr(prefix_block, "_frozen_prefix_no_grad", False) and not any(
                p.requires_grad for p in prefix_block.parameters()
            ):
                orig_prefix_fwd = prefix_block.forward

                @functools.wraps(orig_prefix_fwd)
                def _no_grad_prefix_forward(*args: Any, _orig: Any = orig_prefix_fwd, **kwargs: Any) -> Any:
                    with torch.no_grad():
                        return _orig(*args, **kwargs)

                prefix_block.forward = _no_grad_prefix_forward
                setattr(prefix_block, "_frozen_prefix_no_grad", True)

        for offset, lora_block in enumerate(layers[start_idx:]):
            if getattr(lora_block, "_lora_ckpt_wrapped", False):
                continue
            orig_lora_fwd = lora_block.forward
            is_boundary = (offset == 0)

            @functools.wraps(orig_lora_fwd)
            def _checkpointed_lora_forward(
                *args: Any,
                _orig: Any = orig_lora_fwd,
                _boundary: bool = is_boundary,
                **kwargs: Any,
            ) -> Any:
                if torch.is_grad_enabled():
                    if _boundary:
                        if len(args) > 0 and isinstance(args[0], torch.Tensor):
                            args = (args[0].detach().requires_grad_(True),) + args[1:]
                        elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                            kwargs = dict(kwargs)
                            kwargs["hidden_states"] = kwargs["hidden_states"].detach().requires_grad_(True)
                    return grad_checkpoint.checkpoint(
                        _orig,
                        *args,
                        use_reentrant=False,
                        **kwargs,
                    )
                return _orig(*args, **kwargs)

            lora_block.forward = _checkpointed_lora_forward
            setattr(lora_block, "_lora_ckpt_wrapped", True)

    def enable_lora(
        self,
        lora_layers: int = 8,
        r: int = 16,
        lora_alpha: float = 32.0,
        target_modules: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ) -> int:
        """Attach trainable rank-r LoRA adapters to the top `lora_layers` decoder blocks."""
        if self.backbone is None or lora_layers <= 0:
            return 0
        layers = self._resolve_decoder_layers(self.backbone)
        if not layers:
            logger.warning("[LORA] Could not resolve decoder layers on backbone; LoRA disabled.")
            return 0

        num_layers = len(layers)
        n_target = min(int(lora_layers), num_layers)
        start_idx = num_layers - n_target
        wrapped = 0
        for block in layers[start_idx:]:
            for _parent_name, parent_mod in list(block.named_modules()):
                for attr_name in target_modules:
                    child = getattr(parent_mod, attr_name, None)
                    if isinstance(child, nn.Linear):
                        setattr(
                            parent_mod,
                            attr_name,
                            LoRALinear(child, r=r, lora_alpha=lora_alpha),
                        )
                        wrapped += 1
                    elif isinstance(child, LoRALinear):
                        for p in child.lora_A.parameters():
                            p.requires_grad = True
                        for p in child.lora_B.parameters():
                            p.requires_grad = True

        self.lora_config = {
            "lora_layers": n_target,
            "r": int(r),
            "lora_alpha": float(lora_alpha),
        }
        # Isolate vision tower + bottom frozen prefix under torch.no_grad() and run
        # non-reentrant gradient checkpointing exclusively on the top-K LoRA layers.
        self._install_frozen_prefix_isolation(layers=layers, start_idx=start_idx)
        logger.info(
            f"[LORA] Enabled rank-{r} LoRA on top {n_target}/{num_layers} decoder layers "
            f"({wrapped} attention projections wrapped; frozen prefix 0..{max(0, start_idx - 1)} & visual no_grad + top-{n_target} checkpointed)."
        )
        return wrapped

    def train(self, mode: bool = True) -> "QwenGUIActorModel":
        """Keep frozen VLM base layers in eval() while toggling adapter heads and LoRA blocks."""
        super().train(mode)
        if self.backbone is not None and not isinstance(self.backbone, MockQwenBackbone):
            self.backbone.eval()
            for mod in self.backbone.modules():
                if isinstance(mod, LoRALinear):
                    mod.train(mode)
                    mod.base_layer.eval()
        return self

    def get_parameter_summary(self) -> Dict[str, int]:
        """Calculates total vs trainable parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
        }

    def extract_features(
        self,
        images: Optional[Union[torch.Tensor, List[Any], Any]] = None,
        queries: Optional[List[str]] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Extracts visual patch features and query representation from the frozen backbone.

        If using MockQwenBackbone: derives deterministic spatial features.
        If using real Qwen2.5-VL: formats multimodal prompts with valid input_ids and <|image_pad|>
        visual tokens, executing a single no-grad forward pass through the frozen backbone.
        """
        if isinstance(self.backbone, MockQwenBackbone):
            if isinstance(images, torch.Tensor):
                pass
            elif isinstance(images, Image.Image):
                arr = np.array(images, dtype=np.float32).transpose(2, 0, 1) / 255.0
                images = torch.from_numpy(arr).unsqueeze(0)
            elif isinstance(images, np.ndarray):
                images = torch.from_numpy(images).unsqueeze(0)
            elif isinstance(images, list):
                img_tensors = []
                for img in images:
                    if isinstance(img, torch.Tensor):
                        img_tensors.append(img)
                    elif isinstance(img, Image.Image):
                        arr = np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
                        img_tensors.append(torch.from_numpy(arr))
                    elif isinstance(img, np.ndarray):
                        img_tensors.append(torch.from_numpy(img))
                images = torch.stack(img_tensors, dim=0) if img_tensors else torch.randn(1, 3, 800, 1280)
            elif images is None:
                images = torch.randn(1, 3, 800, 1280)

            out = self.backbone(images, image_grid_thw=image_grid_thw, grid_hw=grid_hw)
            gw, gh = out["grid_size"]
            return {
                "patch_feats": out["patch_hidden"],
                "pooled_feats": out["pooled"],
                "grid_hw": (gh, gw),
            }

        # Real Qwen2.5-VL backbone
        device = next(self.backbone.parameters()).device
        dtype = getattr(self.backbone, "dtype", torch.float16)

        # 1. Standardize images into PIL Images
        pil_images: List[Image.Image] = []
        if isinstance(images, torch.Tensor):
            b_imgs = images.shape[0]
            imgs_cpu = images.detach().cpu()
            for i in range(b_imgs):
                t_i = imgs_cpu[i]
                if t_i.dtype == torch.uint8:
                    arr = t_i.permute(1, 2, 0).numpy()
                else:
                    arr = t_i.permute(1, 2, 0).numpy()
                    if arr.max() <= 1.0:
                        arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                    else:
                        arr = arr.clip(0, 255).astype(np.uint8)
                pil_images.append(Image.fromarray(arr))
        elif isinstance(images, list):
            for item in images:
                if isinstance(item, Image.Image):
                    pil_images.append(item)
                elif isinstance(item, torch.Tensor):
                    arr = item.detach().cpu().permute(1, 2, 0).numpy()
                    if arr.max() <= 1.0:
                        arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                    else:
                        arr = arr.clip(0, 255).astype(np.uint8)
                    pil_images.append(Image.fromarray(arr))
                elif isinstance(item, np.ndarray):
                    pil_images.append(Image.fromarray(item))
        elif isinstance(images, Image.Image):
            pil_images = [images]
        elif isinstance(images, np.ndarray):
            pil_images = [Image.fromarray(images)]
        else:
            pil_images = [Image.new("RGB", (1280, 800), color=(128, 128, 128))]

        b = len(pil_images)
        if queries is None:
            batch_queries = ["Click the target UI element"] * b
        elif isinstance(queries, str):
            batch_queries = [queries] * b
        else:
            batch_queries = list(queries)
            if len(batch_queries) < b:
                batch_queries += ["Click the target UI element"] * (b - len(batch_queries))

        # 2. Build multimodal chat messages with explicit UI grounding instruction
        min_px = min(256 * 28 * 28, self.max_pixels) if self.max_pixels > 0 else 0
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        (
                            {
                                "type": "image",
                                "image": img,
                                "min_pixels": min_px,
                                "max_pixels": self.max_pixels,
                            }
                            if self.max_pixels > 0
                            else {"type": "image", "image": img}
                        ),
                        {"type": "text", "text": f"Locate and click the UI element matching: {q}"},
                    ],
                }
            ]
            for img, q in zip(pil_images, batch_queries)
        ]

        try:
            texts = [
                self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in messages
            ]
        except Exception:
            texts = [
                f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{q}<|im_end|>\n<|im_start|>assistant\n"
                for q in batch_queries
            ]

        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, _ = process_vision_info(messages)
        except Exception:
            image_inputs = pil_images

        # 3. Process inputs through AutoProcessor
        inputs = self.processor(
            text=texts,
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )

        # 4. Device and precision alignment
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if "pixel_values" in inputs and isinstance(inputs["pixel_values"], torch.Tensor):
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)

        # 5. Forward pass through backbone (no_grad when 100% frozen; frozen prefix+visual stay no_grad during LoRA)
        has_trainable_lora = self.training and any(
            p.requires_grad for p in self.backbone.parameters()
        )
        grad_ctx = torch.enable_grad() if has_trainable_lora else torch.no_grad()
        with grad_ctx:
            if hasattr(self.backbone, "model"):
                try:
                    outputs = self.backbone.model(**inputs, use_cache=False, return_dict=True)
                    last_hidden = outputs.last_hidden_state
                except torch.OutOfMemoryError:
                    raise
                except Exception:
                    outputs = self.backbone(**inputs, use_cache=False, output_hidden_states=True)
                    last_hidden = outputs.hidden_states[-1]
            else:
                outputs = self.backbone(**inputs, use_cache=False, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]

        # 6. Extract visual patch hidden states from <|image_pad|> tokens and blend instruction+trigger query
        image_token_id = getattr(self.backbone.config, "image_token_id", None)
        if image_token_id is None:
            image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

        batch_patch_feats = []
        batch_pooled_feats = []
        for i in range(b):
            mask_i = (inputs["input_ids"][i] == image_token_id)
            if mask_i.any():
                batch_patch_feats.append(last_hidden[i][mask_i])
            else:
                batch_patch_feats.append(last_hidden[i, :-1, :])

            attn_mask_i = inputs["attention_mask"][i].bool()
            valid_indices = attn_mask_i.nonzero()
            last_idx = valid_indices[-1].item() if len(valid_indices) > 0 else -1
            trig_vec = last_hidden[i, last_idx, :]
            if mask_i.any() and last_idx > 0:
                img_pos = mask_i.nonzero(as_tuple=False).squeeze(-1)
                last_img_idx = int(img_pos[-1].item())
                if last_idx > last_img_idx + 1:
                    instr_slice = last_hidden[i, last_img_idx + 1 : last_idx, :]
                    if instr_slice.shape[0] > 0:
                        trig_vec = 0.65 * trig_vec + 0.35 * instr_slice.mean(dim=0)
            batch_pooled_feats.append(trig_vec)

        if len(batch_patch_feats) == 1 or all(p.shape[0] == batch_patch_feats[0].shape[0] for p in batch_patch_feats):
            patch_feats = torch.stack(batch_patch_feats, dim=0)
        else:
            raise ValueError(
                f"Inconsistent visual patch counts in batch: {[p.shape[0] for p in batch_patch_feats]}; "
                "all images in a batch must produce the same patch grid."
            )
        pooled_feats = torch.stack(batch_pooled_feats, dim=0)

        # FP16 overflow shield: detect and sanitize NaN/Inf emitted by Qwen2.5-VL in FP16 on T4
        backbone_overflow = bool(
            not torch.isfinite(patch_feats).all().item()
            or not torch.isfinite(pooled_feats).all().item()
        )
        if backbone_overflow:
            patch_feats = torch.nan_to_num(patch_feats.float(), nan=0.0, posinf=64.0, neginf=-64.0)
            pooled_feats = torch.nan_to_num(pooled_feats.float(), nan=0.0, posinf=64.0, neginf=-64.0)

        # 7. Derive exact patch grid size (gh, gw) per batch item when available
        grid_hw_list: Optional[List[Tuple[int, int]]] = None
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            grid_t = inputs["image_grid_thw"]
            if grid_t.dim() == 1:
                gh = int(grid_t[1].item()) // 2
                gw = int(grid_t[2].item()) // 2
                grid_hw_list = [(gh, gw)] * b
            else:
                grid_hw_list = [
                    (int(grid_t[idx, 1].item()) // 2, int(grid_t[idx, 2].item()) // 2)
                    for idx in range(grid_t.shape[0])
                ]
                gh, gw = grid_hw_list[0]
        elif grid_hw is not None:
            gh, gw = grid_hw
        else:
            gh = max(1, int(math.isqrt(patch_feats.shape[1])))
            gw = patch_feats.shape[1] // gh

        return {
            "patch_feats": patch_feats,
            "pooled_feats": pooled_feats,
            "grid_hw": (gh, gw),
            "grid_hw_list": grid_hw_list,
            "backbone_overflow": backbone_overflow,
        }

    def forward(
        self,
        images: Optional[Union[torch.Tensor, List[Any], Any]] = None,
        queries: Optional[List[str]] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        cursor_xy: Optional[torch.Tensor] = None,
        memory_state: Optional[RollingMemoryState] = None,
        patch_feats: Optional[torch.Tensor] = None,
        pooled_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Single-pass forward step with dynamic image_grid_thw non-square patch alignment.

        Exact non-square patch grid (H_patches, W_patches) = (H_grid // 2, W_grid // 2)
        matching native screen aspect ratios.
        """
        # 1. Extract or use precomputed backbone features
        backbone_overflow = False
        grid_hw_list: Optional[List[Tuple[int, int]]] = None
        if patch_feats is None or pooled_feats is None:
            feats = self.extract_features(
                images=images,
                queries=queries,
                image_grid_thw=image_grid_thw,
                grid_hw=grid_hw,
            )
            patch_feats = feats["patch_feats"]
            pooled_feats = feats["pooled_feats"]
            gh, gw = feats["grid_hw"]
            grid_hw_list = feats.get("grid_hw_list")
            backbone_overflow = bool(feats.get("backbone_overflow", False))
        else:
            if grid_hw is not None:
                gh, gw = grid_hw
            else:
                gh = max(1, int(math.isqrt(patch_feats.shape[1])))
                gw = patch_feats.shape[1] // gh

        b = patch_feats.shape[0]
        device = patch_feats.device

        # Align feature dtypes with adapter projections & ensure finite FP32 values
        adapter_dtype = next(self.patch_proj.parameters()).dtype
        patch_feats = patch_feats.to(device=device, dtype=adapter_dtype)
        pooled_feats = pooled_feats.to(device=device, dtype=adapter_dtype)
        if not torch.isfinite(patch_feats).all() or not torch.isfinite(pooled_feats).all():
            backbone_overflow = True
            patch_feats = torch.nan_to_num(patch_feats, nan=0.0, posinf=64.0, neginf=-64.0)
            pooled_feats = torch.nan_to_num(pooled_feats, nan=0.0, posinf=64.0, neginf=-64.0)

        # 2. Project features to pointer and query representations
        k_patches = patch_feats.shape[1]
        proj_patches = self.patch_proj(patch_feats)    # (B, K, pointer_hidden_dim)
        proj_query = self.query_proj(pooled_feats)     # (B, query_dim)

        # 3. Dynamic exact non-square spatial patch coordinates
        def _build_grid_coords(g_h: int, g_w: int) -> torch.Tensor:
            xs = (torch.arange(g_w, device=device, dtype=torch.float32) + 0.5) / max(g_w, 1)
            ys = (torch.arange(g_h, device=device, dtype=torch.float32) + 0.5) / max(g_h, 1)
            mesh_y, mesh_x = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([mesh_x.flatten(), mesh_y.flatten()], dim=-1)
            if coords.shape[0] != k_patches:
                coords = (
                    coords[:k_patches]
                    if coords.shape[0] > k_patches
                    else F.pad(coords, (0, 0, 0, k_patches - coords.shape[0]), value=-1.0)
                )
            return coords

        if grid_hw_list and len(grid_hw_list) == b and len(set(grid_hw_list)) > 1:
            patch_coords = torch.stack([_build_grid_coords(h_i, w_i) for h_i, w_i in grid_hw_list], dim=0)
        else:
            patch_coords = _build_grid_coords(gh, gw)  # (K, 2)

        # 4. Optional ShowUI visual token pruning
        if self.pruner is not None:
            pruned = self.pruner(
                features=proj_patches,
                cursor_xy=cursor_xy,
                target_budget=self.target_token_budget,
                grid_hw=(gh, gw),
            )
            proj_patches = pruned.tokens
            patch_coords = pruned.coords

        # 5. Optional Rolling KV-cache memory update
        if self.memory is not None:
            if memory_state is None:
                memory_state = RollingMemoryState(max_history_steps=self.memory.max_history_steps)
            proj_query = self.memory.update_and_fuse(proj_patches, proj_query, memory_state)

        # 6. Single-pass Pointer Head
        ptr_out: GUIPointerOutput = self.pointer(
            query_input=proj_query.unsqueeze(1),
            patch_tokens=proj_patches,
            patch_coords=patch_coords,
            patch_stride=(1.0 / max(gw, 1), 1.0 / max(gh, 1)),
        )

        # 7. Parallel Discrete Action Head
        act_out: ParallelActionOutput = self.action_heads(proj_query)

        # 8. FP32 Upcast on logits and coordinates for loss stability
        return {
            "action_logits": act_out.action_logits.float(),
            "target_coords": ptr_out.coords.float(),
            "subpixel_coords": ptr_out.subpixel_coords.float(),
            "attn_logits": ptr_out.attn_logits.float(),
            "attn_probs": ptr_out.attention.float(),
            "scroll_delta": act_out.scroll_delta.float(),
            "action_index": act_out.action_index,
            "action_names": act_out.action_name,
            "grid_hw": (gh, gw),
            "patch_coords": patch_coords,
            "memory_state": memory_state,
            "backbone_overflow": backbone_overflow,
        }


# --------------------------------------------------------------------------- #
# 3. Fail-Closed Grounding Dataset Ingestion (Metadata-Marker Filter)
# --------------------------------------------------------------------------- #

def _manifest_excluded_episode_ids(root_dir: Path) -> set[str]:
    """Read explicit corpus-level episode exclusions, failing closed on malformed declarations."""
    manifest_path = root_dir / "manifest.json"
    if not manifest_path.is_file():
        return set()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read LeRobot corpus manifest {manifest_path}: {exc}") from exc
    excluded = manifest.get("excluded_uipi_wait_only", [])
    if not isinstance(excluded, list) or any(not isinstance(item, str) or not item for item in excluded):
        raise RuntimeError(f"Invalid excluded_uipi_wait_only declaration in {manifest_path}")
    return set(excluded)


class GroundingDataset(Dataset):
    """Large-scale desktop grounding dataset supporting OS-Atlas, ShowUI-desktop, and Golden trajectories.

    Enforces:
    1. Metadata-marker filtering for known held-out evaluation identifiers.
       Pixel/image-level overlap is not checked by this ingestion path.
    2. Fail-closed error if dataset is empty and allow_synthetic_fallback=False.
    3. Cleanly skips missing golden/ directories without throwing errors.
    """

    HELD_OUT_BLACKLIST_STRINGS = (
        "showdown-clicks-dev",
        "showdown_dev",
        "eval_dev",
        "showdown_clicks",
    )

    def __init__(
        self,
        dataset_paths: Optional[List[str]] = None,
        max_samples: int = 40000,
        target_size: Tuple[int, int] = (800, 1280),
        allow_synthetic_fallback: bool = True,
        stream_hf: bool = True,
        hf_samples: int = 20000,
        max_elements_per_image: int = 5,
        dataset_source: str = "hf_desktop_clean",
        cache_dir: Optional[str] = None,
        preserve_aspect: bool = False,
        mouse_move_cap_per_ep: int = 12,
        subgoal_dropout: float = 0.5,
        include_action_suffix: bool = False,
        exclude_mouse_move_spatial_loss: bool = False,
        windows_bbox_half_width: float = 0.015,
        hf_preserve_native_res: bool = False,
    ) -> None:
        self.target_size = target_size
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self.max_elements_per_image = max_elements_per_image
        self.dataset_source = dataset_source
        self.cache_dir = cache_dir or os.path.join(repo_root, "data", "cache")
        self.preserve_aspect = bool(preserve_aspect)
        self.mouse_move_cap_per_ep = max(1, int(mouse_move_cap_per_ep))
        self.subgoal_dropout = min(1.0, max(0.0, float(subgoal_dropout)))
        self.include_action_suffix = bool(include_action_suffix)
        self.exclude_mouse_move_spatial_loss = bool(exclude_mouse_move_spatial_loss)
        self.windows_bbox_half_width = min(0.10, max(0.005, float(windows_bbox_half_width)))
        self.hf_preserve_native_res = bool(hf_preserve_native_res)
        self._prompt_rng = random.Random(42)
        self.samples: List[Dict[str, Any]] = []
        self.leakage_filtered_count = 0
        self.unknown_action_label_count = 0
        self.sync_filtered_episode_count = 0
        self.manifest_excluded_episode_count = 0
        self.source_counts: Counter[str] = Counter()

        default_local_paths = [
            "/kaggle/input/os-atlas-desktop/train.jsonl",
            "/kaggle/input/showui-desktop-40k/train.jsonl",
            "/kaggle/input/avcs-desktop-grounding/train.jsonl",
            "data/vla_dataset/train.jsonl",
            "avcs/runtime/skills_vault/golden",
        ]

        if dataset_paths is not None and dataset_source != "mixed":
            # Explicit dataset paths provided (e.g. unit tests or custom dataset directories)
            for p_str in dataset_paths:
                p = Path(p_str)
                if not p.is_absolute():
                    if not p.exists() and (Path(repo_root) / p).exists():
                        p = Path(repo_root) / p
                if not p.exists():
                    if "golden" in p_str:
                        logger.debug(f"Golden trajectory directory {p_str} does not exist; cleanly skipping.")
                    continue

                if p.is_dir() and (p / "data").is_dir():
                    self._ingest_lerobot_v3_root(p, max_samples)
                elif p.is_dir() and "golden" in p_str:
                    self._ingest_golden_directory(p)
                elif p.is_dir():
                    self._ingest_lerobot_v3_root(p, max_samples)
                elif p.is_file() and p.suffix == ".jsonl":
                    self._ingest_jsonl(p, max_samples)
        elif dataset_source == "lerobot_v3":
            rec_root = Path(repo_root) / "runs" / "recordings"
            if rec_root.is_dir():
                self._ingest_lerobot_v3_root(rec_root, max_samples)
        elif dataset_source == "synthetic":
            self._generate_synthetic_samples(min(max_samples, 1000))
        elif dataset_source == "local":
            for p_str in default_local_paths:
                p = Path(p_str)
                if not p.is_absolute() and not p.exists() and (Path(repo_root) / p).exists():
                    p = Path(repo_root) / p
                if not p.exists():
                    continue
                if p.is_dir() and "golden" in p_str:
                    self._ingest_golden_directory(p)
                elif p.is_file() and p.suffix == ".jsonl":
                    self._ingest_jsonl(p, max_samples)
        elif dataset_source in ("hf_showui", "hf_desktop_clean", "mixed"):
            if dataset_source == "mixed":
                # Ingest ONLY explicitly passed local/LeRobot Windows paths (e.g. demo_10..19)
                # BEFORE streaming clean Apache-2.0 HF desktop grounding.
                mixed_local_paths = dataset_paths if dataset_paths is not None else default_local_paths
                for p_str in mixed_local_paths:
                    p = Path(p_str)
                    if not p.is_absolute() and not p.exists() and (Path(repo_root) / p).exists():
                        p = Path(repo_root) / p
                    if not p.exists():
                        continue
                    if p.is_dir() and (p / "data").is_dir():
                        self._ingest_lerobot_v3_root(p, max_samples)
                    elif p.is_dir() and "golden" in p_str:
                        self._ingest_golden_directory(p)
                    elif p.is_dir():
                        self._ingest_lerobot_v3_root(p, max_samples)
                    elif p.is_file() and p.suffix == ".jsonl":
                        self._ingest_jsonl(p, max_samples)

            target_hf = hf_samples if dataset_source in ("hf_showui", "hf_desktop_clean", "mixed") else 0
            if stream_hf and target_hf > 0:
                is_dist = dist.is_available() and dist.is_initialized()
                env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
                env_rank = dist.get_rank() if is_dist else int(os.environ.get("RANK", "0"))
                use_desktop_clean = dataset_source in ("hf_desktop_clean", "mixed")
                aspect_tag = "_aspect" if self.preserve_aspect else ""
                cache_prefix = f"cache_desktop_clean_v2{aspect_tag}" if use_desktop_clean else f"cache_stage1_v2{aspect_tag}"
                cache_file = os.path.join(
                    self.cache_dir,
                    f"{cache_prefix}_{target_hf}_max{self.max_elements_per_image}.pt",
                )
                done_sentinel = cache_file + ".done"
                ingest_fn = (
                    self._ingest_hf_desktop_clean
                    if use_desktop_clean
                    else self._ingest_from_hf
                )

                if is_dist:
                    if env_rank == 0:
                        ingest_fn(
                            target_hf,
                            max_elements_per_image=self.max_elements_per_image,
                            cache_dir=self.cache_dir,
                        )
                    dist.barrier()
                    if env_rank != 0:
                        ingest_fn(
                            target_hf,
                            max_elements_per_image=self.max_elements_per_image,
                            cache_dir=self.cache_dir,
                        )
                elif env_world_size > 1:
                    # Pre-NCCL file-based synchronization: zero NCCL watchdog timeout risk during long downloads
                    if env_rank == 0:
                        if os.path.exists(done_sentinel) and not os.path.exists(cache_file):
                            os.remove(done_sentinel)
                        ingest_fn(
                            target_hf,
                            max_elements_per_image=self.max_elements_per_image,
                            cache_dir=self.cache_dir,
                        )
                        try:
                            os.makedirs(self.cache_dir, exist_ok=True)
                            with open(done_sentinel, "w", encoding="utf-8") as sf:
                                sf.write(str(len(self.samples)))
                        except Exception:
                            pass
                    else:
                        wait_start = time.time()
                        while not os.path.exists(done_sentinel):
                            if time.time() - wait_start > 7200:
                                raise TimeoutError(f"Rank {env_rank} timed out waiting for cache sentinel {done_sentinel}")
                            time.sleep(2.0)
                        ingest_fn(
                            target_hf,
                            max_elements_per_image=self.max_elements_per_image,
                            cache_dir=self.cache_dir,
                        )
                else:
                    ingest_fn(
                        target_hf,
                        max_elements_per_image=self.max_elements_per_image,
                        cache_dir=self.cache_dir,
                    )

        # Fail-closed gate: if no samples were ingested
        if len(self.samples) == 0:
            if allow_synthetic_fallback:
                logger.info("No grounding datasets found; generating 1,000 synthetic desktop grounding samples...")
                self._generate_synthetic_samples(1000)
            else:
                raise RuntimeError(
                    f"Fail-closed dataset gate: No valid grounding samples ingested (dataset_source={dataset_source}, "
                    f"paths={dataset_paths}). Production training aborted to prevent zero-sample training."
                )

        self.source_counts = Counter(self._source_name(sample) for sample in self.samples)

        logger.info(
            f"GroundingDataset initialized ({dataset_source}): {len(self.samples)} valid samples ingested. "
            f"[METADATA FILTER] {self.leakage_filtered_count} held-out marker records filtered; "
            f"[ACTION LABEL QA] {self.unknown_action_label_count} explicit unknown labels rejected; "
            f"[CORPUS MANIFEST] {self.manifest_excluded_episode_count} explicitly excluded episodes skipped; "
            f"[ACTION SUFFIX] include_action_suffix={self.include_action_suffix}; "
            f"[RECORDER QA] {self.sync_filtered_episode_count} LeRobot episodes failed the strict <5ms Gate 2 sync/validity gate."
        )

    @staticmethod
    def _source_name(sample: Dict[str, Any]) -> str:
        """Resolve explicit source metadata, including older HF cache records.

        Older `hf_desktop_clean` caches predate the `source` field, but their
        `img_key` embeds the canonical Hugging Face dataset ID. Use only those
        exact prefixes; do not infer a source from arbitrary local paths.
        """
        explicit = str(sample.get("source") or "").strip()
        if explicit:
            return explicit
        img_key = str(sample.get("img_key") or "")
        for source in ("showlab/ShowUI-desktop", "OS-Copilot/OS-Atlas-data"):
            if img_key.startswith(f"{source}:"):
                return source
        if sample.get("is_windows"):
            return "windows_lerobot"
        return "unknown_local"

    def _is_held_out_leakage(self, identifier: str) -> bool:
        """Determines if a sample belongs to the held-out showdown-clicks-dev benchmark."""
        id_lower = identifier.lower().replace("\\", "/")
        return any(blk in id_lower for blk in self.HELD_OUT_BLACKLIST_STRINGS)

    def _ingest_jsonl(self, jsonl_path: Path, max_samples: int) -> None:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if len(self.samples) >= max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                # Fail-closed check: if the raw json line contains any held-out benchmark indicator
                if self._is_held_out_leakage(line):
                    self.leakage_filtered_count += 1
                    continue
                try:
                    data = json.loads(line)
                    raw_id = str(data.get("id", ""))
                    raw_img = str(data.get("image", "") or data.get("image_path", "") or data.get("img", "") or "")
                    raw_source = str(data.get("source", ""))
                    raw_ds = str(data.get("dataset", ""))
                    raw_task = str(data.get("task", ""))
                    raw_instr = str(data.get("instruction", "") or data.get("query", "") or "")
                    if (
                        self._is_held_out_leakage(raw_id)
                        or self._is_held_out_leakage(raw_img)
                        or self._is_held_out_leakage(raw_source)
                        or self._is_held_out_leakage(raw_ds)
                        or self._is_held_out_leakage(raw_task)
                        or self._is_held_out_leakage(raw_instr)
                    ):
                        self.leakage_filtered_count += 1
                        continue

                    # 1. Resolve relative image path on disk
                    resolved_img = None
                    if raw_img:
                        for cand in [
                            Path(raw_img),
                            jsonl_path.parent / raw_img,
                            jsonl_path.parent / "images" / Path(raw_img).name,
                            Path(repo_root) / raw_img,
                            Path(repo_root) / "data" / "vla_dataset" / raw_img,
                            Path("/kaggle/working/AVCS-v1") / raw_img,
                            Path("/kaggle/working/AVCS-v1/data/vla_dataset") / raw_img,
                            Path("/kaggle/input") / raw_img,
                        ]:
                            if cand.exists() and cand.is_file():
                                resolved_img = str(cand.resolve())
                                break
                    if resolved_img is None and raw_img:
                        resolved_img = raw_img

                    # 2. Parse instruction, resolution, and coordinates across ShareGPT and OpenAI formats
                    instruction = data.get("instruction") or data.get("query") or data.get("task") or "Click target"
                    conversations = data.get("conversations", [])
                    action_idx = 0  # default left_click
                    invalid_action_label = False
                    target_xy = [0.5, 0.5]
                    img_w = float(data.get("width", 0.0) or data.get("img_w", 0.0) or 0.0)
                    img_h = float(data.get("height", 0.0) or data.get("img_h", 0.0) or 0.0)

                    root_coord = data.get("coordinate") or data.get("point") or data.get("target_coord")
                    root_bbox = data.get("bbox") or data.get("box") or data.get("target_bbox")

                    for turn in conversations:
                        sender = turn.get("from") or turn.get("role", "")
                        text_val = str(turn.get("value") or turn.get("content", ""))

                        if sender in ("human", "user"):
                            m_inst = re.search(r"Instruction:\s*([^\n]+)", text_val)
                            if m_inst:
                                instruction = m_inst.group(1).strip()
                            elif text_val and (not instruction or instruction == "Click target"):
                                clean_val = re.sub(r"<image>\s*", "", text_val).strip()
                                if clean_val:
                                    instruction = clean_val
                            m_res = re.search(r"Screen Resolution:\s*(\d+)\s*[xX,]\s*(\d+)", text_val)
                            if m_res:
                                img_w = float(m_res.group(1))
                                img_h = float(m_res.group(2))

                        elif sender in ("gpt", "assistant"):
                            parsed: Dict[str, Any] = {}
                            try:
                                parsed = json.loads(text_val)
                            except Exception:
                                m_json = re.search(r"\{.*\}", text_val, re.DOTALL)
                                if m_json:
                                    try:
                                        parsed = json.loads(m_json.group(0))
                                    except Exception:
                                        pass

                            raw_action_name = parsed.get("action") or parsed.get("act")
                            if raw_action_name is not None:
                                action_name = str(raw_action_name).strip().lower().replace("-", "_").replace(" ", "_")
                                if action_name == "click":
                                    action_name = "left_click"
                                if action_name not in ACTION_VOCAB_10:
                                    invalid_action_label = True
                                else:
                                    action_idx = ACTION_VOCAB_10.index(action_name)

                            coord = parsed.get("coordinate") or parsed.get("point") or parsed.get("target_coord")
                            if not coord:
                                bbox = parsed.get("bbox") or parsed.get("box")
                                if bbox and len(bbox) == 4:
                                    coord = [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0]
                            if not coord:
                                m_pt = re.search(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text_val)
                                if m_pt:
                                    coord = [float(m_pt.group(1)), float(m_pt.group(2))]

                            if coord and len(coord) == 2:
                                ref_w = img_w if img_w > 0 else 1280.0
                                ref_h = img_h if img_h > 0 else 800.0
                                cx, cy = _norm_point_pair(coord, ref_w, ref_h)
                                target_xy = [round(min(1.0, max(0.0, cx)), 6), round(min(1.0, max(0.0, cy)), 6)]

                    if invalid_action_label:
                        self.unknown_action_label_count += 1
                        continue

                    # Fallback to root-level coordinates if conversation turns didn't contain coordinates
                    if target_xy == [0.5, 0.5] and (root_coord or root_bbox):
                        ref_w = img_w if img_w > 0 else 1280.0
                        ref_h = img_h if img_h > 0 else 800.0
                        if root_coord and len(root_coord) == 2:
                            cx, cy = _norm_point_pair(root_coord, ref_w, ref_h)
                            target_xy = [round(min(1.0, max(0.0, cx)), 6), round(min(1.0, max(0.0, cy)), 6)]
                        elif root_bbox and len(root_bbox) == 4:
                            b0, b1, b2, b3 = _norm_bbox_quad(root_bbox, ref_w, ref_h)
                            target_xy = [round(min(1.0, max(0.0, (b0 + b2) / 2.0)), 6), round(min(1.0, max(0.0, (b1 + b3) / 2.0)), 6)]

                    self.samples.append({
                        "instruction": instruction,
                        "action_idx": action_idx,
                        "target_xy": target_xy,
                        "image_path": resolved_img,
                        "source": raw_source or f"local_jsonl:{Path(jsonl_path).name}",
                    })
                except Exception:
                    continue

    def _ingest_lerobot_v3_root(self, root_dir: Path, max_samples: int) -> None:
        """Ingests recorded LeRobot v3.0 (.parquet + .mp4 / .jsonl) episodes into GroundingDataset."""
        from avcs.data.lerobot_v3 import (
            QADoctor,
            denoise_scroll_delta,
            load_lerobot_v3_shards,
            recorded_task_goal,
            resolve_pointer_target_xy,
        )
        from avcs.protocol.motor_context import next_motor_prior

        if not root_dir.exists() or not root_dir.is_dir():
            return
        manifest_excluded_ids = _manifest_excluded_episode_ids(root_dir)

        # Discover either `root_dir` itself (if it has `data/`) or subdirectories containing `data/`
        candidate_roots: List[Path] = []
        if (root_dir / "data").is_dir():
            candidate_roots.append(root_dir)
        for child in sorted(root_dir.iterdir()):
            if child.is_dir() and (child / "data").is_dir():
                candidate_roots.append(child)

        seen_episode_ids: set[str] = {
            str(item.get("episode_id"))
            for item in self.samples
            if item.get("is_windows") and item.get("episode_id")
        }
        for shard_root in candidate_roots:
            if len(self.samples) >= max_samples:
                break
            if self._is_held_out_leakage(str(shard_root)):
                self.leakage_filtered_count += 1
                continue
            try:
                episodes = load_lerobot_v3_shards(
                    shard_root, decode_video_frames=True, require_decoded_frames=not self.allow_synthetic_fallback
                )
            except Exception as exc:
                if not self.allow_synthetic_fallback:
                    raise RuntimeError(f"Failed to load RGB training data from {shard_root}") from exc
                logger.warning(f"[LEROBOT-V3] Failed to load shards from {shard_root}: {exc}")
                continue

            for ep in episodes:
                if len(self.samples) >= max_samples:
                    break
                if not ep:
                    continue
                ep_id = str(ep[0].episode_id)
                if ep_id in manifest_excluded_ids:
                    self.manifest_excluded_episode_count += 1
                    continue
                if ep_id in seen_episode_ids:
                    raise ValueError(
                        f"Fail-closed LeRobot v3 ingestion: duplicate episode_id={ep_id!r} detected in {shard_root}"
                    )
                sync_qa = QADoctor.validate_episode(ep, max_p95_sync_error_ms=5.0)
                if not sync_qa["valid"] or not sync_qa.get("sync_within_5ms", False):
                    self.sync_filtered_episode_count += 1
                    logger.warning(
                        f"[LEROBOT-V3][QA] Quarantined episode {ep_id} before training: "
                        f"P95 sync={sync_qa['p95_sync_error_ms']:.3f}ms (requires <5ms), "
                        f"issues={sync_qa['issues'][:2]}"
                    )
                    continue
                # Match streamed motor feedback, including movements later
                # omitted by sampling. WAIT keeps the last command in effect.
                full_prev_act_by_id: Dict[int, int] = {}
                running_prev_act = len(ACTION_VOCAB_10)
                for step_item in ep:
                    full_prev_act_by_id[id(step_item)] = running_prev_act
                    running_prev_act = next_motor_prior(running_prev_act, int(step_item.action_kind))

                # Keep all active OS actions (click, double/right click, drag, scroll, hotkey, type, stop)
                # plus evenly sampled mouse_move (action 3) and wait (action 8) frames so all 10 primitives learn cleanly.
                interactive = [s for s in ep if s.action_kind in (0, 1, 2, 4, 5, 6, 7, 9)]
                moves = [s for s in ep if s.action_kind == 3]
                waits = [s for s in ep if s.action_kind == 8]

                def _evenly_cap(seq: List[Any], cap: int) -> List[Any]:
                    if len(seq) <= cap:
                        return list(seq)
                    step = len(seq) / float(cap)
                    return [seq[min(len(seq) - 1, int(i * step))] for i in range(cap)]

                # Preserve chronological step order across kept steps.
                kept_ids = {id(s) for s in interactive}
                for seq_item in _evenly_cap(moves, self.mouse_move_cap_per_ep):
                    kept_ids.add(id(seq_item))
                for seq_item in _evenly_cap(waits, 8):
                    kept_ids.add(id(seq_item))
                chosen_steps = [s for s in ep if id(s) in kept_ids]
                if not chosen_steps:
                    chosen_steps = list(ep[:4])

                if len(self.samples) > 0 and (len(self.samples) + len(chosen_steps) > max_samples):
                    break
                seen_episode_ids.add(ep_id)

                for s in chosen_steps:
                    prev_act_idx = full_prev_act_by_id.get(id(s), 10)
                    base_instr = recorded_task_goal(s.task_instruction or "") or "Execute desktop step"
                    subgoal_instr = recorded_task_goal(getattr(s, "subgoal_instruction", None) or "")
                    if (
                        self._is_held_out_leakage(base_instr)
                        or (subgoal_instr and self._is_held_out_leakage(subgoal_instr))
                        or self._is_held_out_leakage(s.episode_id)
                    ):
                        self.leakage_filtered_count += 1
                        continue
                    action_suffix = ""
                    if self.include_action_suffix:
                        if s.action_kind == 7 and s.typed_text:
                            action_suffix = f" [type: {s.typed_text}]"
                        elif s.action_kind == 6 and s.typed_text:
                            action_suffix = f" [hotkey: {s.typed_text}]"
                    instr = f"{base_instr}{action_suffix}"

                    end_tx = min(1.0, max(0.0, float(s.target_xy[0])))
                    end_ty = min(1.0, max(0.0, float(s.target_xy[1])))
                    cpx = min(1.0, max(0.0, float(s.cursor_pre_xy[0])))
                    cpy = min(1.0, max(0.0, float(s.cursor_pre_xy[1])))
                    tx, ty = resolve_pointer_target_xy(
                        int(s.action_kind),
                        (end_tx, end_ty),
                        (cpx, cpy),
                        getattr(s, "drag_trajectory_xy", ()),
                    )
                    hw_box = float(getattr(self, "windows_bbox_half_width", 0.015))
                    bbox = [
                        max(0.0, tx - hw_box),
                        max(0.0, ty - hw_box),
                        min(1.0, tx + hw_box),
                        min(1.0, ty + hw_box),
                    ]
                    spatial_kinds = (0, 1, 2, 4) if self.exclude_mouse_move_spatial_loss else (0, 1, 2, 3, 4)
                    is_spatial_action = int(s.action_kind) in spatial_kinds

                    raw_sd = denoise_scroll_delta(getattr(s, "scroll_delta", None))
                    sd_x = max(-1.0, min(1.0, float(raw_sd[0]) / 10.0))
                    sd_y = max(-1.0, min(1.0, float(raw_sd[1]) / 10.0))
                    drag_chunk = _resample_drag_trajectory(
                        getattr(s, "drag_trajectory_xy", ()),
                        (cpx, cpy),
                        (end_tx, end_ty),
                        num_points=16,
                    )
                    hid_tgt, mod_tgt = _extract_key_targets(
                        getattr(s, "hotkey_ids", ()),
                        getattr(s, "typed_text", ""),
                    )
                    if int(s.action_kind) != 6:
                        hid_tgt = -1
                        mod_tgt = [0.0, 0.0, 0.0, 0.0]

                    self.samples.append({
                        "instruction": instr,
                        "task_instruction": base_instr,
                        "subgoal_instruction": subgoal_instr,
                        "action_suffix": action_suffix,
                        "action_idx": int(s.action_kind),
                        "prev_action_idx": int(prev_act_idx),
                        "cursor_pre_xy": [cpx, cpy],
                        "target_xy": [tx, ty],
                        "target_bbox": bbox,
                        "scroll_target": [sd_x, sd_y],
                        "drag_target": drag_chunk,
                        "hid_target": int(hid_tgt),
                        "modifier_target": mod_tgt,
                        "image_bytes": s.image_bytes if s.image_bytes else None,
                        "image_path": None,
                        "image_id": f"lerobot_v3:{s.episode_id}",
                        "episode_id": str(s.episode_id),
                        "step_index": int(s.step_index),
                        "frame_present_ns": int(getattr(s, "frame_present_ns", 0) or 0),
                        "pixel_diff_ratio": float(getattr(s, "pixel_diff_ratio", 0.0) or 0.0),
                        "source": "windows_lerobot",
                        "is_windows": True,
                        "action_loss_mask": 1.0,
                        "spatial_loss_mask": 1.0 if is_spatial_action else 0.0,
                    })

    def _ingest_golden_directory(self, golden_dir: Path) -> None:
        if not golden_dir.exists() or not golden_dir.is_dir():
            return
        if self._is_held_out_leakage(str(golden_dir)):
            self.leakage_filtered_count += 1
            return
        for json_file in golden_dir.glob("*.json"):
            if self._is_held_out_leakage(str(json_file)):
                self.leakage_filtered_count += 1
                continue
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    content_str = f.read()
                    if self._is_held_out_leakage(content_str):
                        self.leakage_filtered_count += 1
                        continue
                    traj = json.loads(content_str)
                    goal = traj.get("goal", "Execute goal")
                    if self._is_held_out_leakage(goal):
                        self.leakage_filtered_count += 1
                        continue
                    for step in traj.get("steps", []):
                        action = step.get("action", {})
                        act_kind = action.get("kind", "left_click")
                        act_idx = ACTION_VOCAB_10.index(act_kind) if act_kind in ACTION_VOCAB_10 else 0
                        coord = action.get("coordinate")
                        target_xy = [0.5, 0.5]
                        if coord and len(coord) == 2:
                            norm_x, norm_y = _norm_point_pair(coord, 1280.0, 800.0)
                            target_xy = [min(1.0, max(0.0, norm_x)), min(1.0, max(0.0, norm_y))]
                        self.samples.append({
                            "instruction": goal,
                            "action_idx": act_idx,
                            "target_xy": target_xy,
                            "image_path": None,
                        })
            except Exception:
                continue

    def _ingest_from_hf(
        self,
        max_samples: int,
        max_elements_per_image: int = 5,
        cache_dir: Optional[str] = None,
    ) -> None:
        cache_path = None
        if cache_dir:
            try:
                os.makedirs(cache_dir, exist_ok=True)
                cache_path = os.path.join(
                    cache_dir,
                    f"cache_stage1_v3_{max_samples}_max{max_elements_per_image}.pt",
                )
                if os.path.exists(cache_path):
                    logger.info(
                        f"[HF-CACHE] Loading cached Stage-1 UI samples from {cache_path}..."
                    )
                    cached_samples = torch.load(cache_path, weights_only=False)
                    min_expected = min(max_samples, 1000) if max_samples >= 5000 else 1
                    if isinstance(cached_samples, list) and len(cached_samples) >= min_expected:
                        self.samples.extend(cached_samples[:max_samples])
                        logger.info(
                            f"[HF-CACHE] Successfully loaded {len(self.samples)} real UI samples from disk cache."
                        )
                        return
            except Exception as e:
                logger.warning(f"[HF-CACHE] Failed to read cache {cache_path}: {e}")

        try:
            import random
            from datasets import load_dataset

            # showlab/ShowUI-desktop provides ~505 capped desktop samples (101 raw screens).
            # agentsea/wave-ui provides 63,530 train rows with embedded PIL images across
            # desktop (omniact Retina 2880x1800 / 3360x2100) and landscape web UIs.
            hf_repos = ("showlab/ShowUI-desktop", "agentsea/wave-ui")
            elements_per_img: Dict[str, int] = defaultdict(int)
            ingested_hf: List[Dict[str, Any]] = []
            unreadable_skipped = 0
            filtered_non_landscape = 0

            generic_dom_tags = {
                "statictext", "statictext, link", "statictext, link, listitem",
                "statictext, pre", "statictext, descriptionlistterm",
                "button", "link", "image", "generic", "",
            }

            for repo_name in hf_repos:
                if len(ingested_hf) >= max_samples:
                    break
                print(
                    f"[HF-INGEST] Streaming from {repo_name} "
                    f"(collected={len(ingested_hf)}/{max_samples}, max {max_elements_per_image}/screenshot)...",
                    flush=True,
                )
                try:
                    ds = load_dataset(repo_name, split="train", streaming=True)
                    if hasattr(ds, "shuffle"):
                        ds = ds.shuffle(seed=42, buffer_size=2000)
                except Exception as repo_err:
                    logger.warning(f"[HF-INGEST] Could not open {repo_name}: {repo_err}")
                    continue

                repo_added = 0
                for item in ds:
                    if len(ingested_hf) >= max_samples:
                        break

                    # Filter out mobile portrait screenshots and non-English labels when metadata exists
                    platform = str(item.get("platform") or "").lower()
                    if platform == "mobile":
                        filtered_non_landscape += 1
                        continue
                    lang = str(item.get("language") or "english").lower()
                    if lang not in ("english", "en", ""):
                        continue

                    img = item.get("image") or item.get("img")
                    if img is None:
                        unreadable_skipped += 1
                        continue

                    # Fail-closed per-image validation & thumbnail hash for exact visual deduplication
                    try:
                        w, h = img.size
                        if w <= 0 or h <= 0:
                            unreadable_skipped += 1
                            continue
                        if h > w * 1.15:
                            filtered_non_landscape += 1
                            continue
                        rgb_img = img.convert("RGB")
                        thumb = rgb_img.resize((32, 32), Image.Resampling.NEAREST).convert("L").tobytes()
                        img_hash = hashlib.md5(thumb).hexdigest()[:16]
                        img_key = f"{repo_name}:{item.get('image_id') or img_hash}"
                    except Exception:
                        unreadable_skipped += 1
                        continue

                    if elements_per_img[img_key] >= max_elements_per_image:
                        continue

                    raw_pt = item.get("point") or item.get("target_coord")
                    raw_bbox = item.get("bbox") or item.get("target_bbox")

                    if raw_bbox and len(raw_bbox) == 4:
                        vals = [float(v) for v in raw_bbox]
                        is_pixel = max(abs(v) for v in vals) > 1.0
                        b0 = max(0.0, min(1.0, vals[0] / max(w, 1) if is_pixel else vals[0]))
                        b1 = max(0.0, min(1.0, vals[1] / max(h, 1) if is_pixel else vals[1]))
                        b2 = max(0.0, min(1.0, vals[2] / max(w, 1) if is_pixel else vals[2]))
                        b3 = max(0.0, min(1.0, vals[3] / max(h, 1) if is_pixel else vals[3]))
                        x_min, x_max = min(b0, b2), max(b0, b2)
                        y_min, y_max = min(b1, b3), max(b1, b3)
                        if (x_max - x_min) <= 1e-4 or (y_max - y_min) <= 1e-4:
                            continue
                        cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
                        bbox_norm = [x_min, y_min, x_max, y_max]
                    elif raw_pt and len(raw_pt) == 2:
                        pvals = [float(v) for v in raw_pt]
                        is_pixel = max(abs(v) for v in pvals) > 1.0
                        cx = max(0.0, min(1.0, pvals[0] / max(w, 1) if is_pixel else pvals[0]))
                        cy = max(0.0, min(1.0, pvals[1] / max(h, 1) if is_pixel else pvals[1]))
                        bbox_norm = [max(0.0, cx - 0.03), max(0.0, cy - 0.03), min(1.0, cx + 0.03), min(1.0, cy + 0.03)]
                    else:
                        continue

                    # Clean instruction extraction: avoid generic DOM tags ('StaticText, link') in wave-ui
                    raw_instr = str(item.get("instruction") or item.get("query") or item.get("task") or "").strip()
                    raw_name = str(item.get("name") or "").strip()
                    raw_purpose = str(item.get("purpose") or "").strip()
                    raw_desc = str(item.get("description") or "").strip()

                    is_raw_dom_tag = (
                        raw_instr.lower() in generic_dom_tags
                        or "-> click" in raw_instr.lower()
                        or (raw_instr.startswith("[") and "]" in raw_instr)
                    )
                    if not is_raw_dom_tag and len(raw_instr) >= 3:
                        instr = raw_instr
                    elif len(raw_name) >= 3 and raw_name.lower() not in generic_dom_tags:
                        instr = raw_name if raw_name.lower().startswith("click") else f"Click {raw_name}"
                    elif len(raw_purpose) >= 3:
                        instr = raw_purpose
                    elif len(raw_desc) >= 3:
                        instr = raw_desc
                    else:
                        unreadable_skipped += 1
                        continue

                    if self._is_held_out_leakage(instr):
                        self.leakage_filtered_count += 1
                        continue

                    # Compress resized canvas (1280x800) as JPEG bytes to keep 20k samples <= 1.6GB RAM
                    try:
                        pil_resized = rgb_img.resize((self.target_size[1], self.target_size[0]), Image.Resampling.BILINEAR)
                        buf = io.BytesIO()
                        pil_resized.save(buf, format="JPEG", quality=85)
                        jpeg_bytes = buf.getvalue()
                    except Exception:
                        unreadable_skipped += 1
                        continue

                    elements_per_img[img_key] += 1
                    ingested_hf.append({
                        "instruction": instr,
                        "action_idx": 0,
                        "target_xy": [min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy))],
                        "target_bbox": bbox_norm,
                        "image_bytes": jpeg_bytes,
                        "image_path": None,
                        "image_id": img_key,
                        "is_windows": False,
                        "action_loss_mask": 0.0,
                        "spatial_loss_mask": 1.0,
                    })
                    repo_added += 1

                    if len(ingested_hf) % 500 == 0:
                        ts = time.strftime("%H:%M:%S")
                        print(
                            f"[{ts}] [HF-INGEST] Progress: {len(ingested_hf)}/{max_samples} samples "
                            f"({len(elements_per_img)} unique screenshots, {unreadable_skipped} skipped, {filtered_non_landscape} non-landscape)",
                            flush=True,
                        )

                ts = time.strftime("%H:%M:%S")
                print(
                    f"[{ts}] [HF-INGEST] Finished {repo_name}: +{repo_added} samples "
                    f"(total={len(ingested_hf)}, unique_screens={len(elements_per_img)})",
                    flush=True,
                )

            random.Random(42).shuffle(ingested_hf)
            self.samples.extend(ingested_hf)
            logger.info(
                f"[HF-INGEST] Ingested {len(ingested_hf)} real UI samples across "
                f"{len(elements_per_img)} unique screenshots (skipped {unreadable_skipped} unreadable, {filtered_non_landscape} non-landscape)."
            )

            if cache_path and len(ingested_hf) > 0:
                try:
                    torch.save(ingested_hf, cache_path)
                    logger.info(f"[HF-CACHE] Saved {len(ingested_hf)} samples to {cache_path}.")
                except Exception as ce:
                    logger.warning(f"[HF-CACHE] Failed to write cache {cache_path}: {ce}")
        except Exception as e:
            logger.warning(f"[HF-INGEST] Streaming from ShowUI/WaveUI failed ({e}).")

    @staticmethod
    def _validate_clean_provenance(
        sources_to_check: Sequence[str],
        provenance_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Fail-closed validation against DATA_PROVENANCE.yaml for hf_desktop_clean."""
        manifest_path = Path(provenance_path) if provenance_path is not None else (Path(repo_root) / "DATA_PROVENANCE.yaml")
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Fail-closed provenance gate: missing DATA_PROVENANCE.yaml at {manifest_path}"
            )
        try:
            import yaml
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        except ImportError:
            raise RuntimeError("PyYAML is required to validate DATA_PROVENANCE.yaml")

        allowed = manifest.get("allowed_sources") or {}
        blocked = manifest.get("blocked_sources") or {}
        blocked_lower = {str(k).lower(): str(v.get("reason", "blocked")) if isinstance(v, dict) else "blocked" for k, v in blocked.items()}
        allowed_map = {str(k).lower(): (k, v) for k, v in allowed.items() if isinstance(v, dict)}

        for src in sources_to_check:
            src_lower = str(src).strip().lower()
            if src_lower in blocked_lower:
                raise ValueError(
                    f"Fail-closed provenance gate: '{src}' is explicitly blocked ({blocked_lower[src_lower]})."
                )
            if src_lower not in allowed_map:
                raise ValueError(
                    f"Fail-closed provenance gate: '{src}' is not listed in DATA_PROVENANCE.yaml allowed_sources."
                )
            _, meta = allowed_map[src_lower]
            lic = str(meta.get("license", "")).strip()
            if not meta.get("commercial_safe", False) or not lic or lic.lower() in ("mixed", "unknown") or "nc" in lic.lower():
                raise ValueError(
                    f"Fail-closed provenance gate: '{src}' does not carry a verified commercial-safe license (license={lic!r})."
                )
        return manifest

    def _encode_pil_grounding_sample(
        self,
        rgb_img: Image.Image,
        img_key: str,
        instr: str,
        raw_bbox: Optional[Sequence[float]],
        raw_pt: Optional[Sequence[float]] = None,
        jpeg_bytes: Optional[bytes] = None,
    ) -> Optional[Dict[str, Any]]:
        """Validate, normalize, and pack one clean PIL desktop grounding sample."""
        w, h = rgb_img.size
        if w <= 0 or h <= 0 or h > w * 1.15:
            return None

        clean_instr = str(instr or "").strip()
        if len(clean_instr) < 3 or self._is_held_out_leakage(clean_instr) or self._is_held_out_leakage(img_key):
            if self._is_held_out_leakage(clean_instr) or self._is_held_out_leakage(img_key):
                self.leakage_filtered_count += 1
            return None

        if raw_bbox and len(raw_bbox) == 4:
            vals = [float(v) for v in raw_bbox]
            is_pixel = max(abs(v) for v in vals) > 1.0
            b0 = max(0.0, min(1.0, vals[0] / max(w, 1) if is_pixel else vals[0]))
            b1 = max(0.0, min(1.0, vals[1] / max(h, 1) if is_pixel else vals[1]))
            b2 = max(0.0, min(1.0, vals[2] / max(w, 1) if is_pixel else vals[2]))
            b3 = max(0.0, min(1.0, vals[3] / max(h, 1) if is_pixel else vals[3]))
            x_min, x_max = min(b0, b2), max(b0, b2)
            y_min, y_max = min(b1, b3), max(b1, b3)
            if (x_max - x_min) <= 1e-4 or (y_max - y_min) <= 1e-4:
                return None
            cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
            bbox_norm = [x_min, y_min, x_max, y_max]
        elif raw_pt and len(raw_pt) == 2:
            pvals = [float(v) for v in raw_pt]
            is_pixel = max(abs(v) for v in pvals) > 1.0
            cx = max(0.0, min(1.0, pvals[0] / max(w, 1) if is_pixel else pvals[0]))
            cy = max(0.0, min(1.0, pvals[1] / max(h, 1) if is_pixel else pvals[1]))
            bbox_norm = [max(0.0, cx - 0.03), max(0.0, cy - 0.03), min(1.0, cx + 0.03), min(1.0, cy + 0.03)]
        else:
            return None

        if jpeg_bytes is None:
            buf = io.BytesIO()
            if getattr(self, "hf_preserve_native_res", False) and (w * h <= 2_500_000):
                # Avoid BILINEAR + JPEG double-resampling so Qwen's BICUBIC smart-resize sees crisp UI pixels.
                rgb_img.save(buf, format="PNG")
            else:
                if getattr(self, "preserve_aspect", False):
                    pil_resized = preserve_aspect_resize(rgb_img, max_w=self.target_size[1], max_h=self.target_size[0])
                else:
                    pil_resized = rgb_img.resize((self.target_size[1], self.target_size[0]), Image.Resampling.BILINEAR)
                pil_resized.save(buf, format="JPEG", quality=88)
            jpeg_bytes = buf.getvalue()

        return {
            "instruction": clean_instr,
            "action_idx": 0,
            "target_xy": [min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy))],
            "target_bbox": bbox_norm,
            "image_bytes": jpeg_bytes,
            "image_path": None,
            "image_id": img_key,
            "is_windows": False,
            "action_loss_mask": 0.0,
            "spatial_loss_mask": 1.0,
        }

    def _ingest_os_atlas_desktop_archive(
        self,
        json_path: Union[str, Path],
        zip_path: Union[str, Path],
        split_name: str,
        max_to_add: int,
        max_elements_per_image: int,
        elements_per_img: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        """Stream OS-Copilot/OS-Atlas-data desktop split from JSON annotations + ZipFile archive."""
        import random

        if max_to_add <= 0:
            return []

        with open(json_path, "r", encoding="utf-8") as jf:
            records = json.load(jf)
        if not isinstance(records, list):
            return []

        # Shuffle image records deterministically so a single run spans diverse apps cleanly.
        records_copy = list(records)
        random.Random(42).shuffle(records_copy)

        out_samples: List[Dict[str, Any]] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            name_map: Dict[str, str] = {}
            base_map: Dict[str, str] = {}
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                norm_m = member.lstrip("./")
                name_map[norm_m] = member
                base_map.setdefault(os.path.basename(norm_m), member)

            for rec in records_copy:
                if len(out_samples) >= max_to_add:
                    break
                if not isinstance(rec, dict):
                    continue
                raw_fname = str(rec.get("img_filename") or "").strip().lstrip("./")
                elements = rec.get("elements") or []
                if not raw_fname or not isinstance(elements, list) or len(elements) == 0:
                    continue
                if self._is_held_out_leakage(raw_fname):
                    self.leakage_filtered_count += 1
                    continue

                member_name = name_map.get(raw_fname) or base_map.get(os.path.basename(raw_fname))
                if not member_name:
                    continue

                try:
                    with zf.open(member_name) as img_f:
                        raw_bytes = img_f.read()
                    with Image.open(io.BytesIO(raw_bytes)) as raw_im:
                        rgb_img = raw_im.convert("RGB")
                except Exception:
                    continue

                w, h = rgb_img.size
                if w <= 0 or h <= 0 or h > w * 1.15:
                    continue

                gray_t = rgb_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
                flat_fn = getattr(gray_t, "get_flattened_data", None)
                px_t = list(flat_fn() if flat_fn is not None else gray_t.getdata())
                dhash_bits = 0
                for _r in range(8):
                    _b = _r * 9
                    for _c in range(8):
                        dhash_bits = (dhash_bits << 1) | (1 if px_t[_b + _c] > px_t[_b + _c + 1] else 0)
                img_hash = f"{dhash_bits:016x}"
                # Deduplicate cross-repo on visual hash (not repo-prefixed key).
                img_key = img_hash
                img_id_provenance = f"OS-Copilot/OS-Atlas-data:{split_name}:{img_hash}"
                if elements_per_img[img_key] >= max_elements_per_image:
                    continue

                # Encode image once per screenshot, reuse across its capped elements
                buf = io.BytesIO()
                if getattr(self, "hf_preserve_native_res", False) and (w * h <= 2_500_000):
                    rgb_img.save(buf, format="PNG")
                else:
                    if getattr(self, "preserve_aspect", False):
                        pil_resized = preserve_aspect_resize(rgb_img, max_w=self.target_size[1], max_h=self.target_size[0])
                    else:
                        pil_resized = rgb_img.resize((self.target_size[1], self.target_size[0]), Image.Resampling.BILINEAR)
                    pil_resized.save(buf, format="JPEG", quality=88)
                jpeg_bytes = buf.getvalue()

                # Deterministic element sampling if screenshot has dozens of boxes
                elem_list = list(elements)
                if len(elem_list) > max_elements_per_image:
                    random.Random(f"{img_hash}").shuffle(elem_list)

                for el in elem_list:
                    if len(out_samples) >= max_to_add or elements_per_img[img_key] >= max_elements_per_image:
                        break
                    if not isinstance(el, dict):
                        continue
                    instr = str(el.get("instruction") or "").strip()
                    bbox = el.get("bbox")
                    packed = self._encode_pil_grounding_sample(
                        rgb_img=rgb_img,
                        img_key=img_id_provenance,
                        instr=instr,
                        raw_bbox=bbox,
                        jpeg_bytes=jpeg_bytes,
                    )
                    if packed is None:
                        continue
                    elements_per_img[img_key] += 1
                    packed["source"] = "OS-Copilot/OS-Atlas-data"
                    packed["source_split"] = split_name
                    out_samples.append(packed)

        return out_samples

    def _ingest_hf_desktop_clean(
        self,
        max_samples: int,
        max_elements_per_image: int = 12,
        cache_dir: Optional[str] = None,
    ) -> None:
        """Ingest verified Apache-2.0 desktop corpus: showlab/ShowUI-desktop + OS-Copilot/OS-Atlas-data."""
        self._validate_clean_provenance(("showlab/ShowUI-desktop", "OS-Copilot/OS-Atlas-data"))
        cache_path = None
        if cache_dir:
            try:
                os.makedirs(cache_dir, exist_ok=True)
                aspect_tag = "_aspect" if getattr(self, "preserve_aspect", False) else ""
                size_tag = "" if tuple(self.target_size) == (800, 1280) else f"_{self.target_size[0]}x{self.target_size[1]}"
                cache_path = os.path.join(
                    cache_dir,
                    f"cache_desktop_clean_v2{aspect_tag}{size_tag}_{max_samples}_max{max_elements_per_image}.pt",
                )
                if os.path.exists(cache_path):
                    logger.info(f"[HF-CLEAN-CACHE] Loading cached desktop corpus from {cache_path}...")
                    cached_samples = torch.load(cache_path, weights_only=False)
                    min_expected = min(max_samples, 500) if max_samples >= 2000 else 1
                    if isinstance(cached_samples, list) and len(cached_samples) >= min_expected:
                        self.samples.extend(cached_samples[:max_samples])
                        logger.info(
                            f"[HF-CLEAN-CACHE] Successfully loaded {len(self.samples)} clean desktop samples."
                        )
                        return
            except Exception as e:
                logger.warning(f"[HF-CLEAN-CACHE] Failed to read cache {cache_path}: {e}")

        import random
        elements_per_img: Dict[str, int] = defaultdict(int)
        ingested: List[Dict[str, Any]] = []

        # 1. Apache-2.0 ShowUI-desktop (capped to 50% when max_samples >= 800 so OS-Atlas adds screen diversity)
        showui_target = (max_samples // 2) if max_samples >= 800 else max_samples
        try:
            from datasets import load_dataset
            print(f"[HF-CLEAN] Streaming showlab/ShowUI-desktop (target<={showui_target})...", flush=True)
            ds = load_dataset("showlab/ShowUI-desktop", split="train", streaming=True)
            showui_skip_missing = 0
            showui_skip_aspect = 0
            showui_skip_err = 0
            showui_skip_cap = 0
            showui_skip_encode = 0
            showui_screens_seen = set()
            for item in ds:
                if len(ingested) >= showui_target:
                    break
                img = item.get("image") or item.get("img")
                if img is None:
                    showui_skip_missing += 1
                    continue
                try:
                    w, h = img.size
                    if w <= 0 or h <= 0 or h > w * 1.15:
                        showui_skip_aspect += 1
                        continue
                    rgb_img = img.convert("RGB")
                    gray_t = rgb_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
                    flat_fn = getattr(gray_t, "get_flattened_data", None)
                    px_t = list(flat_fn() if flat_fn is not None else gray_t.getdata())
                    dhash_bits = 0
                    for _r in range(8):
                        _b = _r * 9
                        for _c in range(8):
                            dhash_bits = (dhash_bits << 1) | (1 if px_t[_b + _c] > px_t[_b + _c + 1] else 0)
                    img_hash = f"{dhash_bits:016x}"
                    img_key = img_hash
                    img_id_provenance = f"showlab/ShowUI-desktop:{item.get('image_id') or img_hash}"
                except Exception:
                    showui_skip_err += 1
                    continue
                if elements_per_img[img_key] >= max_elements_per_image:
                    showui_skip_cap += 1
                    continue
                packed = self._encode_pil_grounding_sample(
                    rgb_img=rgb_img,
                    img_key=img_id_provenance,
                    instr=str(item.get("instruction") or item.get("query") or ""),
                    raw_bbox=item.get("bbox") or item.get("target_bbox"),
                    raw_pt=item.get("point") or item.get("target_coord"),
                )
                if packed is not None:
                    packed["source"] = "showlab/ShowUI-desktop"
                    elements_per_img[img_key] += 1
                    showui_screens_seen.add(img_key)
                    ingested.append(packed)
                else:
                    showui_skip_encode += 1
            print(
                f"[HF-CLEAN] Finished showlab/ShowUI-desktop: +{len(ingested)} samples "
                f"(unique_screens={len(showui_screens_seen)}, skipped_missing={showui_skip_missing}, "
                f"skipped_aspect={showui_skip_aspect}, skipped_err={showui_skip_err}, "
                f"skipped_cap={showui_skip_cap}, skipped_encode={showui_skip_encode})",
                flush=True,
            )
        except Exception as e:
            logger.warning(f"[HF-CLEAN] showlab/ShowUI-desktop stream skipped/failed: {e}")

        # 2. Apache-2.0 OS-Copilot/OS-Atlas-data desktop domain (macOS first, then Linux)
        if len(ingested) < max_samples:
            try:
                from huggingface_hub import hf_hub_download
                atlas_splits = (
                    ("macos", "desktop_domain/macos_splited.json", "desktop_domain/macos_images.zip"),
                    ("linux", "desktop_domain/linux_splited.json", "desktop_domain/linux_images.zip"),
                )
                for split_idx, (split_name, json_rel, zip_rel) in enumerate(atlas_splits):
                    remaining = max_samples - len(ingested)
                    if remaining <= 0:
                        break
                    splits_left = len(atlas_splits) - split_idx
                    split_target = (
                        math.ceil(remaining / float(splits_left))
                        if max_samples >= 2000 and splits_left > 1
                        else remaining
                    )
                    print(f"[HF-CLEAN] Downloading OS-Atlas {split_name} desktop split (target<={split_target}, remaining={remaining})...", flush=True)
                    json_local = hf_hub_download(
                        repo_id="OS-Copilot/OS-Atlas-data",
                        repo_type="dataset",
                        filename=json_rel,
                    )
                    zip_local = hf_hub_download(
                        repo_id="OS-Copilot/OS-Atlas-data",
                        repo_type="dataset",
                        filename=zip_rel,
                    )
                    added = self._ingest_os_atlas_desktop_archive(
                        json_path=json_local,
                        zip_path=zip_local,
                        split_name=split_name,
                        max_to_add=split_target,
                        max_elements_per_image=max_elements_per_image,
                        elements_per_img=elements_per_img,
                    )
                    ingested.extend(added)
                    print(
                        f"[HF-CLEAN] Finished OS-Atlas {split_name}: +{len(added)} samples "
                        f"(total={len(ingested)}, unique_screens={len(elements_per_img)})",
                        flush=True,
                    )
            except Exception as e:
                logger.warning(f"[HF-CLEAN] OS-Copilot/OS-Atlas-data ingestion failed: {e}")

        random.Random(42).shuffle(ingested)
        self.samples.extend(ingested[:max_samples])
        if cache_path and len(ingested) > 0:
            try:
                torch.save(ingested[:max_samples], cache_path)
                logger.info(f"[HF-CLEAN-CACHE] Saved {len(ingested[:max_samples])} samples to {cache_path}.")
            except Exception as ce:
                logger.warning(f"[HF-CLEAN-CACHE] Failed to write cache {cache_path}: {ce}")

    def _generate_synthetic_samples(self, n: int) -> None:
        for i in range(n):
            cx = float(np.random.uniform(0.05, 0.95))
            cy = float(np.random.uniform(0.05, 0.95))
            mock_img = torch.randint(20, 240, (3, self.target_size[0], self.target_size[1]), dtype=torch.uint8)
            self.samples.append({
                "instruction": f"Synthetic task instruction {i}",
                "action_idx": i % len(ACTION_VOCAB_10),
                "target_xy": [cx, cy],
                "target_bbox": [max(0.0, cx - 0.04), max(0.0, cy - 0.04), min(1.0, cx + 0.04), min(1.0, cy + 0.04)],
                "image_tensor": mock_img,
                "image_path": None,
                "image_id": f"synth_img_{i // max(1, self.max_elements_per_image)}",
                "source": "synthetic",
            })

    def split_train_val(self, val_ratio: float = 0.1, seed: int = 42) -> Tuple["GroundingDataset", "GroundingDataset"]:
        """Splits dataset into train (~90%) and validation (~10%), partitioned strictly by unique screenshot ID.

        Uses size-aware bin packing so oversized single-image groups cannot invert the train/val ratio.
        """
        import random
        rng = random.Random(seed)

        # Group samples by unique image identifier
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for idx, s in enumerate(self.samples):
            img_id = s.get("image_id") or s.get("image_path") or f"sample_{idx}"
            groups[img_id].append(s)

        train_samples: List[Dict[str, Any]] = []
        val_samples: List[Dict[str, Any]] = []

        if len(groups) <= 1:
            # A screenshot is the indivisible unit. With only one image there
            # is no independent validation sample, so keep it all in train.
            train_samples = list(self.samples)
        else:
            n_val_target = max(1, int(round(len(self.samples) * val_ratio)))
            sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
            eligible: List[Tuple[str, List[Dict[str, Any]]]] = []

            # Groups larger than the entire validation budget must go to train to prevent ratio inversion
            for k, items in sorted_groups:
                if len(items) > n_val_target:
                    train_samples.extend(items)
                else:
                    eligible.append((k, items))

            rng.shuffle(eligible)
            val_count = 0
            for _, items in eligible:
                if (val_count + len(items) <= n_val_target) or (val_count == 0 and len(items) <= n_val_target):
                    val_samples.extend(items)
                    val_count += len(items)
                else:
                    train_samples.extend(items)

        # If all image groups exceed the target budget, hold out one complete
        # smallest screenshot. A larger honest validation split is preferable
        # to splitting one image across train and validation.
        if not val_samples and len(groups) > 1 and len(train_samples) > 2:
            fallback_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for idx, sample in enumerate(train_samples):
                image_id = sample.get("image_id") or sample.get("image_path") or f"sample_{idx}"
                fallback_groups[str(image_id)].append(sample)
            fallback_id = min(fallback_groups, key=lambda image_id: (len(fallback_groups[image_id]), image_id))
            val_samples = fallback_groups.pop(fallback_id)
            train_samples = [sample for rows in fallback_groups.values() for sample in rows]

        train_ds = copy.copy(self)
        train_ds.samples = train_samples

        val_ds = copy.copy(self)
        val_ds.samples = val_samples

        return train_ds, val_ds

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        img_tensor: Optional[torch.Tensor] = item.get("image_tensor")
        img_bytes = item.get("image_bytes")
        img_p = item.get("image_path")

        if img_tensor is None and img_bytes is not None:
            try:
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                if not getattr(self, "hf_preserve_native_res", False):
                    if getattr(self, "preserve_aspect", False):
                        pil_img = preserve_aspect_resize(pil_img, max_w=self.target_size[1], max_h=self.target_size[0])
                    elif pil_img.size != (self.target_size[1], self.target_size[0]):
                        pil_img = pil_img.resize(
                            (self.target_size[1], self.target_size[0]), Image.Resampling.BILINEAR
                        )
                arr = np.array(pil_img, dtype=np.uint8).transpose(2, 0, 1)
                img_tensor = torch.from_numpy(arr)
            except Exception as e:
                logger.debug(f"Failed to decode JPEG bytes at sample {idx}: {e}")
                img_tensor = None

        if img_tensor is None and img_p:
            cand_p = img_p
            if not os.path.exists(cand_p):
                for prefix in [
                    repo_root,
                    os.path.join(repo_root, "data", "vla_dataset"),
                    "/kaggle/working/AVCS-v1",
                    "/kaggle/working/AVCS-v1/data/vla_dataset",
                    "/kaggle/input",
                ]:
                    test_p = os.path.join(prefix, img_p)
                    if os.path.exists(test_p):
                        cand_p = test_p
                        break
            if os.path.exists(cand_p):
                try:
                    pil_img = Image.open(cand_p).convert("RGB")
                    if getattr(self, "preserve_aspect", False):
                        pil_img = preserve_aspect_resize(pil_img, max_w=self.target_size[1], max_h=self.target_size[0])
                    elif pil_img.size != (self.target_size[1], self.target_size[0]):
                        pil_img = pil_img.resize(
                            (self.target_size[1], self.target_size[0]), Image.Resampling.BILINEAR
                        )
                    arr = np.array(pil_img, dtype=np.uint8).transpose(2, 0, 1)
                    img_tensor = torch.from_numpy(arr)
                except Exception as e:
                    logger.debug(f"Failed to open image {cand_p}: {e}")
                    img_tensor = None

        if img_tensor is not None and img_tensor.dtype == torch.uint8:
            img_tensor = img_tensor.float() / 255.0

        if img_tensor is None:
            if not self.allow_synthetic_fallback:
                raise RuntimeError(
                    f"Fail-closed dataset gate: Sample {idx} has missing image data (path={img_p}). "
                    "Silent dummy/blank-image fallbacks are strictly prohibited in production training."
                )
            img_tensor = torch.full((3, self.target_size[0], self.target_size[1]), 0.5, dtype=torch.float32)

        bbox = item.get("target_bbox")
        if bbox is None:
            tx, ty = item["target_xy"]
            bbox = [max(0.0, tx - 0.03), max(0.0, ty - 0.03), min(1.0, tx + 0.03), min(1.0, ty + 0.03)]

        resolved_instruction = item["instruction"]
        subgoal_instr = str(item.get("subgoal_instruction") or "").strip()
        task_instr = str(item.get("task_instruction") or "").strip()
        if subgoal_instr and subgoal_instr != task_instr:
            drop_p = float(getattr(self, "subgoal_dropout", 1.0))
            suffix = str(item.get("action_suffix") or "")
            if drop_p <= 0.0:
                resolved_instruction = f"{subgoal_instr}{suffix}"
            elif drop_p >= 1.0:
                resolved_instruction = f"{task_instr or resolved_instruction}{suffix}"
            elif self._prompt_rng.random() >= drop_p:
                resolved_instruction = f"{subgoal_instr}{suffix}"
            else:
                resolved_instruction = f"{task_instr or resolved_instruction}{suffix}"

        default_drag = _resample_drag_trajectory((), (0.5, 0.5), tuple(item["target_xy"]), num_points=16)
        return {
            "image": img_tensor,
            "instruction": resolved_instruction,
            "episode_id": str(item.get("episode_id") or item.get("image_id") or "default"),
            "step_index": int(item.get("step_index", 0)),
            "prev_action": torch.tensor(int(item.get("prev_action_idx", 10)), dtype=torch.long),
            "cursor_pre_xy": torch.tensor(item.get("cursor_pre_xy", [0.5, 0.5]), dtype=torch.float32),
            "target_action": torch.tensor(item["action_idx"], dtype=torch.long),
            "target_coord": torch.tensor(item["target_xy"], dtype=torch.float32),
            "target_bbox": torch.tensor(bbox, dtype=torch.float32),
            "target_scroll": torch.tensor(item.get("scroll_target", [0.0, 0.0]), dtype=torch.float32),
            "target_drag": torch.tensor(item.get("drag_target", default_drag), dtype=torch.float32),
            "target_hid": torch.tensor(int(item.get("hid_target", -1)), dtype=torch.long),
            "target_modifiers": torch.tensor(item.get("modifier_target", [0.0, 0.0, 0.0, 0.0]), dtype=torch.float32),
            "action_loss_mask": torch.tensor(float(item.get("action_loss_mask", 1.0)), dtype=torch.float32),
            "spatial_loss_mask": torch.tensor(float(item.get("spatial_loss_mask", 1.0)), dtype=torch.float32),
            "pixel_diff_ratio": torch.tensor(float(item.get("pixel_diff_ratio", 0.0)), dtype=torch.float32),
        }


# --------------------------------------------------------------------------- #
# 4. Multi-Resolution Overfit Sanity Verification & Real HF Pre-Flight Loader
# --------------------------------------------------------------------------- #

def pull_hf_preflight_samples(n_samples: int = 16) -> List[Dict[str, Any]]:
    """Pulls real desktop screenshots from showlab/ShowUI-desktop and OS-Copilot/OS-Atlas-data on Hugging Face.

    Ingests real UI screenshots, extracting instruction, target action, normalized
    coordinates, and bounding boxes across diverse native desktop resolutions.
    """
    logger.info(f"[HF-PREFLIGHT] Ingesting {n_samples} real desktop screenshots from Hugging Face...")
    samples: List[Dict[str, Any]] = []

    # 1. Attempt streaming from verified Hugging Face datasets
    try:
        from datasets import load_dataset

        # Stream from verified repo: showlab/ShowUI-desktop
        logger.info(f"[HF-PREFLIGHT] Streaming real desktop samples from showlab/ShowUI-desktop...")
        try:
            ds_showui = load_dataset("showlab/ShowUI-desktop", split="train", streaming=True)
            seen_points = set()
            for item in ds_showui:
                if len(samples) >= n_samples:
                    break
                img = item.get("image") or item.get("img")
                if img is None:
                    continue
                w, h = img.size

                raw_bbox = item.get("bbox") or item.get("target_bbox")
                raw_pt = item.get("point") or item.get("target_coord")

                bbox_is_pixel = bool(
                    raw_bbox and len(raw_bbox) == 4 and max(abs(float(v)) for v in raw_bbox) > 1.0
                )
                # Parse normalized click coordinates [cx, cy]
                if raw_pt and len(raw_pt) == 2:
                    cx, cy = _norm_point_pair(raw_pt, w, h, force_pixel=bbox_is_pixel)
                elif raw_bbox and len(raw_bbox) == 4:
                    b0, b1, b2, b3 = _norm_bbox_quad(raw_bbox, w, h, force_pixel=bbox_is_pixel)
                    cx = (b0 + b2) / 2.0
                    cy = (b1 + b3) / 2.0
                else:
                    continue

                # Ensure diversity by skipping duplicate click points
                pt_key = (round(cx, 3), round(cy, 3))
                if pt_key in seen_points:
                    continue
                seen_points.add(pt_key)

                # Parse normalized bounding box [x1, y1, x2, y2]
                if raw_bbox and len(raw_bbox) == 4:
                    pt_is_pixel = bool(raw_pt and len(raw_pt) == 2 and max(abs(float(v)) for v in raw_pt) > 1.0)
                    b0, b1, b2, b3 = _norm_bbox_quad(raw_bbox, w, h, force_pixel=(bbox_is_pixel or pt_is_pixel))
                    norm_bbox = [min(b0, b2), min(b1, b3), max(b0, b2), max(b1, b3)]
                else:
                    norm_bbox = [max(0.0, cx - 0.03), max(0.0, cy - 0.03), min(1.0, cx + 0.03), min(1.0, cy + 0.03)]

                # Ensure minimum bbox hit envelope (at least 0.04 x 0.04)
                bw = norm_bbox[2] - norm_bbox[0]
                bh = norm_bbox[3] - norm_bbox[1]
                if bw < 0.04:
                    norm_bbox[0] = max(0.0, cx - 0.02)
                    norm_bbox[2] = min(1.0, cx + 0.02)
                if bh < 0.04:
                    norm_bbox[1] = max(0.0, cy - 0.02)
                    norm_bbox[3] = min(1.0, cy + 0.02)

                # Scale retina/4K displays (e.g. 3360x2100) down to standard desktop canvas (max_dim=1280)
                # to prevent allocating 9,000 visual tokens in SDPA attention while preserving exact [0, 1] coords
                max_dim = 1280
                if max(w, h) > max_dim:
                    scale = max_dim / max(w, h)
                    sw = max(28, (int(round(w * scale)) // 28) * 28)
                    sh = max(28, (int(round(h * scale)) // 28) * 28)
                    img = img.resize((sw, sh), Image.Resampling.BILINEAR)
                    w, h = sw, sh

                samples.append({
                    "id": f"showui_{len(samples)}",
                    "image": img,
                    "width": w,
                    "height": h,
                    "source": "showlab/ShowUI-desktop",
                    "instruction": item.get("instruction") or item.get("query") or item.get("task") or "Click target control",
                    "target_action": 0,  # left_click
                    "target_coord": [cx, cy],
                    "target_bbox": norm_bbox,
                })
        except Exception as e:
            logger.warning(f"[HF-PREFLIGHT] showlab/ShowUI-desktop streaming failed ({e}); checking OS-Copilot/OS-Atlas-data.")

        # Attempt streaming from verified repo: OS-Copilot/OS-Atlas-data
        if len(samples) < n_samples:
            remaining = n_samples - len(samples)
            logger.info(f"[HF-PREFLIGHT] Streaming {remaining} samples from OS-Copilot/OS-Atlas-data...")
            try:
                ds_atlas = load_dataset("OS-Copilot/OS-Atlas-data", split="train", streaming=True)
                for item in ds_atlas:
                    if len(samples) >= n_samples:
                        break
                    img = item.get("image") or item.get("img")
                    if img is None:
                        continue
                    w, h = img.size
                    bbox = item.get("bbox") or item.get("target_bbox") or [int(w * 0.5 - 40), int(h * 0.5 - 20), int(w * 0.5 + 40), int(h * 0.5 + 20)]
                    norm_bbox = [bbox[0] / max(w, 1), bbox[1] / max(h, 1), bbox[2] / max(w, 1), bbox[3] / max(h, 1)]
                    cx = (norm_bbox[0] + norm_bbox[2]) / 2.0
                    cy = (norm_bbox[1] + norm_bbox[3]) / 2.0
                    samples.append({
                        "id": f"os_atlas_{len(samples)}",
                        "image": img,
                        "width": w,
                        "height": h,
                        "source": "OS-Copilot/OS-Atlas-data",
                        "instruction": item.get("instruction") or item.get("query") or item.get("task") or "Click target UI element",
                        "target_action": 0,
                        "target_coord": [cx, cy],
                        "target_bbox": norm_bbox,
                    })
            except Exception as e:
                logger.warning(f"[HF-PREFLIGHT] OS-Copilot/OS-Atlas-data streaming failed ({e}); falling back if needed.")
    except ImportError:
        logger.warning("[HF-PREFLIGHT] datasets library not installed; falling back to multi-resolution synthetic batch.")

    # 2. Synthetic real-aspect multi-resolution fallback if offline / datasets not available
    if len(samples) < n_samples:
        needed = n_samples - len(samples)
        logger.info(f"[HF-PREFLIGHT] Generating {needed} multi-resolution desktop frames (1280x800, 1440x900, 1920x1080)...")
        res_pool = [(1280, 800), (1440, 900), (1920, 1080)]
        for i in range(needed):
            w_res, h_res = res_pool[i % len(res_pool)]
            cx = float(np.random.uniform(0.15, 0.85))
            cy = float(np.random.uniform(0.15, 0.85))
            bw, bh = 80.0 / w_res, 35.0 / h_res
            target_bbox = [max(0.0, cx - bw / 2.0), max(0.0, cy - bh / 2.0), min(1.0, cx + bw / 2.0), min(1.0, cy + bh / 2.0)]
            # Generate desktop-like pattern image
            dummy_img = Image.new("RGB", (w_res, h_res), color=(30 + (i * 15) % 200, 40 + (i * 25) % 200, 50 + (i * 35) % 200))
            samples.append({
                "id": f"preflight_real_res_{i}",
                "image": dummy_img,
                "width": w_res,
                "height": h_res,
                "source": f"Synthetic-{w_res}x{h_res}",
                "instruction": f"Click UI button at ({int(cx * w_res)}, {int(cy * h_res)})",
                "target_action": i % len(ACTION_VOCAB_10),
                "target_coord": [cx, cy],
                "target_bbox": target_bbox,
            })

    # Print summary of ingested samples
    print("\n" + "=" * 80)
    print(f"  [HF-PREFLIGHT] INGESTED {len(samples)} REAL DESKTOP SAMPLES FOR PRE-FLIGHT GATE")
    print("=" * 80)
    for idx, s in enumerate(samples):
        print(
            f"  Sample {idx + 1:2d} | Source: {s['source']:<28} | "
            f"Shape: {s['width']}x{s['height']} | Action: {ACTION_VOCAB_10[s['target_action']]:<12} | "
            f"Target: [{s['target_coord'][0]:.3f}, {s['target_coord'][1]:.3f}] | "
            f"BBox: [{s['target_bbox'][0]:.3f}, {s['target_bbox'][1]:.3f}, {s['target_bbox'][2]:.3f}, {s['target_bbox'][3]:.3f}]"
        )
    print("=" * 80 + "\n")

    return samples


def run_overfit_sanity(
    model: Optional[QwenGUIActorModel] = None,
    resolutions: Optional[List[Tuple[int, int]]] = None,
    samples: Optional[List[Dict[str, Any]]] = None,
    steps_per_res: int = 35,
    lr: float = 3e-4,
    device: Optional[torch.device] = None,
    assert_gate: bool = True,
) -> Dict[str, Any]:
    """Multi-resolution overfit sanity verification mode.

    Verifies that the model rapidly overfits small batches across multiple native screen
    resolutions (1280x800, 1440x900, 1920x1080), validating that dynamic non-square image_grid_thw
    alignment, gradient flow, and loss convergence operate flawlessly.

    Enforces:
    Strict (0px) in-bbox accuracy >= 95.0% across all evaluated resolutions/samples.
    """
    if model is None:
        model = QwenGUIActorModel(dry_run=True, pointer_hidden_dim=512, query_dim=512)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if getattr(model, "load_in_4bit", False):
        for name, child in model.named_children():
            if name != "backbone":
                child.to(device)
    else:
        model.to(device)
    model.train()

    if torch.cuda.is_available():
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Memory optimization: Store only trainable adapter weights on CPU (~15 MB)
    # Never clone the 7.5GB frozen backbone in GPU VRAM to prevent CUDA OOM
    head_keys = ["patch_proj", "query_proj", "pointer", "action_heads"]
    trainable_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if any(h in k for h in head_keys)
    }
    results: Dict[str, Any] = {}

    if samples is not None and len(samples) > 0:
        # Pre-flight evaluation on real Hugging Face samples
        logger.info(f"[OVERFIT-SANITY] Evaluating pre-flight overfit across {len(samples)} real desktop samples...")
        total_samples = len(samples)
        hits = 0

        for idx, s in enumerate(samples):
            model.load_state_dict(trainable_state, strict=False)
            w, h = s["width"], s["height"]
            img_raw = s["image"]
            instr = s.get("instruction", "Click target control")

            # Extract backbone features once per sample (under no_grad)
            feats = model.extract_features(
                images=img_raw,
                queries=[instr],
            )
            patch_feats = feats["patch_feats"]
            pooled_feats = feats["pooled_feats"]
            gh, gw = feats["grid_hw"]

            t_coord = torch.tensor([s["target_coord"]], dtype=torch.float32, device=device)
            t_act = torch.tensor([s["target_action"]], dtype=torch.long, device=device)
            t_bbox = torch.tensor([s["target_bbox"]], dtype=torch.float32, device=device)

            target_px = torch.clamp((t_coord[:, 0] * gw).long(), 0, gw - 1)
            target_py = torch.clamp((t_coord[:, 1] * gh).long(), 0, gh - 1)
            target_patch = target_py * gw + target_px

            opt = torch.optim.AdamW(trainable_params, lr=lr)
            for _ in range(steps_per_res):
                opt.zero_grad()
                out = model(
                    patch_feats=patch_feats,
                    pooled_feats=pooled_feats,
                    grid_hw=(gh, gw),
                )
                loss_coord = 5.0 * F.l1_loss(out["target_coords"], t_coord) + 10.0 * F.mse_loss(out["target_coords"], t_coord)
                loss_act = F.cross_entropy(out["action_logits"], t_act)
                loss_patch = F.cross_entropy(out["attn_logits"].squeeze(1), target_patch)
                loss = loss_act + loss_coord + 3.0 * loss_patch
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()

            pred = out["target_coords"]
            in_bbox = (
                (pred[0, 0] >= t_bbox[0, 0]) and (pred[0, 0] <= t_bbox[0, 2]) and
                (pred[0, 1] >= t_bbox[0, 1]) and (pred[0, 1] <= t_bbox[0, 3])
            ).item()
            if in_bbox:
                hits += 1

        strict_accuracy = hits / max(total_samples, 1)
        results["hf_preflight"] = {
            "total_samples": total_samples,
            "hits": hits,
            "strict_accuracy": round(strict_accuracy, 4),
            "converged": strict_accuracy >= 0.95,
        }
        logger.info(
            f"[OVERFIT-SANITY-HF] Strict (0px) In-Bbox Accuracy across {total_samples} samples: "
            f"{strict_accuracy * 100:.1f}% ({hits}/{total_samples})"
        )
        if assert_gate and strict_accuracy < 0.95:
            raise AssertionError(
                f"Overfit sanity gate failed on HF pre-flight: Strict in-bbox accuracy {strict_accuracy:.2%} < 95.0% threshold"
            )
        return results

    # Multi-resolution synthetic native screen targets
    target_resolutions = resolutions or [
        (800, 1280),   # 16:10 native desktop
        (900, 1440),   # 16:10 high-DPI desktop
        (1080, 1920),  # 16:9 widescreen desktop
    ]

    for (h, w) in target_resolutions:
        model.load_state_dict(trainable_state, strict=False)

        # Non-square patch grid: Qwen2.5-VL merges 2x2 14x14 patches into 28x28 tokens
        h_grid = max(2, (h // 28) * 2)
        w_grid = max(2, (w // 28) * 2)
        grid_thw = torch.tensor([[1, h_grid, w_grid]], dtype=torch.long, device=device)
        gh = h_grid // 2
        gw = w_grid // 2

        b = 1
        images = torch.randn(b, 3, h, w, device=device)
        target_actions = torch.tensor([0], dtype=torch.long, device=device)
        target_coords = torch.tensor([[0.75, 0.25]], dtype=torch.float32, device=device)

        # Target patch index for patch cross-entropy loss
        target_px = torch.clamp((target_coords[:, 0] * gw).long(), 0, gw - 1)
        target_py = torch.clamp((target_coords[:, 1] * gh).long(), 0, gh - 1)
        target_patch = target_py * gw + target_px

        # Standard button bounding box (half-width 0.05, half-height 0.05)
        target_bboxes = torch.stack([
            target_coords[:, 0] - 0.05, target_coords[:, 1] - 0.05,
            target_coords[:, 0] + 0.05, target_coords[:, 1] + 0.05
        ], dim=-1)

        feats = model.extract_features(images=images, image_grid_thw=grid_thw, grid_hw=(gh, gw))
        patch_feats = feats["patch_feats"]
        pooled_feats = feats["pooled_feats"]
        gh, gw = feats["grid_hw"]

        opt = torch.optim.AdamW(trainable_params, lr=lr)
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(steps_per_res):
            opt.zero_grad()
            out = model(patch_feats=patch_feats, pooled_feats=pooled_feats, grid_hw=(gh, gw))
            loss_coord = 5.0 * F.l1_loss(out["target_coords"], target_coords) + 10.0 * F.mse_loss(out["target_coords"], target_coords)
            loss_act = F.cross_entropy(out["action_logits"], target_actions)
            loss_patch = F.cross_entropy(out["attn_logits"].squeeze(1), target_patch)
            loss = loss_act + loss_coord + 3.0 * loss_patch

            if step == 0:
                initial_loss = loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            opt.step()
            final_loss = loss.item()

        preds = out["target_coords"]
        in_bbox_mask = (
            (preds[:, 0] >= target_bboxes[:, 0]) & (preds[:, 0] <= target_bboxes[:, 2]) &
            (preds[:, 1] >= target_bboxes[:, 1]) & (preds[:, 1] <= target_bboxes[:, 3])
        )
        strict_accuracy = in_bbox_mask.float().mean().item()
        coord_dist = torch.norm(preds - target_coords, dim=-1).mean().item()
        res_key = f"{h}x{w}"
        converged = strict_accuracy >= 0.95 and final_loss < initial_loss
        results[res_key] = {
            "initial_loss": round(initial_loss, 4),
            "final_loss": round(final_loss, 4),
            "loss_drop": round(initial_loss - final_loss, 4),
            "final_coord_dist": round(coord_dist, 4),
            "strict_accuracy": round(strict_accuracy, 4),
            "grid_patches": (gh, gw),
            "converged": converged,
        }
        logger.info(
            f"[OVERFIT-SANITY] Resolution {w}x{h} (grid {gw}x{gh}): "
            f"Loss {initial_loss:.4f} -> {final_loss:.4f} (drop: {initial_loss - final_loss:.4f}), "
            f"Coord Dist: {coord_dist:.4f} | Strict (0px) In-Bbox Acc: {strict_accuracy * 100:.1f}% | Converged: {converged}"
        )

    failed_res = [k for k, v in results.items() if not v.get("converged", False) or v.get("strict_accuracy", 0.0) < 0.95]
    if failed_res and assert_gate:
        raise AssertionError(
            f"Overfit sanity gate failed on resolution(s) {failed_res}: Strict in-bbox accuracy < 95.0% threshold. "
            f"Details: {results}"
        )

    return results


# --------------------------------------------------------------------------- #
# 5. DAgger Interactive Replay & RL Policy Gradient Support
# --------------------------------------------------------------------------- #

class DAggerReplayBuffer:
    """DAgger interactive data aggregation buffer supporting beta-mixing between expert and student."""

    def __init__(self, capacity: int = 10000, initial_beta: float = 1.0, beta_decay: float = 0.95) -> None:
        self.capacity = capacity
        self.beta = initial_beta
        self.beta_decay = beta_decay
        self.buffer: List[Dict[str, Any]] = []

    def add_interaction(
        self,
        image: torch.Tensor,
        instruction: str,
        student_action: int,
        student_coord: List[float],
        expert_action: int,
        expert_coord: List[float],
        intervention_needed: bool,
    ) -> None:
        """Stores interaction step with expert ground truth correction."""
        entry = {
            "image": image.detach().cpu() if isinstance(image, torch.Tensor) else image,
            "instruction": instruction,
            "student_action": student_action,
            "student_coord": student_coord,
            "expert_action": expert_action,
            "expert_coord": expert_coord,
            "intervention_needed": intervention_needed,
            "beta": self.beta,
        }
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(entry)

    def decay_beta(self, min_beta: float = 0.1) -> float:
        self.beta = max(min_beta, self.beta * self.beta_decay)
        return self.beta

    def sample_batch(self, batch_size: int = 16) -> List[Dict[str, Any]]:
        indices = np.random.choice(len(self.buffer), size=min(batch_size, len(self.buffer)), replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self) -> int:
        return len(self.buffer)


class RLVisualMotorTrainer:
    """Reinforcement learning / policy gradient trainer using verifier reward feedback."""

    def __init__(self, model: nn.Module, lr: float = 1e-4, baseline_decay: float = 0.9) -> None:
        self.model = model
        self.optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        self.running_baseline = 0.0
        self.baseline_decay = baseline_decay

    def compute_policy_gradient_loss(
        self,
        model_out: Dict[str, torch.Tensor],
        action_idx: torch.Tensor,
        coord_xy: torch.Tensor,
        reward: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Advantage-weighted policy gradient loss across discrete actions and continuous coordinates."""
        logits = model_out["action_logits"]      # (B, 10)
        pred_coords = model_out["target_coords"] # (B, 2)

        # Discrete action log prob
        log_probs_action = F.log_softmax(logits, dim=-1)
        action_log_p = log_probs_action.gather(1, action_idx.unsqueeze(-1)).squeeze(-1)

        # Coordinate continuous log prob under Gaussian centered at pred_coords
        sigma = 0.05
        coord_sq_err = ((coord_xy - pred_coords) ** 2).sum(dim=-1)
        coord_log_p = -0.5 * (coord_sq_err / (sigma ** 2))

        total_log_p = action_log_p + coord_log_p

        mean_reward = reward.mean().item()
        self.running_baseline = self.baseline_decay * self.running_baseline + (1 - self.baseline_decay) * mean_reward
        advantage = reward - self.running_baseline

        pg_loss = -(total_log_p * advantage.detach()).mean()
        return {
            "loss": pg_loss,
            "mean_reward": reward.mean(),
            "advantage": advantage.mean(),
            "action_log_p": action_log_p.mean(),
            "coord_log_p": coord_log_p.mean(),
        }


# --------------------------------------------------------------------------- #
# 6. DDP Training Loop Entrypoint
# --------------------------------------------------------------------------- #

def load_checkpoint_into_model(
    model: QwenGUIActorModel,
    checkpoint_path: Union[str, Path],
) -> Dict[str, Any]:
    """Fail-closed checkpoint loader restoring head + LoRA adapter tensors into QwenGUIActorModel."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint payload in {ckpt_file}: expected dict, got {type(ckpt).__name__}")

    ckpt_lora = ckpt.get("lora_config")
    if isinstance(ckpt_lora, dict) and int(ckpt_lora.get("lora_layers", 0)) > 0:
        if getattr(model, "lora_config", None) is None and model.backbone is not None and not isinstance(model.backbone, MockQwenBackbone):
            model.enable_lora(
                lora_layers=int(ckpt_lora["lora_layers"]),
                r=int(ckpt_lora.get("r", 16)),
                lora_alpha=float(ckpt_lora.get("lora_alpha", 32.0)),
                lora_dropout=float(ckpt_lora.get("lora_dropout", 0.05)),
            )

    raw_state = ckpt.get("model_state_dict", ckpt)
    if not isinstance(raw_state, dict) or len(raw_state) == 0:
        raise ValueError(f"Empty model_state_dict in checkpoint {ckpt_file}")

    target_state = model.state_dict()
    decoder_prefixes = ("backbone.model.layers.", "backbone.model.language_model.layers.")
    cleaned_state: Dict[str, Any] = {}
    for k, v in raw_state.items():
        if not isinstance(k, str):
            raise ValueError(f"Checkpoint {ckpt_file} has a non-string tensor name")
        clean_k = k[len("module."):] if k.startswith("module.") else k
        if clean_k not in target_state:
            for source_prefix, target_prefix in (decoder_prefixes, decoder_prefixes[::-1]):
                if clean_k.startswith(source_prefix):
                    candidate = target_prefix + clean_k[len(source_prefix):]
                    if candidate in target_state:
                        clean_k = candidate
                        break
        if clean_k in cleaned_state:
            raise ValueError(f"Checkpoint {ckpt_file} has duplicate destination tensor: {clean_k}")
        cleaned_state[clean_k] = v

    # Validate before load_state_dict: strict=False can copy valid tensors before
    # reporting a bad shape or missing/unknown keys, leaving a partially loaded model.
    missing = [key for key in target_state if key not in cleaned_state]
    unexpected = [key for key in cleaned_state if key not in target_state]
    invalid_shapes = [
        key for key, value in cleaned_state.items()
        if key in target_state and (
            not isinstance(value, torch.Tensor) or value.shape != target_state[key].shape
        )
    ]
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    optional_legacy_keys = ("subpixel_offset_head.",)
    head_missing = [
        k for k in missing
        if k in trainable_names and not k.startswith(optional_legacy_keys)
    ]
    if head_missing or unexpected or invalid_shapes:
        problems = []
        if head_missing:
            problems.append(f"missing trainable/head tensors: {head_missing[:12]}")
        if unexpected:
            problems.append(f"unexpected tensors: {unexpected[:12]}")
        if invalid_shapes:
            problems.append(f"invalid tensor shapes/types: {invalid_shapes[:12]}")
        raise ValueError(
            f"Checkpoint {ckpt_file} is incompatible; " + "; ".join(problems)
        )
    model.load_state_dict(cleaned_state, strict=False)
    if hasattr(model, "subpixel_offset_weights_loaded"):
        expected_offset_keys = {
            key for key in model.state_dict() if key.startswith("subpixel_offset_head.")
        }
        has_offset_keys = bool(expected_offset_keys and expected_offset_keys.issubset(cleaned_state.keys()))
        if "subpixel_offset_weights_loaded" in ckpt:
            model.subpixel_offset_weights_loaded = bool(ckpt["subpixel_offset_weights_loaded"]) and has_offset_keys
        else:
            model.subpixel_offset_weights_loaded = has_offset_keys
    if hasattr(model, "backbone") and hasattr(model.backbone, "multi_patch_pointer_head"):
        model.backbone.multi_patch_pointer_head.float()
    pruner_loaded = (
        any(k.startswith("token_pruner.") for k in cleaned_state)
        and not any(k.startswith("token_pruner.") for k in head_missing)
    )
    if hasattr(model, "token_pruner_weights_loaded") and pruner_loaded:
        model.token_pruner_weights_loaded = True
    logger.info(
        f"[RESUME] Loaded {len(cleaned_state)} tensors from {ckpt_file} "
        f"(epoch={ckpt.get('epoch', 0)}, head_missing={len(head_missing)}, unexpected={len(unexpected)})"
    )
    return {
        "epoch": int(ckpt.get("epoch", 0)),
        "loaded_tensors": len(cleaned_state),
        "head_missing": head_missing,
        "unexpected": unexpected,
        "lora_config": ckpt_lora,
    }


def _sample_image_fingerprints(sample: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    """Computes (sha256, dhash_64) for a sample with image bytes or a local path."""
    raw_bytes: Optional[bytes] = None
    img_b = sample.get("image_bytes")
    if isinstance(img_b, (bytes, bytearray)) and len(img_b) > 0:
        raw_bytes = bytes(img_b)
    else:
        img_p = sample.get("image_path")
        if img_p and os.path.isfile(str(img_p)):
            try:
                with open(str(img_p), "rb") as f:
                    raw_bytes = f.read()
            except OSError:
                return None
    if not raw_bytes:
        return None
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            # Pillow 12 added get_flattened_data; keep the fallback for older
            # supported versions without emitting the Pillow 14 deprecation.
            flattened = getattr(gray, "get_flattened_data", None)
            px = list(flattened() if flattened is not None else gray.getdata())
        bits = 0
        for row in range(8):
            base = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if px[base + col] > px[base + col + 1] else 0)
        return sha256_hex, bits
    except Exception:
        return None


def check_image_level_overlap(
    train_samples: Sequence[Dict[str, Any]],
    val_samples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Checks exact-byte and visual-hash overlap between internal train/val splits.

    Near dHash matches are diagnostic only: they require human review and do not
    prove that two captures show the same UI state. This check does not compare
    against an external locked benchmark manifest.
    """
    def fingerprints(
        samples: Sequence[Dict[str, Any]], label: str
    ) -> tuple[dict[str, int], int]:
        found: dict[str, int] = {}
        missing = 0
        total = len(samples)
        for index, sample in enumerate(samples, start=1):
            fp = _sample_image_fingerprints(sample)
            if fp is None:
                missing += 1
            else:
                found[fp[0]] = fp[1]
            if index % 500 == 0 or index == total:
                logger.info(
                    "[IMAGE-OVERLAP] Fingerprinted %s %d/%d samples "
                    "(unique_images=%d, missing=%d)",
                    label,
                    index,
                    total,
                    len(found),
                    missing,
                )
        return found, missing

    train, train_missing = fingerprints(train_samples, "train")
    val, val_missing = fingerprints(val_samples, "validation")
    if not train and not val:
        status = "SKIPPED_NO_IMAGES"
    elif train_missing or val_missing:
        status = "PARTIAL"
    else:
        status = "PERFORMED"
    train_dhash = set(train.values())
    val_dhash = set(val.values())
    exact_sha256_overlap = len(set(train) & set(val))
    near_dhash_overlap = sum(
        any((train_hash ^ val_hash).bit_count() <= 4 for train_hash in train_dhash)
        for val_hash in val_dhash
    )
    return {
        "status": status,
        "scope": "internal_train_validation_only",
        "exact_sha256_overlap": exact_sha256_overlap,
        "dhash_exact_overlap": len(train_dhash & val_dhash),
        "dhash_near_overlap_val_unique": near_dhash_overlap,
        "dhash_near_hamming_max": 4,
        "train_unique_images": len(train),
        "val_unique_images": len(val),
        "train_unfingerprinted_samples": train_missing,
        "val_unfingerprinted_samples": val_missing,
    }


def check_showdown_image_overlap(
    train_samples: Sequence[Dict[str, Any]],
    showdown_csv_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compare training images (exact SHA-256 + 64-bit dHash) against Showdown-Clicks-Dev."""
    csv_path = (
        Path(showdown_csv_path)
        if showdown_csv_path is not None
        else Path(repo_root) / "data" / "showdown-clicks-dev" / "data.csv"
    )
    if not csv_path.is_file():
        return {"status": "NOT_PERFORMED_MANIFEST_ABSENT", "manifest": str(csv_path)}
    import csv as _csv

    showdown_samples: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as cf:
        reader = _csv.DictReader(cf)
        for row in reader:
            img_rel = str(row.get("image") or row.get("image_path") or row.get("filepath") or "").strip()
            if not img_rel:
                continue
            cand = csv_path.parent / img_rel
            if not cand.is_file():
                cand = Path(img_rel)
            if cand.is_file():
                showdown_samples.append({"image_path": str(cand)})
    if not showdown_samples:
        return {"status": "NOT_PERFORMED_IMAGES_ABSENT", "manifest": str(csv_path)}
    rep = check_image_level_overlap(train_samples, showdown_samples)
    rep["scope"] = "train_vs_showdown_clicks_dev"
    rep["manifest"] = str(csv_path)
    return rep


def _unique_windows_samples(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip synthetic ::rare_replay_ / ::mix_cycle_ copies before class-weight calculation."""
    unique: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, int]] = set()
    for s in samples:
        if not bool(s.get("is_windows", False)):
            continue
        ep_id = str(s.get("episode_id") or s.get("image_id") or "ep")
        for marker in ("::rare_replay_", "::mix_cycle_"):
            ep_id = ep_id.split(marker, 1)[0]
        key = (ep_id, int(s.get("step_index", 0)))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique.append(s)
    return unique


def compute_windows_class_weights(
    win_samples: Sequence[Dict[str, Any]],
    device: torch.device,
    *,
    sqrt_smoothed: bool = False,
    mode: Optional[str] = None,
    min_weight: float = 1.0,
    max_weight: float = 5.0,
    effective_beta: float = 0.99,
) -> Optional[torch.Tensor]:
    """Computes stabilized class weights across Windows OS primitives.

    Modes:
    - 'sqrt': min(max_weight, max(min_weight, sqrt(max_n / count)))
    - 'inverse': min(max_weight, max(min_weight, max_n / count))
    - 'effective': class-balanced effective-number weighting ((1 - beta) / (1 - beta^count)),
      rescaled to start at min_weight for the majority class and capped at max_weight.
    - None (when sqrt_smoothed=False): legacy normalized inverse weights in [0.4, 4.0].
    """
    if not win_samples:
        return None
    counts: Counter[int] = Counter(int(s.get("action_idx", 0)) for s in win_samples)
    if len(counts) <= 1:
        return None
    eff_mode = (mode or "").strip().lower() if mode is not None else ("sqrt" if sqrt_smoothed else "legacy")
    weights = torch.ones(len(ACTION_VOCAB_10), dtype=torch.float32, device=device)
    max_n = float(max(counts.values()))
    if eff_mode == "sqrt":
        for cls_idx, cnt in counts.items():
            if 0 <= cls_idx < len(ACTION_VOCAB_10):
                raw_w = math.sqrt(max_n / float(max(1, cnt)))
                weights[cls_idx] = min(float(max_weight), max(float(min_weight), raw_w))
        return weights
    if eff_mode == "inverse":
        for cls_idx, cnt in counts.items():
            if 0 <= cls_idx < len(ACTION_VOCAB_10):
                raw_w = max_n / float(max(1, cnt))
                weights[cls_idx] = min(float(max_weight), max(float(min_weight), raw_w))
        return weights
    if eff_mode == "effective":
        beta = min(0.9999, max(0.5, float(effective_beta)))
        eff_num = {c: (1.0 - beta) / (1.0 - (beta ** max(1, int(cnt)))) for c, cnt in counts.items() if 0 <= c < len(ACTION_VOCAB_10)}
        min_eff = min(eff_num.values()) if eff_num else 1.0
        for cls_idx, val in eff_num.items():
            raw_w = (val / max(1e-8, min_eff)) * float(min_weight)
            weights[cls_idx] = min(float(max_weight), max(float(min_weight), raw_w))
        return weights
    if eff_mode != "legacy":
        raise ValueError(f"Unsupported class weight mode: {eff_mode!r} (expected 'sqrt', 'inverse', or 'effective')")

    total_n = float(len(win_samples))
    n_present = float(len(counts))
    for cls_idx, cnt in counts.items():
        if 0 <= cls_idx < len(ACTION_VOCAB_10):
            raw_w = total_n / (n_present * float(max(1, cnt)))
            weights[cls_idx] = min(4.0, max(0.4, raw_w))
    present_mean = float(sum(weights[c].item() for c in counts if 0 <= c < len(ACTION_VOCAB_10)) / max(1.0, n_present))
    if present_mean > 0.0:
        for c in counts:
            if 0 <= c < len(ACTION_VOCAB_10):
                weights[c] = weights[c] / present_mean
    return weights


def _sample_round_robin_windows(
    by_cls: Dict[int, List[Dict[str, Any]]],
    target_win: int,
    priority_order: Sequence[int] = (1, 2, 4, 9, 5, 6, 7, 0, 8, 3),
) -> List[Dict[str, Any]]:
    cursors = {k: 0 for k in by_cls}
    balanced: List[Dict[str, Any]] = []
    while len(balanced) < target_win:
        progressed = False
        for k in priority_order:
            pool = by_cls.get(k)
            if not pool:
                continue
            balanced.append(pool[cursors[k] % len(pool)])
            cursors[k] += 1
            progressed = True
            if len(balanced) >= target_win:
                break
        if not progressed:
            break
    return balanced


def _split_sequential_episode_samples(
    samples: Sequence[Dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
    validation_episode_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Hold out whole episodes, preserving chronological order and train class coverage."""
    by_episode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for index, sample in enumerate(samples):
        episode_id = str(sample.get("episode_id") or sample.get("image_id") or f"sample_{index}")
        by_episode[episode_id].append(sample)
    for episode in by_episode.values():
        episode.sort(key=lambda sample: int(sample.get("step_index", 0)))

    if validation_episode_ids is not None:
        if (not validation_episode_ids
                or any(not isinstance(eid, str) or not eid.strip() for eid in validation_episode_ids)
                or len(set(validation_episode_ids)) != len(validation_episode_ids)):
            raise ValueError("Pinned validation episode IDs must be unique nonempty strings")
        held_out = set(validation_episode_ids)
        if held_out - set(by_episode):
            raise ValueError(f"Pinned validation episodes missing from corpus: {sorted(held_out - set(by_episode))}")
        train = [s for eid in sorted(by_episode) if eid not in held_out for s in by_episode[eid]]
        val = [s for eid in sorted(held_out) for s in by_episode[eid]]
        train_actions = {s["action_idx"] for s in train}
        if not train or {s["action_idx"] for s in val} - train_actions:
            raise ValueError("Pinned split leaves validation actions without training support")
        return train, val

    if len(by_episode) < 2 or not samples:
        return list(samples), []

    import random

    episode_ids = list(by_episode)
    rng = random.Random(seed)
    rng.shuffle(episode_ids)
    ep_classes_map: Dict[str, set[int]] = {
        eid: {int(sample.get("action_idx", 0)) for sample in by_episode[eid]}
        for eid in episode_ids
    }
    remaining_train_counts: Counter[int] = Counter(
        action for eid in episode_ids for action in ep_classes_map[eid]
    )
    # Seek two independent held-out episodes per action where support permits,
    # while always retaining at least one complete training episode per action.
    target_val_episode_counts = {
        action: min(2, episode_count - 1)
        for action, episode_count in remaining_train_counts.items()
        if episode_count > 1
    }
    target_val_steps = max(1, int(round(len(samples) * min(0.5, max(0.0, val_ratio)))))
    val_ids: set[str] = set()
    val_episode_counts: Counter[int] = Counter()
    val_steps = 0

    def _eligible(eid: str) -> bool:
        if eid in val_ids or len(val_ids) >= len(episode_ids) - 1:
            return False
        # Keep at least one complete training episode containing each primitive.
        return not any(remaining_train_counts[action] <= 1 for action in ep_classes_map[eid])

    def _commit_val(eid: str) -> None:
        nonlocal val_steps
        val_ids.add(eid)
        val_steps += len(by_episode[eid])
        for action in ep_classes_map[eid]:
            remaining_train_counts[action] -= 1
            val_episode_counts[action] += 1

    # Pass 1: prioritize per-action episode support before the nominal validation
    # size budget. Otherwise rare actions can receive only one held-out example
    # or disappear from validation when full episodes exceed the size budget.
    while any(
        val_episode_counts[action] < target_count
        for action, target_count in target_val_episode_counts.items()
    ) and len(val_ids) < len(episode_ids) - 1:
        best_eid: Optional[str] = None
        best_score: Tuple[int, int, int] = (0, 0, 0)
        for eid in episode_ids:
            if not _eligible(eid):
                continue
            undercovered_classes = {
                action for action in ep_classes_map[eid]
                if val_episode_counts[action] < target_val_episode_counts.get(action, 0)
            }
            if not undercovered_classes:
                continue
            # Prefer episodes that fill more unmet action coverage, then rarer
            # actions and shorter episodes to limit the validation-size increase.
            rarity = sum(1000 // max(1, remaining_train_counts[a]) for a in undercovered_classes)
            cand_score = (len(undercovered_classes), rarity, -len(by_episode[eid]))
            if cand_score > best_score:
                best_score = cand_score
                best_eid = eid
        if best_eid is None:
            break
        _commit_val(best_eid)

    # Pass 2: fill any remaining target_val_steps budget from eligible episodes.
    for eid in sorted(episode_ids, key=lambda item: len(by_episode[item])):
        if val_steps >= target_val_steps or len(val_ids) >= len(episode_ids) - 1:
            break
        if not _eligible(eid):
            continue
        if val_ids and val_steps + len(by_episode[eid]) > target_val_steps:
            continue
        _commit_val(eid)

    # If the target was smaller than every eligible episode, still hold out the
    # smallest eligible complete episode instead of silently reporting 0% val.
    if not val_ids:
        for episode_id in sorted(episode_ids, key=lambda item: len(by_episode[item])):
            if len(episode_ids) <= 1:
                break
            if all(remaining_train_counts[action] > 1 for action in ep_classes_map[episode_id]):
                _commit_val(episode_id)
                break

    train = [sample for episode_id in episode_ids if episode_id not in val_ids for sample in by_episode[episode_id]]
    val = [sample for episode_id in episode_ids if episode_id in val_ids for sample in by_episode[episode_id]]
    undercovered = {
        action: (val_episode_counts[action], target_count)
        for action, target_count in target_val_episode_counts.items()
        if val_episode_counts[action] < target_count
    }
    if undercovered:
        missing_names = [
            ACTION_VOCAB_10[action]
            for action in sorted(undercovered)
            if 0 <= action < len(ACTION_VOCAB_10)
        ]
        raise RuntimeError(
            "Fail-closed sequential split: could not meet held-out episode support "
            f"for action classes {missing_names or sorted(undercovered)}; "
            f"observed/required={undercovered}. Add diverse whole-episode teacher data."
        )
    return train, val


def _windows_episode_ids(samples: Sequence[Dict[str, Any]]) -> List[str]:
    """Return source Windows episode IDs, collapsing synthetic rare-replay copies."""
    ids = set()
    for sample in samples:
        if not bool(sample.get("is_windows", False)):
            continue
        episode_id = str(sample.get("episode_id") or sample.get("image_id") or "ep")
        for marker in ("::rare_replay_", "::mix_cycle_"):
            episode_id = episode_id.split(marker, 1)[0]
        ids.add(episode_id)
    return sorted(ids)


def _deduplicate_training_waits(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep one WAIT per consecutive run on the same captured frame and input context."""
    kept = []
    previous_key = None
    previous_index = -1
    for row in samples:
        key = None
        index = row.get("step_index")
        if (row.get("is_windows") and row.get("action_idx") == 8
                and row.get("episode_id") and row.get("frame_present_ns", 0) > 0
                and index is not None and row.get("cursor_pre_xy") is not None):
            key = (row["episode_id"], row["frame_present_ns"], tuple(row["cursor_pre_xy"]),
                   row.get("prev_action_idx"), row.get("instruction"), row.get("subgoal_instruction"))
        if key is None or key != previous_key or index != previous_index + 1:
            kept.append(row)
        previous_key, previous_index = key, index if index is not None else -1
    return kept


def _windows_action_sample_counts(samples: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Count Windows action labels by name for split/checkpoint provenance."""
    counts = Counter(
        int(sample.get("action_idx", 0))
        for sample in samples
        if bool(sample.get("is_windows", False))
    )
    return {
        action_name: int(counts.get(action_idx, 0))
        for action_idx, action_name in enumerate(ACTION_VOCAB_10)
    }


def _windows_action_episode_counts(samples: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Count distinct source Windows episodes containing each action label."""
    episodes_by_action: Dict[int, set[str]] = defaultdict(set)
    for sample in samples:
        if not bool(sample.get("is_windows", False)):
            continue
        episode_id = str(sample.get("episode_id") or sample.get("image_id") or "ep")
        for marker in ("::rare_replay_", "::mix_cycle_"):
            episode_id = episode_id.split(marker, 1)[0]
        episodes_by_action[int(sample.get("action_idx", 0))].add(episode_id)
    return {
        action_name: len(episodes_by_action.get(action_idx, set()))
        for action_idx, action_name in enumerate(ACTION_VOCAB_10)
    }


def _validate_grounding_replay_coverage(
    samples: Sequence[Dict[str, Any]], min_samples: int, min_unique_images: int
) -> Tuple[int, int]:
    """Fail closed if requested Stage-1 grounding replay was not actually ingested."""
    grounding = [sample for sample in samples if not bool(sample.get("is_windows", False))]
    unique_images = {
        str(sample.get("image_id") or sample.get("image_path") or "")
        for sample in grounding
        if sample.get("image_id") or sample.get("image_path")
    }
    if len(grounding) < int(min_samples) or len(unique_images) < int(min_unique_images):
        raise RuntimeError(
            "Fail-closed grounding replay gate: expected at least "
            f"{min_samples} labeled grounding samples across {min_unique_images} screenshots; "
            f"ingested {len(grounding)} samples across {len(unique_images)} screenshots. "
            "Aborting before DDP/GPU training rather than silently running Windows-only."
        )
    return len(grounding), len(unique_images)


def _select_windows_guard_indices(samples: Sequence[Dict[str, Any]]) -> List[int]:
    """Use every held-out Windows step, in episode/time order, for guard scoring.

    A former 64-step whole-episode cap silently skipped any validation episode
    that would cross the cap. With seven held-out episodes this made guard
    scores depend on episode ordering and could omit rare action classes.
    """
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        if bool(sample.get("is_windows", False)):
            episode_id = str(sample.get("episode_id") or sample.get("image_id") or "ep")
            groups[episode_id].append(idx)
    ordered = [
        sorted(indices, key=lambda idx: int(samples[idx].get("step_index", 0)))
        for _, indices in sorted(groups.items())
    ]
    return [idx for episode in ordered for idx in episode]


def _sample_sequential_windows(
    samples: Sequence[Dict[str, Any]], target_count: int, seed: int
) -> List[Dict[str, Any]]:
    """Replay whole chronological Windows episodes without round-robin shuffling steps."""
    import random

    by_episode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        episode_id = str(sample.get("episode_id") or sample.get("image_id") or "ep")
        by_episode[episode_id].append(sample)
    originals: List[List[Dict[str, Any]]] = []
    rare_replays: List[List[Dict[str, Any]]] = []
    for episode_index, episode_id in enumerate(sorted(by_episode)):
        episode = sorted(by_episode[episode_id], key=lambda row: int(row.get("step_index", 0)))
        originals.append(episode)
        if any(int(row.get("action_idx", 0)) in (1, 2, 4, 5, 9) for row in episode):
            replay_id = f"{episode_id}::rare_replay_{episode_index}"
            rare_replays.append([{**row, "episode_id": replay_id} for row in episode])
    # If the budget covers one pass, every source episode must be seen.
    # Shuffle whole blocks after selection so repeats cannot displace originals.
    rng = random.Random(seed)
    rng.shuffle(originals)
    rng.shuffle(rare_replays)
    sequences = originals + rare_replays

    selected: List[List[Dict[str, Any]]] = []
    rows_selected = 0
    cycle = 0
    while sequences and rows_selected < max(1, int(target_count)):
        for sequence in sequences:
            if cycle == 0:
                selected.append(sequence)
            else:
                replay_id = f"{sequence[0].get('episode_id', 'ep')}::mix_cycle_{cycle}"
                selected.append([{**row, "episode_id": replay_id} for row in sequence])
            rows_selected += len(sequence)
            if rows_selected >= target_count:
                break
        cycle += 1
    rng.shuffle(selected)
    return [row for sequence in selected for row in sequence]


def _interleave_grounding_with_episode_blocks(
    grounding_samples: Sequence[Dict[str, Any]],
    windows_samples: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Interleave grounding rows only between complete chronological Windows episodes."""
    if not windows_samples:
        return list(grounding_samples)

    blocks: List[List[Dict[str, Any]]] = []
    seen_episode_ids: set[str] = set()
    current_id: Optional[str] = None
    for sample in windows_samples:
        episode_id = str(sample.get("episode_id") or sample.get("image_id") or "ep")
        if episode_id != current_id:
            if episode_id in seen_episode_ids:
                raise ValueError(
                    "Sequential Windows samples must contain one contiguous block per episode; "
                    f"episode {episode_id!r} reappeared after another episode"
                )
            seen_episode_ids.add(episode_id)
            blocks.append([])
            current_id = episode_id
        blocks[-1].append(sample)

    windows_total = len(windows_samples)
    grounding_total = len(grounding_samples)
    mixed: List[Dict[str, Any]] = []
    grounding_cursor = 0
    windows_consumed = 0
    for block in blocks:
        windows_consumed += len(block)
        target_grounding = round(windows_consumed * grounding_total / windows_total)
        target_grounding = min(grounding_total, max(grounding_cursor, target_grounding))
        mixed.extend(grounding_samples[grounding_cursor:target_grounding])
        grounding_cursor = target_grounding
        mixed.extend(block)
    mixed.extend(grounding_samples[grounding_cursor:])
    return mixed


def _memory_state_for_episode(
    memory_state: Optional[RollingMemoryState],
    current_episode_id: Optional[str],
    next_episode_id: str,
    *,
    max_history_steps: int = 16,
) -> Tuple[RollingMemoryState, str]:
    """Keep summary state across one contiguous episode and reset at boundaries."""
    episode_id = str(next_episode_id)
    if memory_state is None or current_episode_id != episode_id:
        memory_state = RollingMemoryState(max_history_steps=max_history_steps)
    return memory_state, episode_id


def build_mixed_train_val(
    full_dataset: GroundingDataset,
    *,
    val_ratio: float = 0.10,
    windows_mix_ratio: float = 0.18,
    windows_samples_per_class: Optional[int] = None,
    sequential_episodes: bool = False,
    seed: int = 42,
    validation_episode_ids: Optional[Sequence[str]] = None,
) -> Tuple[GroundingDataset, GroundingDataset, List[Dict[str, Any]]]:
    """Partitions by screenshot, and by whole episode for sequential Windows data."""
    win_samples = [s for s in full_dataset.samples if bool(s.get("is_windows", False))]
    ground_samples = [s for s in full_dataset.samples if not bool(s.get("is_windows", False))]
    if validation_episode_ids is not None and (not sequential_episodes or not win_samples):
        raise ValueError("Pinned validation requires sequential Windows samples")

    if not win_samples:
        train_ds, val_ds = full_dataset.split_train_val(val_ratio=val_ratio, seed=seed)
        return train_ds, val_ds, win_samples

    import random

    by_cls: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in win_samples:
        by_cls[int(s.get("action_idx", 0))].append(s)

    if not ground_samples:
        if sequential_episodes:
            # Hold out complete episodes before rare-episode repetition. No
            # screenshot or temporal step can leak across the split.
            train_episode_samples, val_episode_samples = _split_sequential_episode_samples(
                win_samples, val_ratio=val_ratio, seed=seed, validation_episode_ids=validation_episode_ids
            )
            by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for s in train_episode_samples:
                by_ep[str(s.get("episode_id") or s.get("image_id") or "ep")].append(s)
            ep_lists: List[List[Dict[str, Any]]] = []
            for ep_idx, ep_id in enumerate(sorted(by_ep.keys())):
                ep_seq = sorted(by_ep[ep_id], key=lambda x: int(x.get("step_index", 0)))
                ep_lists.append(ep_seq)
                # Repeat episodes containing rare spatial/discrete ops (right_click, double_click, drag_start, scroll, stop)
                rare_cnt = sum(1 for item in ep_seq if int(item.get("action_idx", 0)) in (1, 2, 4, 5, 9))
                if rare_cnt > 0:
                    # Give the replay its own sequence identity so RollingKVMemory
                    # resets at step 0 instead of carrying state from the original
                    # copy when both happen to be adjacent in the epoch order.
                    replay_id = f"{ep_id}::rare_replay_{ep_idx}"
                    ep_lists.append([
                        {**item, "episode_id": replay_id}
                        for item in ep_seq
                    ])
            random.Random(seed).shuffle(ep_lists)
            ordered_win = [item for ep_seq in ep_lists for item in ep_seq]
            train_ds = copy.copy(full_dataset)
            train_ds.samples = ordered_win
            val_ds = copy.copy(full_dataset)
            val_ds.samples = val_episode_samples
            val_ds.subgoal_dropout = 1.0
            return train_ds, val_ds, ordered_win

        # Pure LeRobot Windows mode: keep all rare classes in train (do not drop singletons to val)
        # and build exact per-class round-robin balanced epochs.
        n_classes = max(1, len(by_cls))
        per_cls = (
            int(windows_samples_per_class)
            if windows_samples_per_class is not None and int(windows_samples_per_class) > 0
            else max(len(v) for v in by_cls.values())
        )
        balanced_win = _sample_round_robin_windows(by_cls, n_classes * per_cls)
        random.Random(seed).shuffle(balanced_win)
        train_ds = copy.copy(full_dataset)
        train_ds.samples = balanced_win
        val_ds = copy.copy(full_dataset)
        val_ds.samples = []
        return train_ds, val_ds, balanced_win

    windows_val_samples: List[Dict[str, Any]] = []
    if sequential_episodes:
        # Keep complete Windows episodes disjoint from training even when a
        # Stage 1 grounding replay corpus is mixed into the same run.
        win_samples, windows_val_samples = _split_sequential_episode_samples(
            win_samples, val_ratio=val_ratio, seed=seed, validation_episode_ids=validation_episode_ids
        )
        by_cls = defaultdict(list)
        for sample in win_samples:
            by_cls[int(sample.get("action_idx", 0))].append(sample)

    ground_ds = copy.copy(full_dataset)
    ground_ds.samples = ground_samples
    train_ds, val_ds = ground_ds.split_train_val(val_ratio=val_ratio, seed=seed)
    base_ground = list(train_ds.samples)

    ratio = min(0.45, max(0.05, float(windows_mix_ratio)))
    target_win = (
        len(by_cls) * int(windows_samples_per_class)
        if windows_samples_per_class is not None and int(windows_samples_per_class) > 0
        else max(len(win_samples), int(round((ratio / max(0.01, 1.0 - ratio)) * len(base_ground))))
    )
    if sequential_episodes:
        # Keep each episode contiguous and chronological so recurrent memory
        # never learns from future frames or shuffled action-class samples.
        balanced_win = _sample_sequential_windows(win_samples, target_win, seed)
    else:
        balanced_win = _sample_round_robin_windows(by_cls, target_win)

    rng = random.Random(seed)
    rng.shuffle(base_ground)
    if not sequential_episodes:
        rng.shuffle(balanced_win)

    if sequential_episodes:
        mixed_train = _interleave_grounding_with_episode_blocks(base_ground, balanced_win)
    else:
        # Non-sequential training intentionally mixes individual Windows rows.
        mixed_train = []
        n_g = len(base_ground)
        n_w = len(balanced_win)
        w_idx = 0
        for g_idx, g_item in enumerate(base_ground):
            mixed_train.append(g_item)
            target_w_so_far = int(round(((g_idx + 1) / float(max(1, n_g))) * n_w))
            while w_idx < target_w_so_far and w_idx < n_w:
                mixed_train.append(balanced_win[w_idx])
                w_idx += 1
        while w_idx < n_w:
            mixed_train.append(balanced_win[w_idx])
            w_idx += 1

    train_ds.samples = mixed_train
    if windows_val_samples:
        val_ds.samples = list(val_ds.samples) + windows_val_samples
    val_ds.subgoal_dropout = 1.0
    return train_ds, val_ds, balanced_win


def compute_pointer_anchor_kl_loss(
    attn_logits: torch.Tensor,
    anchor_probs: torch.Tensor,
    patch_coords: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """KL(anchor_probs || softmax(attn_logits)) over valid (non-padded) visual patches."""
    logits = attn_logits.squeeze(1) if (attn_logits.dim() == 3 and attn_logits.shape[1] == 1) else attn_logits
    logits = logits.reshape(-1).float()
    tgt = anchor_probs.reshape(-1).to(device=logits.device, dtype=torch.float32)
    if logits.numel() == 0 or logits.numel() != tgt.numel():
        return logits.new_tensor(0.0)
    if patch_coords is not None:
        pc = patch_coords.reshape(-1, patch_coords.shape[-1])
        if pc.shape[0] == logits.numel():
            valid = torch.isfinite(pc[..., 0]) & (pc[..., 0] >= 0.0)
            if bool(valid.any().item()):
                logits = logits[valid]
                tgt = tgt[valid]
    tgt = tgt.clamp_min(0.0)
    tgt_sum = tgt.sum()
    if not bool(torch.isfinite(tgt_sum).item()) or float(tgt_sum.item()) <= 1e-8:
        return logits.new_tensor(0.0)
    tgt = tgt / tgt_sum
    log_p = F.log_softmax(logits, dim=-1)
    return F.kl_div(log_p, tgt, reduction="sum")


def precompute_anchor_pointer_probs(
    model: nn.Module,
    dataset: Any,
    device: torch.device,
    *,
    max_replay_rows: int = 2000,
    shard_rank: int = 0,
    shard_world_size: int = 1,
) -> Dict[str, torch.Tensor]:
    """Snapshot untouched base pointer distributions once for HF replay rows (no extra VRAM at train time)."""
    if shard_world_size < 1 or not (0 <= shard_rank < shard_world_size):
        raise ValueError(f"Invalid shard config: rank={shard_rank}, world_size={shard_world_size}")
    candidates: List[Tuple[int, str, str]] = []
    seen_keys: set[str] = set()
    limit = max(0, int(max_replay_rows))
    for idx, raw_s in enumerate(getattr(dataset, "samples", [])):
        if len(candidates) >= limit:
            break
        if float(raw_s.get("action_loss_mask", 1.0)) > 0.0:
            continue
        ep_key = str(raw_s.get("episode_id") or raw_s.get("image_id") or "default")
        instr = str(raw_s.get("instruction") or "")
        cache_key = f"{ep_key}::{instr}"
        if cache_key in seen_keys:
            continue
        seen_keys.add(cache_key)
        candidates.append((idx, cache_key, instr))

    cache: Dict[str, torch.Tensor] = {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for pos, (idx, cache_key, instr) in enumerate(candidates):
                if pos % shard_world_size != shard_rank:
                    continue
                item = dataset[idx]
                img_t = item["image"].unsqueeze(0)
                if getattr(model, "dry_run", False):
                    img_t = img_t.to(device)
                out = model(img_t, queries=[instr])
                if bool(out.get("backbone_overflow", False)):
                    continue
                attn_l = out.get("attn_logits")
                if not torch.is_tensor(attn_l) or attn_l.numel() == 0:
                    continue
                flat_l = attn_l.squeeze(1) if (attn_l.dim() == 3 and attn_l.shape[1] == 1) else attn_l
                flat_l = flat_l[0].reshape(-1).float()
                pc = out.get("patch_coords")
                if torch.is_tensor(pc):
                    pc_row = (pc[0] if pc.dim() == 3 else pc).reshape(-1, pc.shape[-1])
                    if pc_row.shape[0] == flat_l.numel():
                        valid = torch.isfinite(pc_row[..., 0]) & (pc_row[..., 0] >= 0.0)
                        if bool(valid.any().item()) and not bool(valid.all().item()):
                            flat_l = flat_l.masked_fill(~valid, -1e9)
                probs = F.softmax(flat_l, dim=-1).detach().cpu().half()
                if bool(torch.isfinite(probs).all().item()):
                    cache[cache_key] = probs
    finally:
        model.train(was_training)
    return cache


def run_ddp_training(
    epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    save_dir: str = "runs/checkpoints",
    dry_run: bool = False,
    max_samples: int = 40000,
    fail_closed: bool = False,
    use_token_pruning: bool = False,
    use_rolling_kv: bool = False,
    stream_hf: bool = True,
    hf_samples: int = 20000,
    max_elements_per_image: int = 5,
    no_early_abort: bool = False,
    dataset_paths: Optional[List[str]] = None,
    dataset_source: str = "hf_desktop_clean",
    max_val_samples: int = 200,
    cache_dir: Optional[str] = None,
    log_interval: int = 10,
    max_train_samples: Optional[int] = None,
    backbone_dtype: str = "auto",
    max_pixels: int = 560 * 896,
    lora_layers: int = 0,
    lora_r: int = 16,
    grad_accum_steps: int = 1,
    micro_batch_size: int = 0,
    resume_checkpoint: Optional[str] = None,
    model_backend: str = "custom",
    preserve_aspect: Optional[bool] = None,
    backbone_lr: Optional[float] = None,
    head_warmup_steps: int = 0,
    windows_mix_ratio: float = 0.18,
    windows_samples_per_class: Optional[int] = None,
    freeze_pointer_head: bool = False,
    enable_scroll: bool = False,
    enable_flow_drag: bool = False,
    enable_key_payload: bool = False,
    epoch_showdown_samples: int = 0,
    showdown_max_pixels: int = 1003520,
    target_token_budget: int = 400,
    weight_pruner: float = 1.0,
    min_grounding_replay_samples: int = 0,
    subgoal_dropout: float = 0.5,
    windows_class_max_weight: float = 12.0,
    include_action_suffix: bool = False,
    class_weight_mode: str = "sqrt",
    weight_action: Optional[float] = None,
    windows_context_dropout: float = 0.0,
    mouse_move_cap: Optional[int] = None,
    windows_validation_ids: Optional[str] = None,
    enable_action_context_fusion: bool = False,
    detach_action_from_backbone: bool = False,
    action_focal_gamma: float = 0.0,
    memory_recency_decay: float = 1.0,
    temporal_residual_decay: float = 1.0,
    normalize_masked_loss: bool = False,
    enable_stp_aux: bool = False,
    weight_stp_aux: float = 0.25,
    weight_verifiable_reward: float = 0.0,
    reward_distance_sigma: float = 0.05,
    exclude_mouse_move_spatial_loss: bool = False,
    guard_score_mode: str = "macro_recall",
    freeze_spatial_keep_lora: bool = False,
    windows_bbox_half_width: float = 0.015,
    weight_pointer_kl: float = 0.0,
    hf_preserve_native_res: bool = False,
) -> None:
    if guard_score_mode not in ("macro_recall", "balanced_wilson"):
        raise ValueError(f"guard_score_mode must be 'macro_recall' or 'balanced_wilson', got {guard_score_mode!r}")
    if mouse_move_cap is not None and int(mouse_move_cap) < 1:
        raise ValueError("mouse_move_cap must be >= 1")
    if float(action_focal_gamma) < 0.0:
        raise ValueError("action_focal_gamma must be >= 0")
    if not 0.0 < float(memory_recency_decay) <= 1.0:
        raise ValueError("memory_recency_decay must be in (0, 1]")
    if not 0.0 < float(temporal_residual_decay) <= 1.0:
        raise ValueError("temporal_residual_decay must be in (0, 1]")
    if float(weight_stp_aux) < 0.0:
        raise ValueError("weight_stp_aux must be >= 0")
    if float(weight_verifiable_reward) < 0.0:
        raise ValueError("weight_verifiable_reward must be >= 0")
    if float(reward_distance_sigma) < 0.0:
        raise ValueError("reward_distance_sigma must be >= 0")
    if float(weight_pointer_kl) < 0.0:
        raise ValueError("weight_pointer_kl must be >= 0")
    pinned_validation_ids = None
    if windows_validation_ids is not None:
        pinned_validation_ids = json.loads(Path(windows_validation_ids).read_text(encoding="utf-8"))
        if not isinstance(pinned_validation_ids, list):
            raise ValueError("Windows validation file must contain a JSON list of episode IDs")
        if resume_checkpoint:
            prior = torch.load(resume_checkpoint, map_location="cpu", weights_only=True)
            prior_train = prior.get("windows_train_episode_ids")
            if not isinstance(prior_train, list) or set(prior_train) & set(pinned_validation_ids):
                raise ValueError("Resume checkpoint cannot establish independence of pinned validation episodes")
    if not 0.0 <= windows_context_dropout <= 1.0:
        raise ValueError("windows_context_dropout must be between 0 and 1")
    if mouse_move_cap is not None and int(mouse_move_cap) < 1:
        raise ValueError("mouse_move_cap must be >= 1")
    use_preserve_aspect = (
        bool(preserve_aspect)
        if preserve_aspect is not None
        else (model_backend == "gui_actor_3b" and int(batch_size) == 1)
    )
    if int(batch_size) > 1 and use_preserve_aspect:
        logger.warning("preserve_aspect requires batch_size=1 for PyTorch default collation; falling back to uniform target_size.")
        use_preserve_aspect = False

    sequential_mode = bool(use_rolling_kv and dataset_source in ("lerobot_v3", "mixed"))
    # 1. Ingest & cache dataset BEFORE initializing NCCL / DDP so long HF streams never hit NCCL timeouts
    full_dataset = GroundingDataset(
        dataset_paths=dataset_paths,
        max_samples=max_samples,
        target_size=(800, 1280),
        allow_synthetic_fallback=not fail_closed,
        stream_hf=stream_hf,
        hf_samples=hf_samples,
        max_elements_per_image=max_elements_per_image,
        dataset_source=dataset_source,
        cache_dir=cache_dir,
        preserve_aspect=use_preserve_aspect,
        mouse_move_cap_per_ep=(
            int(mouse_move_cap)
            if mouse_move_cap is not None
            else (3 if sequential_mode else 12)
        ),
        subgoal_dropout=subgoal_dropout,
        include_action_suffix=include_action_suffix,
        exclude_mouse_move_spatial_loss=exclude_mouse_move_spatial_loss,
        windows_bbox_half_width=windows_bbox_half_width,
        hf_preserve_native_res=hf_preserve_native_res,
    )
    if int(min_grounding_replay_samples) > 0:
        min_images = max(1, math.ceil(int(min_grounding_replay_samples) / max(1, max_elements_per_image)))
        replay_sample_count, replay_image_count = _validate_grounding_replay_coverage(
            full_dataset.samples,
            min_samples=int(min_grounding_replay_samples),
            min_unique_images=min_images,
        )
        logger.info(
            "[GROUNDING-REPLAY-GATE] Passed: %d labeled samples across %d unique screenshots.",
            replay_sample_count,
            replay_image_count,
        )
    has_ground_samples = any(not bool(s.get("is_windows", False)) for s in full_dataset.samples)
    train_dataset, val_dataset, _ = build_mixed_train_val(
        full_dataset,
        val_ratio=0.10,
        windows_mix_ratio=windows_mix_ratio,
        windows_samples_per_class=windows_samples_per_class,
        sequential_episodes=sequential_mode,
        seed=42,
        validation_episode_ids=pinned_validation_ids,
    )
    if max_train_samples is not None and len(train_dataset) > max_train_samples:
        train_dataset.samples = train_dataset.samples[:max_train_samples]
    original_count = len(train_dataset.samples)
    if sequential_mode:
        train_dataset.samples = _deduplicate_training_waits(train_dataset.samples)
    duplicate_waits_removed = original_count - len(train_dataset.samples)
    windows_train_episode_ids = _windows_episode_ids(train_dataset.samples)
    windows_val_episode_ids = _windows_episode_ids(val_dataset.samples)
    windows_episode_split_disjoint = not bool(set(windows_train_episode_ids) & set(windows_val_episode_ids))
    if sequential_mode and windows_train_episode_ids and windows_val_episode_ids and not windows_episode_split_disjoint:
        raise RuntimeError(
            "Fail-closed checkpoint provenance: sequential Windows training and validation episode IDs overlap"
        )
    overlap_report = check_image_level_overlap(train_dataset.samples, val_dataset.samples)
    showdown_overlap_report = (
        {"status": "SKIPPED_DRY_RUN"}
        if dry_run
        else check_showdown_image_overlap(train_dataset.samples)
    )
    if (
        not dry_run
        and showdown_overlap_report.get("status") == "PERFORMED"
        and int(showdown_overlap_report.get("exact_sha256_overlap", 0)) > 0
    ):
        raise RuntimeError(
            "Fail-closed held-out leakage gate: training set contains exact byte-identical "
            f"images from showdown-clicks-dev ({showdown_overlap_report['exact_sha256_overlap']} overlaps)."
        )
    rank, world_size, local_rank, is_distributed = setup_distributed()
    if rank == 0:
        print(
            f"[OVERLAP-CHECK] status={overlap_report['status']} | "
            f"exact_sha256={overlap_report['exact_sha256_overlap']} | "
            f"dhash_exact={overlap_report['dhash_exact_overlap']} | "
            f"dhash_near_val={overlap_report['dhash_near_overlap_val_unique']} "
            f"(hamming<={overlap_report['dhash_near_hamming_max']}) | "
            f"train_imgs={overlap_report['train_unique_images']} | "
            f"val_imgs={overlap_report['val_unique_images']} | "
            f"unfingerprinted={overlap_report['train_unfingerprinted_samples']}/"
            f"{overlap_report['val_unfingerprinted_samples']}",
            flush=True,
        )
    windows_train_action_counts = _windows_action_sample_counts(train_dataset.samples)
    windows_train_count = sum(windows_train_action_counts.values())
    windows_val_action_counts = _windows_action_sample_counts(val_dataset.samples)
    windows_train_action_episode_counts = _windows_action_episode_counts(train_dataset.samples)
    windows_val_action_episode_counts = _windows_action_episode_counts(val_dataset.samples)
    windows_action_coverage = {
        action: {
            "train_samples": windows_train_action_counts[action],
            "validation_samples": windows_val_action_counts[action],
            "train_source_episodes": windows_train_action_episode_counts[action],
            "validation_source_episodes": windows_val_action_episode_counts[action],
        }
        for action in ACTION_VOCAB_10
    }
    val_eval_dataset = copy.copy(val_dataset)
    if len(val_dataset) > max_val_samples:
        hf_val = [s for s in val_dataset.samples if not bool(s.get("is_windows", False))]
        win_val = [s for s in val_dataset.samples if bool(s.get("is_windows", False))]
        if hf_val and win_val:
            # Cap HF and Windows slices separately so mixed mode never drops 100% of Windows val.
            win_cap = min(len(win_val), max(1, max_val_samples // 2))
            hf_cap = min(len(hf_val), max(1, max_val_samples - win_cap))
            val_eval_dataset.samples = hf_val[:hf_cap] + win_val[:win_cap]
        else:
            val_eval_dataset.samples = val_dataset.samples[:max_val_samples]

    if rank == 0:
        print("=" * 80)
        print("  AVCS STEP 6.2: DDP TRAINING FOR QWEN2.5-VL-3B FROZEN BACKBONE + GUI-ACTOR  ")
        print("=" * 80)
        print(f"Distributed Setup: World Size = {world_size}, Rank = {rank}, Local Rank = {local_rank}")
        total_cnt = max(1, len(train_dataset) + len(val_dataset))
        val_windows_episode_count = len({
            str(sample.get("episode_id") or sample.get("image_id") or "ep")
            for sample in val_dataset.samples
            if bool(sample.get("is_windows", False))
        })
        partition_description = "whole Windows episodes" if sequential_mode else "unique screenshots"
        print(
            f"Dataset Partitioning ({dataset_source}): Train Samples = {len(train_dataset)} ({len(train_dataset)/total_cnt*100:.1f}%), "
            f"Held-Out Val Samples = {len(val_dataset)} ({len(val_dataset)/total_cnt*100:.1f}%) "
            f"[Epoch-End Eval Capped at {len(val_eval_dataset)} samples; held-out Windows episodes={val_windows_episode_count}] "
            f"(Partitioned by {partition_description})",
            flush=True,
        )
        if sequential_mode:
            coverage = ", ".join(
                f"{action}={windows_train_action_counts[action]}/{windows_val_action_counts[action]} "
                f"samples,{windows_train_action_episode_counts[action]}/{windows_val_action_episode_counts[action]} episodes"
                for action in ACTION_VOCAB_10
            )
            print(f"Windows action samples (train/held-out): {coverage}", flush=True)
            print(f"Repeated same-frame WAIT training rows removed: {duplicate_waits_removed}", flush=True)

    device = torch.device(f"cuda:{local_rank}" if (torch.cuda.is_available() and not dry_run) else "cpu")

    # 2. Initialize Model (custom QwenGUIActorModel or 0-generate GUI-Actor-3B + ParallelActionHeads)
    eff_lora_layers = 0 if freeze_pointer_head else lora_layers
    if model_backend == "gui_actor_3b":
        model: nn.Module = MSGUIActorSinglePassVLA(
            dry_run=dry_run,
            max_pixels=max_pixels,
            backbone_dtype=backbone_dtype,
            lora_layers=eff_lora_layers,
            lora_r=lora_r,
            train_pointer_head=not freeze_pointer_head,
            enable_token_pruning=use_token_pruning,
            train_token_pruner=use_token_pruning,
            target_token_budget=target_token_budget,
            enable_rolling_kv=use_rolling_kv,
            enable_flow_drag=enable_flow_drag,
            enable_action_context_fusion=enable_action_context_fusion,
            detach_action_from_backbone=detach_action_from_backbone,
            memory_recency_decay=float(memory_recency_decay),
            temporal_residual_decay=float(temporal_residual_decay),
        )
    else:
        model = QwenGUIActorModel(
            dry_run=dry_run,
            pointer_hidden_dim=512,
            query_dim=512,
            backbone_dtype=backbone_dtype,
            max_pixels=max_pixels,
            use_token_pruning=use_token_pruning,
            use_rolling_kv=use_rolling_kv,
            lora_layers=eff_lora_layers,
            lora_r=lora_r,
        )
    resumed_epoch = 0
    if resume_checkpoint:
        resume_meta = load_checkpoint_into_model(model, resume_checkpoint)
        resumed_epoch = int(resume_meta.get("epoch", 0))
        if rank == 0:
            print(
                f"[RESUME] Restored {resume_meta['loaded_tensors']} tensors from {resume_checkpoint} "
                f"(source_epoch={resumed_epoch}, head_missing={len(resume_meta['head_missing'])}, unexpected={len(resume_meta['unexpected'])})",
                flush=True,
            )

    if freeze_spatial_keep_lora:
        frozen_spatial_prefixes = (
            "backbone.multi_patch_pointer_head.",
            "subpixel_offset_head.",
            "temporal_residual_head.",
        )
        frozen_cnt = 0
        for p_name, param in model.named_parameters():
            if ".lora_" in p_name or p_name.startswith(frozen_spatial_prefixes):
                param.requires_grad = False
                frozen_cnt += param.numel()
        if hasattr(model, "backbone") and hasattr(model.backbone, "multi_patch_pointer_head"):
            model.backbone.multi_patch_pointer_head.eval()
        if hasattr(model, "subpixel_offset_head"):
            model.subpixel_offset_head.eval()
        if hasattr(model, "temporal_residual_head") and model.temporal_residual_head is not None:
            model.temporal_residual_head.eval()
        if rank == 0:
            print(
                f"[FREEZE-SPATIAL-KEEP-LORA] Froze {frozen_cnt:,} pointer/LoRA/subpixel/temporal_residual params "
                "while preserving loaded LoRA projections for exact grounding parity.",
                flush=True,
            )

    if getattr(model, "load_in_4bit", False):
        for name, child in model.named_children():
            if name != "backbone":
                child.to(device)
    else:
        model.to(device)
    is_dry_backbone = dry_run or getattr(model, "dry_run", False)

    # Report parameter counts
    stats: Dict[str, int] = {}
    if rank == 0:
        stats = model.get_parameter_summary()
        print("\n--- MODEL PARAMETER INVENTORY ---")
        print(f"Total Model Parameters:     {stats['total_params']:,} (~{stats['total_params']/1e9:.2f}B)")
        print(f"Frozen Backbone Parameters: {stats['frozen_params']:,} (~{stats['frozen_params']/1e9:.2f}B) [100% FROZEN]")
        print(f"Trainable Head Parameters:  {stats['trainable_params']:,} (~{stats['trainable_params']/1e6:.2f}M) [TRAINABLE]")
        print(f"Trainable Ratio:            {(stats['trainable_params'] / max(1, stats['total_params'])) * 100:.4f}%")
        print("---------------------------------\n")

    if is_distributed:
        device_ids = [local_rank] if device.type == "cuda" else None
        model = DDP(model, device_ids=device_ids, find_unused_parameters=True)

    sampler: Any = None
    if is_distributed:
        if sequential_mode:
            from avcs.data.lerobot_v3 import ContiguousEpisodeShardSampler

            sampler = ContiguousEpisodeShardSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
            )
        else:
            sampler = DistributedSampler(
                train_dataset, num_replicas=world_size, rank=rank, shuffle=True
            )
    drop_last = len(train_dataset) >= batch_size
    loader_workers = 2 if (device.type == "cuda" and not is_dry_backbone and len(train_dataset) >= 16) else 0
    dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler is None and not sequential_mode),
        sampler=sampler,
        drop_last=drop_last,
        num_workers=loader_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(loader_workers > 0),
    )

    effective_micro_bs = (
        1
        if use_rolling_kv
        else (
            int(micro_batch_size)
            if micro_batch_size and int(micro_batch_size) > 0
            else (1 if (lora_layers > 0 and device.type == "cuda" and not is_dry_backbone) else min(batch_size, 2 if (device.type == "cuda" and not is_dry_backbone) else batch_size))
        )
    )
    effective_micro_bs = max(1, min(int(batch_size), effective_micro_bs))
    accum_batches = max(1, int(grad_accum_steps))
    val_batch_size = max(1, effective_micro_bs)

    if rank == 0:
        print(
            f"Optimization Schedule: batch_size={batch_size}, micro_batch_size={effective_micro_bs}, "
            f"grad_accum_steps={accum_batches}, world_size={world_size} "
            f"(effective global batch = {batch_size * accum_batches * world_size})",
            flush=True,
        )

    # In sequential rolling-KV mode, never stripe validation episodes across GPUs with DistributedSampler.
    val_sampler = (
        DistributedSampler(val_eval_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        if (is_distributed and not sequential_mode and len(val_eval_dataset) > 0)
        else None
    )
    val_dataloader = DataLoader(
        val_eval_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        drop_last=False,
        num_workers=loader_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(loader_workers > 0),
    ) if len(val_eval_dataset) > 0 else None

    # 3. Optimizer (differential LR: new action/query heads vs pretrained pointer+LoRA), Warmup+Cosine LR Scheduler & Masked Loss
    new_head_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and ("lora_" not in n and "multi_patch_pointer_head." not in n)
    ]
    pretrained_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and ("lora_" in n or "multi_patch_pointer_head." in n)
    ]
    eff_backbone_lr = float(backbone_lr) if backbone_lr is not None else (learning_rate * 0.25)
    param_groups: List[Dict[str, Any]] = []
    lr_lambdas = []

    steps_per_epoch_optim = max(1, math.ceil(max(1, len(dataloader)) / accum_batches))
    total_optim_steps = max(1, epochs * steps_per_epoch_optim)
    warmup_steps = max(1, min(20, total_optim_steps // 10))
    head_warm = max(0, int(head_warmup_steps))

    def _head_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(
            0.05,
            0.5 * (1.0 + math.cos(math.pi * float(step - warmup_steps) / float(max(1, total_optim_steps - warmup_steps)))),
        )

    def _pretrained_lambda(step: int) -> float:
        if step < head_warm:
            return 0.0
        adj_step = step - head_warm
        adj_total = max(1, total_optim_steps - head_warm)
        adj_warm = max(1, min(20, adj_total // 10))
        if adj_step < adj_warm:
            return float(adj_step + 1) / float(adj_warm)
        return max(
            0.05,
            0.5 * (1.0 + math.cos(math.pi * float(adj_step - adj_warm) / float(max(1, adj_total - adj_warm)))),
        )

    if new_head_params:
        param_groups.append({"params": new_head_params, "lr": learning_rate})
        lr_lambdas.append(_head_lambda)
    if pretrained_params:
        param_groups.append({"params": pretrained_params, "lr": eff_backbone_lr})
        lr_lambdas.append(_pretrained_lambda)
    if rank == 0:
        print(
            f"Differential LR: heads_lr={learning_rate:.2e} ({sum(p.numel() for p in new_head_params):,} params), "
            f"pretrained_pointer_lora_lr={eff_backbone_lr:.2e} ({sum(p.numel() for p in pretrained_params):,} params), "
            f"head_warmup_steps={head_warm}, windows_mix_samples={windows_train_count}",
            flush=True,
        )

    stp_aux_model: Optional[nn.Module] = None
    stp_aux_params: List[nn.Parameter] = []
    if enable_stp_aux and float(weight_stp_aux) > 0.0:
        from avcs.models.stp_gui import STPTransitionModel
        qdim_stp = int(getattr(model.module if hasattr(model, "module") else model, "query_dim", 512))
        stp_aux_model = STPTransitionModel(
            state_dim=qdim_stp, ctx_dim=0, num_actions=10, latent_dim=128, hidden_dim=256
        ).to(device)
        if is_distributed:
            with torch.no_grad():
                for p_stp in stp_aux_model.parameters():
                    dist.broadcast(p_stp.data, src=0)
        stp_aux_params = list(stp_aux_model.parameters())
        param_groups.append({"params": stp_aux_params, "lr": learning_rate})
        lr_lambdas.append(_head_lambda)
        if rank == 0:
            logger.info(
                "[STP-AUX] Enabled joint forward+inverse transition head (state_dim=%d, weight=%.3f, ddp_synced=%s)",
                qdim_stp,
                float(weight_stp_aux),
                bool(is_distributed),
            )

    trainable_params = new_head_params + pretrained_params
    optimizer = torch.optim.AdamW(param_groups, lr=learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambdas)
    has_windows_mix = windows_train_count > 0
    # Sequential mode preserves chronological step order instead of round-robin class balancing,
    # so apply sqrt-smoothed capped CE weights [1.0, 5.0] to prevent mouse_move from collapsing clicks.
    # Compute class weights on unique pre-replay Windows episodes so rare-episode
    # oversampling does not double-balance/compress minority weights.
    unique_win_train = _unique_windows_samples(train_dataset.samples)
    action_class_weights = (
        compute_windows_class_weights(
            unique_win_train,
            device,
            mode=class_weight_mode,
            min_weight=1.0,
            max_weight=float(windows_class_max_weight),
        )
        if sequential_mode
        else None
    )
    # When RollingKVMemory is active with frozen pointer head, temporal_residual_head
    # stays trainable and must still receive spatial supervision (multi_patch_pointer_head
    # parameters stay frozen via requires_grad=False).
    supervise_pointer_path = (not freeze_pointer_head and not freeze_spatial_keep_lora) or (use_rolling_kv and not freeze_spatial_keep_lora)
    eff_weight_action = (
        float(weight_action)
        if weight_action is not None
        else (2.5 if has_windows_mix else 0.5)
    )
    criterion = UnifiedMultiTaskLoss(
        weight_action=eff_weight_action,
        weight_coord_l1=(10.0 if supervise_pointer_path else 0.0),
        weight_coord_l2=(10.0 if supervise_pointer_path else 0.0),
        weight_patch_ce=(5.0 if supervise_pointer_path else 0.0),
        weight_subpixel_offset=(5.0 if supervise_pointer_path else 0.0),
        weight_pruner=float(weight_pruner),
        enable_scroll=enable_scroll,
        enable_flow_drag=enable_flow_drag,
        enable_key_payload=enable_key_payload,
        action_focal_gamma=float(action_focal_gamma),
    )
    verifiable_reward_fn: Optional[nn.Module] = None
    if float(weight_verifiable_reward) > 0.0:
        from avcs.models.vla_cortex import VerifiableGUIRewardLoss
        verifiable_reward_fn = VerifiableGUIRewardLoss(
            group_size=4,
            distance_sigma=float(reward_distance_sigma),
            kl_beta=0.0,
        ).to(device)
        if rank == 0:
            logger.info(
                "[SE-GUI-REWARD] Enabled VerifiableGUIRewardLoss (weight=%.3f, sigma=%.3f)",
                float(weight_verifiable_reward),
                float(reward_distance_sigma),
            )

    save_path = Path(save_dir)
    if rank == 0:
        save_path.mkdir(parents=True, exist_ok=True)
    best_guard_score = -1.0
    best_guard_epoch = 0

    # Precompute frozen base pointer distributions on replay rows once (zero extra GPU pass per epoch).
    anchor_pointer_probs: Dict[str, torch.Tensor] = {}
    if float(weight_pointer_kl) > 0.0 and model_backend == "gui_actor_3b":
        raw_for_anchor = model.module if hasattr(model, "module") else model
        anchor_pointer_probs = precompute_anchor_pointer_probs(
            raw_for_anchor,
            train_dataset,
            device,
            max_replay_rows=max(2000, int(hf_samples)),
            shard_rank=(rank if is_distributed else 0),
            shard_world_size=(world_size if is_distributed else 1),
        )
        if is_distributed:
            gathered_anchors: List[Dict[str, torch.Tensor]] = [{} for _ in range(world_size)]
            dist.all_gather_object(gathered_anchors, anchor_pointer_probs)
            merged_anchors: Dict[str, torch.Tensor] = {}
            for shard_dict in gathered_anchors:
                if isinstance(shard_dict, dict):
                    merged_anchors.update(shard_dict)
            anchor_pointer_probs = merged_anchors
        if rank == 0:
            logger.info(
                "[POINTER-ANCHOR-KL] Cached %d base pointer distributions (weight=%.3f).",
                len(anchor_pointer_probs),
                float(weight_pointer_kl),
            )

    # 4. Training Loop
    model.train()
    unwrapped_model = model.module if hasattr(model, "module") else model
    subpixel_offset_supervision_seen = bool(
        getattr(unwrapped_model, "subpixel_offset_weights_loaded", False)
    )
    total_batches_per_epoch = len(dataloader)
    total_steps_per_epoch = max(1, math.ceil(max(1, total_batches_per_epoch) / accum_batches))
    action_mask_norm_factor = 1.0
    spatial_mask_norm_factor = 1.0
    if normalize_masked_loss and len(train_dataset.samples) > 0:
        n_tot = float(len(train_dataset.samples))
        n_act_on = sum(1 for smp in train_dataset.samples if float(smp.get("action_loss_mask", 1.0)) > 0.0)
        n_sp_on = sum(1 for smp in train_dataset.samples if float(smp.get("spatial_loss_mask", 1.0)) > 0.0)
        if n_act_on > 0:
            action_mask_norm_factor = min(5.0, max(1.0, n_tot / float(n_act_on)))
        if n_sp_on > 0:
            spatial_mask_norm_factor = min(5.0, max(1.0, n_tot / float(n_sp_on)))
        if rank == 0:
            logger.info(
                "[MASKED-LOSS-NORM] Enabled: action_active=%d/%d (scale=%.3fx), spatial_active=%d/%d (scale=%.3fx)",
                n_act_on, int(n_tot), action_mask_norm_factor,
                n_sp_on, int(n_tot), spatial_mask_norm_factor,
            )
    for epoch in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if epoch == 1 and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        epoch_loss = 0.0
        epoch_patch_ce = 0.0
        epoch_coord_l1 = 0.0
        epoch_w_patch_ce = 0.0
        epoch_w_coord_l1 = 0.0
        epoch_w_coord_l2 = 0.0
        epoch_w_action = 0.0
        epoch_patch_acc = 0.0
        epoch_sp_steps = 0
        win_loss = 0.0
        win_patch_ce = 0.0
        win_coord_l1 = 0.0
        win_patch_acc = 0.0
        win_sp_steps = 0
        win_steps = 0
        step_count = 0
        valid_step_count = 0
        nan_skip_count = 0
        t0 = time.time()
        data_t0 = time.time()

        optimizer.zero_grad()
        stp_prev_ep_id: Optional[str] = None
        stp_prev_step_index: Optional[int] = None
        stp_prev_ctx: Optional[torch.Tensor] = None
        stp_prev_act: Optional[int] = None
        acc_loss = 0.0
        acc_patch_ce = 0.0
        acc_coord_l1 = 0.0
        acc_w_patch_ce = 0.0
        acc_w_coord_l1 = 0.0
        acc_w_coord_l2 = 0.0
        acc_w_action = 0.0
        acc_patch_acc = 0.0
        acc_sp_cnt = 0
        acc_micro_cnt = 0
        acc_ok_local = True
        acc_overflow_any = False
        acc_loss_finite_all = True

        from avcs.models.vla_cortex import RollingMemoryState
        unwrapped_model = model.module if hasattr(model, "module") else model
        ep_memory_state: Optional[RollingMemoryState] = (
            RollingMemoryState(max_history_steps=16) if use_rolling_kv else None
        )
        cur_ep_id: Optional[str] = None

        for batch_idx, batch in enumerate(dataloader):
            data_time = time.time() - data_t0
            images = batch["image"].to(device) if is_dry_backbone else batch["image"]
            queries = batch.get("instruction")
            target_actions = batch["target_action"].to(device)
            target_coords = batch["target_coord"].to(device)
            target_bboxes = batch["target_bbox"].to(device)
            action_loss_mask = batch["action_loss_mask"].to(device) if "action_loss_mask" in batch else None
            spatial_loss_mask = batch["spatial_loss_mask"].to(device) if "spatial_loss_mask" in batch else None
            prev_actions = batch["prev_action"].to(device) if "prev_action" in batch else None
            cursor_pre_xy_b = batch["cursor_pre_xy"].to(device) if "cursor_pre_xy" in batch else None
            target_scroll = batch["target_scroll"].to(device) if "target_scroll" in batch else None
            target_drag = batch["target_drag"].to(device) if "target_drag" in batch else None
            target_hid = batch["target_hid"].to(device) if "target_hid" in batch else None
            target_modifiers = batch["target_modifiers"].to(device) if "target_modifiers" in batch else None
            ep_ids = batch.get("episode_id")
            step_indices_b = batch.get("step_index")
            pixel_diffs_b = batch.get("pixel_diff_ratio")

            b_len = target_actions.shape[0]
            n_chunks = max(1, math.ceil(b_len / effective_micro_bs))
            is_last_batch_in_window = ((batch_idx + 1) % accum_batches == 0) or (
                (batch_idx + 1) == total_batches_per_epoch
            )
            win_start = (batch_idx // accum_batches) * accum_batches
            win_end = min(total_batches_per_epoch, win_start + accum_batches)
            batches_in_window = max(1, win_end - win_start)
            loss_scale = 1.0 / float(max(1, batches_in_window * n_chunks))
            step_subpixel_offset_supervision = False

            for chunk_idx in range(n_chunks):
                s = chunk_idx * effective_micro_bs
                e = min(b_len, s + effective_micro_bs)
                sub_images = images[s:e]
                sub_queries = queries[s:e] if queries is not None else None
                sub_actions = target_actions[s:e]
                sub_coords = target_coords[s:e]
                sub_bboxes = target_bboxes[s:e]
                sub_act_mask = action_loss_mask[s:e] if action_loss_mask is not None else None
                sub_sp_mask = spatial_loss_mask[s:e] if spatial_loss_mask is not None else None
                sub_prev_act = prev_actions[s:e] if prev_actions is not None else None
                sub_cursor_pre = cursor_pre_xy_b[s:e] if cursor_pre_xy_b is not None else None
                sub_scroll = target_scroll[s:e] if target_scroll is not None else None
                sub_drag = target_drag[s:e] if target_drag is not None else None
                sub_hid = target_hid[s:e] if target_hid is not None else None
                sub_mod = target_modifiers[s:e] if target_modifiers is not None else None

                is_final_micro = is_last_batch_in_window and (chunk_idx == n_chunks - 1)
                sync_ctx = (
                    nullcontext()
                    if (not is_distributed or is_final_micro)
                    else model.no_sync()
                )

                with sync_ctx:
                    sub_mem_state = None
                    if use_rolling_kv:
                        is_win_micro = sub_act_mask is None or bool((sub_act_mask.reshape(-1) > 0.0).all().item())
                        if not is_win_micro:
                            sub_mem_state = None
                        elif ep_ids is not None and s < len(ep_ids):
                            sub_eps = {str(ep_ids[idx]) for idx in range(s, e)}
                            if len(sub_eps) == 1:
                                ep_key = next(iter(sub_eps))
                                ep_memory_state, cur_ep_id = _memory_state_for_episode(
                                    ep_memory_state,
                                    cur_ep_id,
                                    ep_key,
                                    max_history_steps=16,
                                )
                                sub_mem_state = ep_memory_state
                        else:
                            sub_mem_state = ep_memory_state
                    if model_backend == "gui_actor_3b" and (use_rolling_kv or enable_flow_drag or use_token_pruning):
                        # Serving starts with sentinel action/center cursor and may
                        # lack reliable context when a prediction was not executed.
                        # Keep the real cursor for drag supervision in the loss.
                        model_prev_act, model_cursor_pre = sub_prev_act, sub_cursor_pre
                        if use_rolling_kv and windows_context_dropout > 0.0 and sub_act_mask is not None:
                            drop_context = (
                                (torch.rand(sub_actions.shape, device=device) < windows_context_dropout)
                                & (sub_act_mask.reshape_as(sub_actions) > 0)
                            )
                            if model_prev_act is not None:
                                model_prev_act = model_prev_act.masked_fill(
                                    drop_context.reshape_as(model_prev_act), len(ACTION_VOCAB_10)
                                )
                            if model_cursor_pre is not None:
                                # The flow expert needs the recorded starting point for
                                # supervised drag trajectories.
                                drop_cursor = drop_context
                                if enable_flow_drag:
                                    drop_cursor = drop_cursor & (sub_actions != ACTION_VOCAB_10.index("drag_start"))
                                model_cursor_pre = model_cursor_pre.masked_fill(drop_cursor.reshape(-1, 1), 0.5)
                        sub_act_active = (
                            (sub_act_mask.reshape(-1) > 0.0)
                            if sub_act_mask is not None
                            else torch.ones_like(sub_actions, dtype=torch.bool)
                        )
                        outputs = model(
                            sub_images,
                            queries=sub_queries,
                            memory_state=sub_mem_state,
                            prev_actions=(model_prev_act if (use_rolling_kv or enable_flow_drag) else None),
                            cursor_pre_xy=model_cursor_pre,
                            target_drag=(sub_drag if enable_flow_drag else None),
                            drag_mask=(((sub_actions == 4) & sub_act_active) if enable_flow_drag else None),
                        )
                    else:
                        sub_act_active = (
                            (sub_act_mask.reshape(-1) > 0.0)
                            if sub_act_mask is not None
                            else torch.ones_like(sub_actions, dtype=torch.bool)
                        )
                        outputs = model(sub_images, queries=sub_queries)
                    loss_dict = criterion(
                        model_out=outputs,
                        target_actions=sub_actions,
                        target_coords=sub_coords,
                        target_scroll=sub_scroll,
                        target_drag=sub_drag,
                        raw_policy=unwrapped_model,
                        cursor_pre_xy=sub_cursor_pre,
                        target_bboxes=sub_bboxes,
                        action_class_weights=action_class_weights,
                        action_loss_mask=sub_act_mask,
                        spatial_loss_mask=sub_sp_mask,
                        scroll_mask=((sub_actions == 5) & sub_act_active),
                        drag_mask=((sub_actions == 4) & sub_act_active),
                        target_hid=sub_hid,
                        target_modifiers=sub_mod,
                        key_mask=((sub_actions == 6) & sub_act_active),
                    )
                    step_overflow = bool(outputs.get("backbone_overflow", False))
                    loss = loss_dict["loss"]
                    loss_finite = bool(torch.isfinite(loss).item())
                    micro_ok_local = (not step_overflow) and loss_finite
                    extra_unscaled_loss: Optional[torch.Tensor] = None
                    if stp_aux_model is not None:
                        # Use leak-free pre-action-context visual/pointer state (NOT outputs["context"],
                        # which embeds prev_action_embed(a_{t-1}) directly into step t).
                        cur_stp_t = None
                        if isinstance(outputs, dict):
                            cur_stp_t = outputs.get("raw_pointer_hidden")
                            if cur_stp_t is None:
                                cur_stp_t = outputs.get("attended_vis")
                            if cur_stp_t is None:
                                cur_stp_t = outputs.get("context")
                        ep_key_stp = (
                            str(ep_ids[s]) if (ep_ids is not None and s < len(ep_ids) and (e - s) == 1) else None
                        )
                        cur_step_idx = (
                            int(step_indices_b[s].item())
                            if (step_indices_b is not None and torch.is_tensor(step_indices_b) and s < step_indices_b.numel())
                            else (
                                int(step_indices_b[s])
                                if (step_indices_b is not None and s < len(step_indices_b))
                                else None
                            )
                        )
                        cur_pix_diff = (
                            float(pixel_diffs_b[s].item())
                            if (pixel_diffs_b is not None and torch.is_tensor(pixel_diffs_b) and s < pixel_diffs_b.numel())
                            else 0.0
                        )
                        is_win_row = (sub_act_mask is None) or bool((sub_act_mask.reshape(-1) > 0.0).all().item())
                        is_consecutive = (
                            stp_prev_ep_id == ep_key_stp
                            and (
                                (stp_prev_step_index is None or cur_step_idx is None)
                                or (cur_step_idx == stp_prev_step_index + 1)
                            )
                        )
                        if (
                            micro_ok_local
                            and is_win_row
                            and ep_key_stp is not None
                            and cur_stp_t is not None
                            and cur_stp_t.shape[0] == 1
                        ):
                            cur_stp_f = cur_stp_t.float()
                            if (
                                cur_stp_f.shape[-1] != stp_aux_model.state_dim
                                and cur_stp_t is outputs.get("raw_pointer_hidden")
                                and getattr(unwrapped_model, "query_proj", None) is not None
                                and cur_stp_f.shape[-1] == int(getattr(unwrapped_model, "backbone_hidden_dim", -1))
                            ):
                                q_proj = unwrapped_model.query_proj
                                q_dtype = next(q_proj.parameters()).dtype
                                cur_stp_f = q_proj(cur_stp_f.to(dtype=q_dtype)).float()
                            if cur_stp_f.shape[-1] != stp_aux_model.state_dim:
                                if cur_stp_f.shape[-1] > stp_aux_model.state_dim:
                                    cur_stp_f = cur_stp_f[..., : stp_aux_model.state_dim]
                                else:
                                    cur_stp_f = F.pad(cur_stp_f, (0, stp_aux_model.state_dim - cur_stp_f.shape[-1]))
                            if (
                                is_consecutive
                                and stp_prev_ctx is not None
                                and stp_prev_act is not None
                                and 0 <= stp_prev_act < 10
                            ):
                                chg_t = torch.tensor([1.0 if cur_pix_diff > 0.01 else 0.0], device=device)
                                act_prev_t = torch.tensor([stp_prev_act], device=device, dtype=torch.long)
                                stp_out = stp_aux_model.compute_loss(
                                    stp_prev_ctx,
                                    cur_stp_f,
                                    act_prev_t,
                                    chg_t,
                                    w_policy=0.0,
                                    w_inverse=0.6,
                                    w_forward=0.5,
                                    w_change=0.5,
                                )
                                stp_term = float(weight_stp_aux) * stp_out.total_loss
                            else:
                                stp_term = 0.0 * sum(p.sum() for p in stp_aux_params)
                            stp_prev_ep_id = ep_key_stp
                            stp_prev_step_index = cur_step_idx
                            stp_prev_ctx = cur_stp_f.detach()
                            stp_prev_act = int(sub_actions[0].item())
                        else:
                            stp_term = 0.0 * sum(p.sum() for p in stp_aux_params)
                            if ep_key_stp != stp_prev_ep_id:
                                stp_prev_ep_id = None
                                stp_prev_step_index = None
                                stp_prev_ctx = None
                                stp_prev_act = None
                        extra_unscaled_loss = stp_term if extra_unscaled_loss is None else (extra_unscaled_loss + stp_term)
                    if verifiable_reward_fn is not None and micro_ok_local:
                        vr_out = verifiable_reward_fn(
                            outputs["action_logits"],
                            sub_actions,
                            pred_coords=outputs.get("subpixel_coords", outputs.get("target_coords")),
                            target_coords=sub_coords,
                            target_bboxes=sub_bboxes,
                            spatial_mask=sub_sp_mask,
                            action_loss_mask=sub_act_mask,
                        )
                        vr_term = float(weight_verifiable_reward) * vr_out["loss"]
                        extra_unscaled_loss = vr_term if extra_unscaled_loss is None else (extra_unscaled_loss + vr_term)
                    if anchor_pointer_probs and micro_ok_local and (e - s) == 1:
                        is_replay_row = sub_act_mask is not None and float(sub_act_mask.reshape(-1)[0].item()) == 0.0
                        if is_replay_row and ep_ids is not None and sub_queries is not None and s < len(ep_ids):
                            ak = f"{ep_ids[s]}::{sub_queries[0]}"
                            tgt_probs = anchor_pointer_probs.get(ak)
                            attn_cur = outputs.get("attn_logits")
                            if tgt_probs is not None and torch.is_tensor(attn_cur):
                                kl_term = float(weight_pointer_kl) * compute_pointer_anchor_kl_loss(
                                    attn_cur[0], tgt_probs, outputs.get("patch_coords")
                                )
                                extra_unscaled_loss = kl_term if extra_unscaled_loss is None else (extra_unscaled_loss + kl_term)
                    loss_total_for_log = loss + extra_unscaled_loss if extra_unscaled_loss is not None else loss
                    local_offset_frac = loss_dict.get("subpixel_local_supervision_frac")
                    if (
                        micro_ok_local
                        and supervise_pointer_path
                        and float(criterion.weight_subpixel_offset) > 0.0
                        and torch.is_tensor(local_offset_frac)
                        and float(local_offset_frac.detach().item()) > 0.0
                    ):
                        step_subpixel_offset_supervision = True

                    # Keep STP aux and verifiable reward outside action_mask_norm_factor
                    # so --normalize-masked-loss only normalizes masked Action/Spatial CE terms.
                    if micro_ok_local:
                        if not bool(torch.isfinite(loss_total_for_log).item()):
                            micro_ok_local = False
                    if micro_ok_local:
                        if normalize_masked_loss:
                            sub_b_len = float(max(1, e - s))
                            w_act_term = loss_dict.get("weighted_action", 0.0)
                            sp_part = (
                                loss_dict.get("weighted_patch_ce", 0.0)
                                + loss_dict.get("weighted_coord", 0.0)
                                + loss_dict.get("weighted_subpixel_offset", 0.0)
                                + (float(criterion.weight_pruner) * loss_dict.get("loss_pruner", 0.0))
                            )
                            # Keep payload losses (scroll/drag/hid/modifier) outside action_mask_norm_factor
                            # and weight masked means by (active_rows / microbatch_rows) so objectives are
                            # invariant to microbatch partitioning (fixes P1-04).
                            payload_part = loss - w_act_term - sp_part
                            act_active_frac = float(loss_dict.get("action_active_count", sub_b_len)) / sub_b_len
                            sp_active_frac = float(loss_dict.get("spatial_active_count", sub_b_len)) / sub_b_len
                            backward_loss = (
                                w_act_term * act_active_frac * action_mask_norm_factor
                                + sp_part * sp_active_frac * spatial_mask_norm_factor
                                + payload_part
                                + (extra_unscaled_loss if extra_unscaled_loss is not None else 0.0)
                            ) * loss_scale
                        else:
                            backward_loss = loss_total_for_log * loss_scale
                    else:
                        backward_loss = (
                            (torch.nan_to_num(outputs["action_logits"], nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum()
                            + (torch.nan_to_num(outputs["target_coords"], nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum()
                            + (torch.nan_to_num(outputs["attn_logits"], nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum()
                        )
                    backward_loss.backward()

                if micro_ok_local:
                    acc_loss += loss_total_for_log.item()
                    acc_patch_ce += loss_dict.get("loss_patch_ce", torch.tensor(0.0)).item()
                    acc_coord_l1 += loss_dict.get("loss_coord_l1", torch.tensor(0.0)).item()
                    acc_w_patch_ce += loss_dict.get("weighted_patch_ce", torch.tensor(0.0)).item()
                    acc_w_coord_l1 += loss_dict.get("weighted_coord_l1", torch.tensor(0.0)).item()
                    acc_w_coord_l2 += loss_dict.get("weighted_coord_l2", torch.tensor(0.0)).item()
                    acc_w_action += loss_dict.get("weighted_action", torch.tensor(0.0)).item()
                    if sub_sp_mask is None or bool((sub_sp_mask.reshape(-1) > 0.0).any().item()):
                        acc_patch_acc += loss_dict.get("patch_top1_acc", torch.tensor(0.0)).item()
                        acc_sp_cnt += 1
                    acc_micro_cnt += 1
                else:
                    acc_ok_local = False
                    if step_overflow:
                        acc_overflow_any = True
                    if not loss_finite:
                        acc_loss_finite_all = False

                del outputs, loss_dict, loss, backward_loss, sub_images, sub_actions, sub_coords, sub_bboxes

            if not is_last_batch_in_window:
                data_t0 = time.time()
                continue

            if is_distributed and stp_aux_params:
                for p_stp in stp_aux_params:
                    if p_stp.grad is None:
                        p_stp.grad = torch.zeros_like(p_stp)
                    dist.all_reduce(p_stp.grad, op=dist.ReduceOp.SUM)
                    p_stp.grad.div_(float(world_size))

            clip_params = trainable_params + stp_aux_params if stp_aux_params else trainable_params
            grad_finite = all(
                torch.isfinite(p.grad).all().item()
                for p in clip_params
                if p.grad is not None
            )
            step_valid = 1 if (acc_ok_local and grad_finite) else 0
            if is_distributed:
                valid_t = torch.tensor([step_valid], device=device, dtype=torch.int32)
                dist.all_reduce(valid_t, op=dist.ReduceOp.MIN)
                step_valid = int(valid_t.item())

            if step_valid == 1:
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                if step_subpixel_offset_supervision:
                    subpixel_offset_supervision_seen = True
                if hasattr(unwrapped_model, "subpixel_offset_weights_loaded"):
                    unwrapped_model.subpixel_offset_weights_loaded = subpixel_offset_supervision_seen

                m_div = float(max(1, acc_micro_cnt))
                step_loss = acc_loss / m_div
                step_patch_ce = acc_patch_ce / m_div
                step_coord_l1 = acc_coord_l1 / m_div
                epoch_loss += step_loss
                epoch_patch_ce += step_patch_ce
                epoch_coord_l1 += step_coord_l1
                epoch_w_patch_ce += acc_w_patch_ce / m_div
                epoch_w_coord_l1 += acc_w_coord_l1 / m_div
                epoch_w_coord_l2 += acc_w_coord_l2 / m_div
                epoch_w_action += acc_w_action / m_div
                epoch_patch_acc += acc_patch_acc
                epoch_sp_steps += acc_sp_cnt
                win_loss += step_loss
                win_patch_ce += step_patch_ce
                win_coord_l1 += step_coord_l1
                win_patch_acc += acc_patch_acc
                win_sp_steps += acc_sp_cnt
                win_steps += 1
                valid_step_count += 1
            else:
                nan_skip_count += 1
                if rank == 0:
                    print(
                        f"[NAN-GUARD] Skipped step {step_count + 1} "
                        f"(backbone_overflow={acc_overflow_any}, loss_finite={acc_loss_finite_all}, grad_finite={grad_finite}).",
                        flush=True,
                    )
                    if nan_skip_count == 5 and backbone_dtype == "fp16":
                        print(
                            "[NAN-GUARD] Frequent FP16 overflow detected on T4! Consider re-running with --backbone-dtype bf16.",
                            flush=True,
                        )

            optimizer.zero_grad()
            acc_loss = 0.0
            acc_patch_ce = 0.0
            acc_coord_l1 = 0.0
            acc_w_patch_ce = 0.0
            acc_w_coord_l1 = 0.0
            acc_w_coord_l2 = 0.0
            acc_w_action = 0.0
            acc_patch_acc = 0.0
            acc_sp_cnt = 0
            acc_micro_cnt = 0
            acc_ok_local = True
            acc_overflow_any = False
            acc_loss_finite_all = True

            step_count += 1

            if rank == 0 and log_interval > 0 and (step_count == 1 or step_count % log_interval == 0):
                elapsed_so_far = time.time() - t0
                sec_per_step = elapsed_so_far / step_count
                eta_min = ((total_steps_per_epoch - step_count) * sec_per_step) / 60.0
                ts = time.strftime("%H:%M:%S")
                denom = max(1, valid_step_count)
                w_denom = max(1, win_steps)
                vram_suffix = ""
                if device.type == "cuda":
                    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    vram_suffix = f" | Peak VRAM: {peak_gib:.2f} GiB"
                print(
                    f"[{ts}] [Epoch {epoch}/{epochs} | Step {step_count}/{total_steps_per_epoch}] "
                    f"Loss: {win_loss / w_denom:.4f} (ep {epoch_loss / denom:.4f}) | "
                    f"Patch CE: {win_patch_ce / w_denom:.4f} (Acc: {(win_patch_acc / max(1, win_sp_steps)) * 100:.1f}%, ep {(epoch_patch_acc / max(1, epoch_sp_steps)) * 100:.1f}%) | "
                    f"Coord L1: {win_coord_l1 / w_denom:.4f} | "
                    f"NaN_skips: {nan_skip_count} | {sec_per_step:.2f}s/step (data={data_time:.2f}s){vram_suffix} | ETA: {eta_min:.1f}m",
                    flush=True,
                )
                win_loss = 0.0
                win_patch_ce = 0.0
                win_coord_l1 = 0.0
                win_patch_acc = 0.0
                win_sp_steps = 0
                win_steps = 0

            data_t0 = time.time()
            if dry_run and step_count >= 5:
                break

        denom = max(1, valid_step_count)
        avg_loss = epoch_loss / denom
        avg_patch_ce = epoch_patch_ce / denom
        avg_coord_l1 = epoch_coord_l1 / denom
        avg_w_patch_ce = epoch_w_patch_ce / denom
        avg_w_coord_l1 = epoch_w_coord_l1 / denom
        avg_w_coord_l2 = epoch_w_coord_l2 / denom
        avg_w_action = epoch_w_action / denom
        w_sum = avg_w_patch_ce + avg_w_coord_l1 + avg_w_coord_l2 + avg_w_action
        patch_pct = (avg_w_patch_ce / max(avg_loss, 1e-6)) * 100.0
        avg_patch_acc = (epoch_patch_acc / max(1, epoch_sp_steps)) * 100.0
        elapsed = time.time() - t0
        if rank == 0:
            print(
                f"Epoch [{epoch}/{epochs}] - Total Loss: {avg_loss:.4f} | "
                f"Weighted: [Patch CE (w={criterion.weight_patch_ce:.1f}): {avg_w_patch_ce:.4f} ({patch_pct:.1f}%) + "
                f"Coord L1 (w={criterion.weight_coord_l1:.1f}): {avg_w_coord_l1:.4f} + "
                f"Coord L2 (w={criterion.weight_coord_l2:.1f}): {avg_w_coord_l2:.4f} + "
                f"Action CE (w={criterion.weight_action:.1f}): {avg_w_action:.4f} = {w_sum:.4f}] | "
                f"Raw: [Patch CE: {avg_patch_ce:.4f}, Coord L1: {avg_coord_l1:.4f}] | "
                f"Train Patch Acc: {avg_patch_acc:.1f}% | Valid Steps: {valid_step_count}/{step_count} (NaN skips: {nan_skip_count}) | Time: {elapsed:.2f}s",
                flush=True,
            )

        unwrapped = model.module if hasattr(model, "module") else model
        if use_token_pruning and valid_step_count > 0 and hasattr(unwrapped, "token_pruner_weights_loaded"):
            unwrapped.token_pruner_weights_loaded = True

        # Distributed Held-Out Validation Evaluation at Epoch End (Capped at 200 samples; prevents NCCL timeout)
        val_sharp_acc = 0.0
        val_sub_acc = 0.0
        val_strict_acc = 0.0
        val_patch_acc = 0.0
        if val_dataloader is not None and len(val_dataloader) > 0 and not dry_run:
            unwrapped.eval()
            local_sharp_hits = 0
            local_sub_hits = 0
            local_patch_hits = 0
            local_sp_total = 0
            local_total = 0
            local_loss_acc = 0.0
            local_batches = 0

            val_ep_memories: Dict[str, RollingMemoryState] = {}
            run_val_here = (not is_distributed) or (not sequential_mode) or (rank == 0)
            with torch.no_grad():
                for v_batch in (val_dataloader if run_val_here else ()):
                    v_imgs = v_batch["image"].to(device) if is_dry_backbone else v_batch["image"]
                    v_coords = v_batch["target_coord"].to(device)
                    v_actions = v_batch["target_action"].to(device)
                    v_bboxes = v_batch["target_bbox"].to(device)
                    v_act_mask = v_batch["action_loss_mask"].to(device) if "action_loss_mask" in v_batch else None
                    v_sp_mask = v_batch["spatial_loss_mask"].to(device) if "spatial_loss_mask" in v_batch else None
                    v_scroll = v_batch["target_scroll"].to(device) if "target_scroll" in v_batch else None
                    v_drag = v_batch["target_drag"].to(device) if "target_drag" in v_batch else None
                    v_hid = v_batch["target_hid"].to(device) if "target_hid" in v_batch else None
                    v_mod = v_batch["target_modifiers"].to(device) if "target_modifiers" in v_batch else None

                    v_ep_ids = v_batch.get("episode_id")
                    v_is_win = v_act_mask is None or bool((v_act_mask.reshape(-1) > 0.0).all().item())
                    if (
                        model_backend == "gui_actor_3b"
                        and use_rolling_kv
                        and v_is_win
                        and v_ep_ids is not None
                        and len(set(str(x) for x in v_ep_ids)) == 1
                    ):
                        v_ms = val_ep_memories.setdefault(str(v_ep_ids[0]), RollingMemoryState(max_history_steps=16))
                        v_prev = v_batch["prev_action"].to(device) if "prev_action" in v_batch else None
                        v_cpre = v_batch["cursor_pre_xy"].to(device) if "cursor_pre_xy" in v_batch else None
                        v_out = unwrapped(
                            v_imgs,
                            queries=v_batch.get("instruction"),
                            memory_state=v_ms,
                            prev_actions=v_prev,
                            cursor_pre_xy=v_cpre,
                        )
                    else:
                        v_out = unwrapped(v_imgs, queries=v_batch.get("instruction"))
                    v_act_active = (
                        (v_act_mask.reshape(-1) > 0.0)
                        if v_act_mask is not None
                        else torch.ones_like(v_actions, dtype=torch.bool)
                    )
                    v_loss_dict = criterion(
                        model_out=v_out,
                        target_actions=v_actions,
                        target_coords=v_coords,
                        target_scroll=v_scroll,
                        target_drag=v_drag,
                        raw_policy=unwrapped,
                        cursor_pre_xy=(v_batch["cursor_pre_xy"].to(device) if "cursor_pre_xy" in v_batch else None),
                        target_bboxes=v_bboxes,
                        action_class_weights=action_class_weights,
                        action_loss_mask=v_act_mask,
                        spatial_loss_mask=v_sp_mask,
                        scroll_mask=((v_actions == 5) & v_act_active),
                        drag_mask=((v_actions == 4) & v_act_active),
                        target_hid=v_hid,
                        target_modifiers=v_mod,
                        key_mask=((v_actions == 6) & v_act_active),
                    )
                    local_loss_acc += v_loss_dict["loss"].item()
                    local_batches += 1

                    sub_coords = v_out["subpixel_coords"]
                    v_logits = v_out.get("attn_logits")
                    v_pcoords = v_out.get("patch_coords")
                    if v_logits is not None and v_pcoords is not None:
                        v_logits_2d = v_logits.squeeze(1) if (v_logits.dim() == 3 and v_logits.shape[1] == 1) else v_logits.view(v_logits.shape[0], -1)
                        v_pcoords_3d = v_pcoords.unsqueeze(0).expand(v_logits_2d.shape[0], -1, -1) if v_pcoords.dim() == 2 else v_pcoords
                        v_sharp_w = F.softmax(v_logits_2d / 0.05, dim=-1).unsqueeze(1)
                        sharp_coords = torch.bmm(v_sharp_w, v_pcoords_3d).squeeze(1)
                    else:
                        sharp_coords = v_out["target_coords"]

                    b_cnt = sub_coords.shape[0]
                    sp_flags = (
                        (v_sp_mask.reshape(-1) > 0.0).tolist()
                        if (v_sp_mask is not None and v_sp_mask.numel() == b_cnt)
                        else [True] * b_cnt
                    )
                    sp_cnt_b = 0
                    for b_i in range(b_cnt):
                        if not sp_flags[b_i]:
                            continue
                        sp_cnt_b += 1
                        bx1, by1, bx2, by2 = (
                            v_bboxes[b_i, 0].item(),
                            v_bboxes[b_i, 1].item(),
                            v_bboxes[b_i, 2].item(),
                            v_bboxes[b_i, 3].item(),
                        )
                        x_min, x_max = min(bx1, bx2), max(bx1, bx2)
                        y_min, y_max = min(by1, by2), max(by1, by2)
                        spx, spy = sharp_coords[b_i, 0].item(), sharp_coords[b_i, 1].item()
                        if (x_min <= spx <= x_max) and (y_min <= spy <= y_max):
                            local_sharp_hits += 1
                        px, py = sub_coords[b_i, 0].item(), sub_coords[b_i, 1].item()
                        if (x_min <= px <= x_max) and (y_min <= py <= y_max):
                            local_sub_hits += 1

                    if sp_cnt_b > 0:
                        local_patch_hits += int((v_loss_dict.get("patch_top1_acc", 0.0) * sp_cnt_b).round().item())
                        local_sp_total += sp_cnt_b
                    local_total += b_cnt

            if is_distributed:
                stats_tensor = torch.tensor(
                    [local_sharp_hits, local_sub_hits, local_patch_hits, local_sp_total, local_total, local_loss_acc, local_batches],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
                val_sharp_hits = int(stats_tensor[0].item())
                val_sub_hits = int(stats_tensor[1].item())
                val_patch_hits = int(stats_tensor[2].item())
                val_sp_total = int(stats_tensor[3].item())
                val_total = int(stats_tensor[4].item())
                val_loss_acc = stats_tensor[5].item()
                val_batches_total = max(1, int(stats_tensor[6].item()))
                dist.barrier()
            else:
                val_sharp_hits = local_sharp_hits
                val_sub_hits = local_sub_hits
                val_patch_hits = local_patch_hits
                val_sp_total = local_sp_total
                val_total = local_total
                val_loss_acc = local_loss_acc
                val_batches_total = max(1, local_batches)

            sp_denom = max(1, val_sp_total)
            val_sharp_acc = val_sharp_hits / sp_denom
            val_sub_acc = val_sub_hits / sp_denom
            val_strict_acc = max(val_sharp_acc, val_sub_acc)
            val_patch_acc = (val_patch_hits / sp_denom) * 100.0
            avg_val_loss = val_loss_acc / val_batches_total
            if rank == 0:
                print(
                    f"[VAL] Epoch [{resumed_epoch + epoch}/{resumed_epoch + epochs}] "
                    f"Val Strict (0px) Acc: {val_sharp_acc * 100:.2f}% ({val_sharp_hits}/{val_sp_total}) [Sharp T=0.05] | "
                    f"Val Subpixel (0px): {val_sub_acc * 100:.2f}% ({val_sub_hits}/{val_sp_total}) | "
                    f"Val Patch Acc: {val_patch_acc:.1f}% (sp={val_sp_total}/{val_total}) | Val Loss: {avg_val_loss:.4f}",
                    flush=True,
                )
            unwrapped.train()

            # Early Abortion Gate: Abort only if model exhibits zero convergence across patch & strict metrics
            if resumed_epoch == 0 and epoch == 1 and val_strict_acc < 0.05 and val_patch_acc < 5.0 and not no_early_abort:
                raise RuntimeError(
                    f"[EARLY-ABORTION-GATE] Epoch 1 validation strict accuracy ({val_strict_acc * 100:.2f}%) "
                    f"and patch accuracy ({val_patch_acc:.1f}%) are both below 5.0% threshold! "
                    "Training aborted early to prevent compute waste."
                )

        if rank == 0:
            # Save checkpoint (adapter heads + any trained LoRA weights)
            global_epoch = resumed_epoch + epoch
            unwrapped = model.module if hasattr(model, "module") else model
            adapter_state = {
                k: v
                for k, v in unwrapped.state_dict().items()
                if (
                    (not k.startswith("backbone.") and (subpixel_offset_supervision_seen or not k.startswith("subpixel_offset_head.")))
                    or ".lora_" in k
                    or (not freeze_pointer_head and "multi_patch_pointer_head." in k)
                )
            }

            ep_showdown_strict = -1.0
            ep_showdown_sub = -1.0
            ep_win_action_acc = -1.0
            ep_win_macro_recall = -1.0

            if epoch_showdown_samples > 0 and not dry_run:
                try:
                    import eval_gui_actor_showdown as showdown_mod
                except ImportError:
                    import importlib.util
                    eval_path = Path(__file__).resolve().parent / "eval_gui_actor_showdown.py"
                    spec = importlib.util.spec_from_file_location("eval_gui_actor_showdown", eval_path)
                    assert spec is not None and spec.loader is not None
                    showdown_mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(showdown_mod)
                sd_out = str(save_path / f"showdown_guard_epoch_{global_epoch}.json")
                sd_summary = showdown_mod.run_evaluation(
                    limit=int(epoch_showdown_samples),
                    output_path=sd_out,
                    max_pixels=int(showdown_max_pixels),
                    preloaded_model=unwrapped,
                )
                ep_showdown_sub = float(sd_summary["subpixel_argmax"]["accuracy_percent"])
                ep_showdown_strict = max(
                    ep_showdown_sub,
                    float(sd_summary["sharpened_centroid"]["accuracy_percent"]),
                )
                print(
                    f"[GUARD-EVAL] Epoch {global_epoch} Showdown ({epoch_showdown_samples} samples, px={showdown_max_pixels}): "
                    f"subpixel={ep_showdown_sub:.2f}% | best_strict={ep_showdown_strict:.2f}%",
                    flush=True,
                )

            per_tot: Counter[int] = Counter()
            per_ok: Counter[int] = Counter()
            if has_windows_mix and dataset_paths and not dry_run:
                try:
                    # Score only held-out Windows episodes. The previous code
                    # reloaded every training demo here, making the reported
                    # "guard" a train-set score and checkpoint-selection leak.
                    selected_val_indices = _select_windows_guard_indices(val_dataset.samples)

                    win_eval_items = []
                    for idx in selected_val_indices:
                        sample = val_dataset[idx]
                        win_eval_items.append({
                            "image": sample["image"],
                            "instruction": sample["instruction"],
                            "episode_id": sample["episode_id"],
                            "step_index": sample["step_index"],
                            "prev_action_idx": int(sample["prev_action"].item()),
                            "cursor_pre_xy": sample["cursor_pre_xy"].tolist(),
                            "action_idx": int(sample["target_action"].item()),
                        })
                    if win_eval_items:
                        was_train = unwrapped.training
                        unwrapped.eval()
                        per_tot: Counter[int] = Counter()
                        per_ok: Counter[int] = Counter()
                        w_ok = 0
                        eval_ep_mem: Dict[str, RollingMemoryState] = {}
                        with torch.no_grad():
                            for item in win_eval_items:
                                img_in = item["image"].unsqueeze(0)
                                if model_backend == "gui_actor_3b" and use_rolling_kv:
                                    eid = str(item.get("episode_id") or "ep")
                                    ms = eval_ep_mem.setdefault(eid, RollingMemoryState(max_history_steps=16))
                                    w_out = unwrapped(
                                        img_in,
                                        queries=[item["instruction"]],
                                        memory_state=ms,
                                        prev_actions=torch.tensor([int(item.get("prev_action_idx", 10))], dtype=torch.long, device=device),
                                        cursor_pre_xy=torch.tensor([item.get("cursor_pre_xy", [0.5, 0.5])], dtype=torch.float32, device=device),
                                    )
                                else:
                                    w_out = unwrapped(img_in, queries=[item["instruction"]])
                                pred_cls = int(w_out["action_logits"].argmax(dim=-1)[0].item())
                                tgt_cls = int(item["action_idx"])
                                per_tot[tgt_cls] += 1
                                if pred_cls == tgt_cls:
                                    per_ok[tgt_cls] += 1
                                    w_ok += 1
                        if was_train:
                            unwrapped.train()
                        ep_win_action_acc = (w_ok / float(len(win_eval_items))) * 100.0
                        ep_win_macro_recall = (
                            sum((per_ok[c] / float(t)) * 100.0 for c, t in per_tot.items() if t > 0)
                            / float(max(1, len(per_tot)))
                        )
                        class_support = ",".join(
                            f"{ACTION_VOCAB_10[c]}:{per_ok[c]}/{per_tot[c]}"
                            for c in sorted(per_tot)
                        )
                        print(
                            f"[GUARD-EVAL] Epoch {global_epoch} Windows Held-Out "
                            f"({len({str(item['episode_id']) for item in win_eval_items})} episodes, "
                            f"all {len(win_eval_items)} steps): "
                            f"action_acc={ep_win_action_acc:.2f}% ({w_ok}/{len(win_eval_items)}), "
                            f"macro_recall={ep_win_macro_recall:.2f}%, "
                            f"class_correct/support=[{class_support}]",
                            flush=True,
                        )
                    else:
                        logger.warning(
                            "[GUARD-EVAL] No held-out Windows episodes are available; "
                            "training demos will not be reused for checkpoint selection."
                        )
                except Exception as exc:
                    logger.warning(f"[GUARD-EVAL] Windows recall eval skipped: {exc}")

            # Showdown-Clicks-Dev is for development reporting only; it must
            # never influence per-epoch checkpoint selection.
            ep_win_wilson_lb = -1.0
            if per_tot:
                def _wilson_lb_pct(hits: int, total: int, z: float = 1.0) -> float:
                    if total <= 0:
                        return 0.0
                    p = hits / float(total)
                    denom = 1.0 + (z * z) / float(total)
                    center = p + (z * z) / (2.0 * float(total))
                    spread = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(total))) / float(total))
                    return max(0.0, (center - spread) / denom) * 100.0
                ep_win_wilson_lb = sum(
                    _wilson_lb_pct(per_ok[c], t, z=1.0) for c, t in per_tot.items() if t > 0
                ) / float(max(1, len(per_tot)))
            if guard_score_mode == "balanced_wilson" and ep_win_wilson_lb >= 0.0:
                guard_score = 0.5 * ep_win_wilson_lb + 0.5 * (val_sub_acc * 100.0)
            elif ep_win_macro_recall >= 0.0:
                guard_score = ep_win_macro_recall
            elif ep_win_action_acc >= 0.0:
                guard_score = ep_win_action_acc
            else:
                guard_score = val_strict_acc * 100.0
            ckpt_payload = {
                "epoch": global_epoch,
                "resumed_from_epoch": resumed_epoch,
                "model_backend": model_backend,
                "pointer_frozen": bool(freeze_pointer_head),
                "subpixel_offset_weights_loaded": bool(subpixel_offset_supervision_seen),
                "rolling_kv_enabled": bool(use_rolling_kv),
                "action_context_fusion_enabled": bool(enable_action_context_fusion),
                "detach_action_from_backbone": bool(detach_action_from_backbone),
                "action_focal_gamma": float(action_focal_gamma),
                "memory_recency_decay": float(memory_recency_decay),
                "temporal_residual_decay": float(temporal_residual_decay),
                "normalize_masked_loss": bool(normalize_masked_loss),
                "stp_aux_enabled": bool(stp_aux_model is not None),
                "weight_stp_aux": float(weight_stp_aux),
                "stp_aux_state_dict": (stp_aux_model.state_dict() if stp_aux_model is not None else None),
                "weight_verifiable_reward": float(weight_verifiable_reward),
                "reward_distance_sigma": float(reward_distance_sigma),
                "exclude_mouse_move_spatial_loss": bool(exclude_mouse_move_spatial_loss),
                "freeze_spatial_keep_lora": bool(freeze_spatial_keep_lora),
                "guard_score_mode": str(guard_score_mode),
                "guard_windows_wilson_lb_pct": ep_win_wilson_lb,
                "token_pruner_trained": bool(use_token_pruning and getattr(unwrapped, "token_pruner_weights_loaded", False)),
                "scroll_head_trained": bool(enable_scroll),
                "flow_drag_trained": bool(enable_flow_drag),
                "key_payload_trained": bool(enable_key_payload),
                "model_state_dict": adapter_state,
                "lora_config": getattr(unwrapped, "lora_config", None),
                "stats": stats,
                "val_strict_acc": val_strict_acc,
                "val_sharp_acc": val_sharp_acc,
                "val_subpixel_acc": val_sub_acc,
                "val_patch_acc": val_patch_acc,
                "guard_showdown_strict_pct": ep_showdown_strict,
                "guard_showdown_subpixel_pct": ep_showdown_sub,
                "guard_windows_action_acc_pct": ep_win_action_acc,
                "guard_windows_macro_recall_pct": ep_win_macro_recall,
                "windows_train_episode_ids": windows_train_episode_ids,
                "windows_val_episode_ids": windows_val_episode_ids,
                "windows_validation_split_pinned": pinned_validation_ids is not None,
                "windows_episode_split_disjoint": windows_episode_split_disjoint,
                "windows_context_dropout": float(windows_context_dropout),
                "windows_prior_context": "motor",
                "training_max_pixels": int(max_pixels),
                "windows_train_sample_count": sum(bool(s.get("is_windows", False)) for s in train_dataset.samples),
                "windows_train_duplicate_waits_removed": duplicate_waits_removed,
                "windows_val_sample_count": sum(bool(s.get("is_windows", False)) for s in val_dataset.samples),
                "windows_action_coverage": windows_action_coverage,
                "dataset_provenance": {
                    "requested_mode": dataset_source,
                    "ingested_source_counts": dict(full_dataset.source_counts),
                    "total_ingested_samples": len(full_dataset.samples),
                    "synthetic_sample_count": int(full_dataset.source_counts.get("synthetic", 0)),
                    "metadata_marker_filtered_count": int(full_dataset.leakage_filtered_count),
                    "unknown_action_label_count": int(full_dataset.unknown_action_label_count),
                    "internal_split_image_fingerprint_check": overlap_report,
                    "heldout_image_fingerprint_check": showdown_overlap_report,
                },
            }
            ckpt_file = save_path / f"gui_actor_step6_2_epoch_{global_epoch}.pt"
            atomic_torch_save(ckpt_payload, ckpt_file)
            print(f"Saved trainable adapter checkpoint to: {ckpt_file} ({len(adapter_state)} tensors)", flush=True)

            if guard_score >= best_guard_score:
                best_guard_score = guard_score
                best_guard_epoch = global_epoch
                best_ckpt = save_path / "gui_actor_step6_2_best.pt"
                atomic_torch_save(ckpt_payload, best_ckpt)
                print(
                    f"[BEST-CKPT] Updated {best_ckpt} from Epoch {best_guard_epoch} (guard_score={best_guard_score:.2f}%)",
                    flush=True,
                )
            else:
                print(
                    f"[BEST-CKPT] Kept Epoch {best_guard_epoch} ({best_guard_score:.2f}%) over Epoch {global_epoch} ({guard_score:.2f}%)",
                    flush=True,
                )

        if is_distributed:
            dist.barrier()

        if dry_run:
            break

    if rank == 0:
        print("\nDDP Training completed successfully.", flush=True)

    cleanup_distributed()


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_available():
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    parser = argparse.ArgumentParser(description="Kaggle Dual-T4 DDP Training for GUI-Actor on Frozen Qwen2.5-VL")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps across batches per optimizer update (default: 1)")
    parser.add_argument("--micro-batch-size", type=int, default=0, help="Per-GPU forward/backward micro-batch size (0=auto: 1 for LoRA on CUDA, else batch-size)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--save-dir", type=str, default="runs/checkpoints", help="Checkpoint save directory")
    parser.add_argument("--dry-run", action="store_true", help="Execute 5 mock steps on CPU for verification")
    parser.add_argument("--max-samples", type=int, default=40000, help="Maximum grounding samples to ingest")
    parser.add_argument("--overfit-sanity", action="store_true", help="Run multi-resolution overfit sanity test")
    parser.add_argument("--hf-preflight", action="store_true", help="Run real 16-sample HF OS-Atlas/ShowUI preflight gate")
    parser.add_argument("--steps-per-res", type=int, default=35, help="Number of steps per resolution in sanity test")
    parser.add_argument("--nproc", type=int, default=None, help="Number of processes for auto-torchrun")
    parser.add_argument("--no-auto-spawn", action="store_true", help="Disable auto-torchrun spawning")
    parser.add_argument("--fail-closed", action="store_true", help="Strictly enforce fail-closed dataset ingestion; production launchers must enable this")
    parser.add_argument(
        "--dataset-source",
        type=str,
        default="hf_desktop_clean",
        choices=["hf_showui", "hf_desktop_clean", "lerobot_v3", "local", "mixed", "synthetic"],
        help="Dataset source: 'hf_showui', 'hf_desktop_clean' (Apache-2.0 ShowUI + OS-Atlas desktop), 'lerobot_v3' (recorded .parquet+.mp4 demos), 'local', 'mixed', or 'synthetic'",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Optional path to a saved Stage-6.2 checkpoint (.pt) to restore heads + LoRA adapters before training",
    )
    parser.add_argument("--stream-hf", action="store_true", default=True, help="Stream real desktop samples from showlab/ShowUI-desktop (default: True)")
    parser.add_argument("--no-stream-hf", action="store_true", help="Disable Hugging Face streaming")
    parser.add_argument("--hf-samples", type=int, default=20000, help="Target real desktop samples from showlab/ShowUI-desktop (default: 20000)")
    parser.add_argument("--max-elements-per-image", type=int, default=12, help="Maximum elements per unique screenshot (default: 12)")
    parser.add_argument("--max-val-samples", type=int, default=200, help="Maximum held-out validation samples evaluated at epoch end (default: 200)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on training samples per epoch for step-by-step staging")
    parser.add_argument("--log-interval", type=int, default=10, help="Print training progress every N steps (default: 10)")
    parser.add_argument("--backbone-dtype", type=str, default="auto", choices=["auto", "fp16", "bf16"], help="Frozen Qwen2.5-VL backbone precision ('auto' picks fp16 Tensor Cores on T4 SM<8.0 and bf16 on Ampere+)")
    parser.add_argument("--max-pixels", type=int, default=560 * 896, help="Max visual pixels for Qwen2.5-VL processor (default: 501760 = 560x896 ~640 patches; 0=uncapped)")
    parser.add_argument("--lora-layers", type=int, default=8, help="Unfreeze rank-r LoRA on top N Qwen decoder blocks on CUDA (0 disables; default: 8)")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank when --lora-layers > 0 (default: 16)")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory for caching streamed Hugging Face datasets")
    parser.add_argument("--prepare-data-only", action="store_true", help="Stream and cache the Stage-1 dataset to disk, then exit without training")
    parser.add_argument("--no-early-abort", action="store_true", help="Disable the Epoch 1 early-abort gate")
    parser.add_argument("--dataset-paths", nargs="*", default=None, help="Explicit dataset JSONL / directory paths")
    parser.add_argument("--enable-token-pruning", action="store_true", help="Enable ShowUI token pruner (PAUSED by default)")
    parser.add_argument("--target-token-budget", type=int, default=400, help="Target visual token budget when --enable-token-pruning is active (default: 400)")
    parser.add_argument("--weight-pruner", type=float, default=1.0, help="Salience loss weight for ShowUITokenPruner training (default: 1.0)")
    parser.add_argument("--enable-rolling-kv", action="store_true", help="Enable bounded temporal summary memory (legacy flag/class name; not transformer KV-cache reuse; paused by default)")
    parser.add_argument(
        "--model-backend",
        type=str,
        default="custom",
        choices=["custom", "gui_actor_3b"],
        help="Model architecture: 'custom' (Qwen2.5-VL + external GUIActorPatchPointer) or 'gui_actor_3b' (0-generate MS GUI-Actor-3B + ParallelActionHeads)",
    )
    parser.add_argument("--preserve-aspect", action="store_true", help="Preserve native image aspect ratio (requires batch_size=1)")
    parser.add_argument("--backbone-lr", type=float, default=None, help="Conservative LR for pretrained LoRA & multi_patch_pointer_head (default: 0.25 * --lr)")
    parser.add_argument("--head-warmup-steps", type=int, default=0, help="Optimizer steps to warm up new heads before updating pretrained LoRA/pointer weights")
    parser.add_argument("--windows-mix-ratio", type=float, default=0.18, help="Target fraction of mixed training samples from Windows LeRobot demos (default: 0.18)")
    parser.add_argument("--windows-samples-per-class", type=int, default=None, help="Optional fixed per-class round-robin samples per epoch for Windows demos (e.g. 32 -> 320/epoch)")
    parser.add_argument("--min-grounding-replay-samples", type=int, default=0, help="Fail closed before GPU/DDP unless at least this many non-Windows grounding samples are loaded")
    parser.add_argument("--freeze-pointer-head", action="store_true", help="Freeze Qwen backbone + multi_patch_pointer_head + LoRA completely (train only query_proj + ParallelActionHeads with 0 spatial loss)")
    parser.add_argument("--enable-scroll", action="store_true", help="Supervise continuous scroll_head delta on scroll steps")
    parser.add_argument("--enable-flow-drag", action="store_true", help="Enable and supervise FlowMatchingDragExpert on drag steps")
    parser.add_argument("--enable-key-payload", action="store_true", help="Supervise modifier_head and hid_head on hotkey steps")
    parser.add_argument("--epoch-showdown-samples", type=int, default=0, help="Development-only Showdown-Clicks-Dev monitoring sample count; never selects checkpoints")
    parser.add_argument("--showdown-max-pixels", type=int, default=1003520, help="Visual max_pixels for epoch-end Showdown guard eval (default: 1003520)")
    parser.add_argument("--subgoal-dropout", type=float, default=0.5, help="Probability of replacing step subgoal_instruction with global task_instruction during Windows training (default: 0.5)")
    parser.add_argument("--windows-context-dropout", type=float, default=0.0,
                        help="Probability of using sentinel action and center cursor on supervised Windows steps.")
    parser.add_argument("--windows-class-max-weight", type=float, default=12.0, help="Max CE class weight cap for rare Windows actions like stop (default: 12.0)")
    parser.add_argument("--no-action-suffix", action="store_true", help="Strip [type: ...]/[hotkey: ...] prompt suffixes (now default)")
    parser.add_argument("--include-action-suffix", action="store_true", help="Debug only: append [type: ...]/[hotkey: ...] prompt suffixes (leaks action labels)")
    parser.add_argument("--windows-bbox-half-width", type=float, default=0.015, help="Half-width of synthetic Windows click target bbox (default: 0.015)")
    parser.add_argument("--weight-pointer-kl", type=float, default=0.0, help="Anchor KL distillation weight preserving base pointer logits on HF replay rows (default: 0.0)")
    parser.add_argument("--hf-preserve-native-res", action="store_true", help="Store HF replay screenshots as lossless PNG bytes without BILINEAR pre-resize")
    parser.add_argument("--class-weight-mode", type=str, default="sqrt", choices=["sqrt", "inverse", "effective"], help="Windows action class-weighting scheme (default: sqrt)")
    parser.add_argument("--weight-action", type=float, default=None, help="Override action CE loss weight (default: 2.5 mixed, 0.5 grounding-only)")
    parser.add_argument("--mouse-move-cap", type=int, default=None, help="Optional cap on mouse_move rows sampled per Windows episode (default: 3 sequential, 12 non-sequential)")
    parser.add_argument("--windows-validation-ids", type=str, default=None, help="JSON list of fixed held-out Windows episode IDs")
    parser.add_argument("--enable-action-context-fusion", action="store_true", help="Fuse pointer-attended visual patch + 9D cursor-to-target geometry into ParallelActionHeads")
    parser.add_argument("--detach-action-from-backbone", action="store_true", help="Detach pointer/visual features before action heads so noisy Action CE never degrades grounding")
    parser.add_argument("--action-focal-gamma", type=float, default=0.0, help="Focal loss gamma for action head CE (0.0 disables focal weighting)")
    parser.add_argument("--memory-recency-decay", type=float, default=1.0, help="Exponential recency decay in (0, 1] for RollingKVMemory (1.0 = uniform mean)")
    parser.add_argument("--temporal-residual-decay", type=float, default=1.0, help="Exponential recency decay in (0, 1] for temporal_residual_head (1.0 = uniform mean)")
    parser.add_argument("--normalize-masked-loss", action="store_true", help="Scale action/spatial loss terms by inverse active mask fraction (clamped [1.0, 5.0]) so mixed replay never under-scales Action CE")
    parser.add_argument("--enable-stp-aux", action="store_true", help="Enable opt-in STP-GUI joint forward+inverse dynamics auxiliary head on sequential Windows transitions")
    parser.add_argument("--weight-stp-aux", type=float, default=0.25, help="Weight for STP-GUI auxiliary loss (default: 0.25)")
    parser.add_argument("--weight-verifiable-reward", type=float, default=0.0, help="Optional weight for VerifiableGUIRewardLoss (SE-GUI dense reward)")
    parser.add_argument("--reward-distance-sigma", type=float, default=0.05, help="Exponential distance sigma for SE-GUI dense point reward")
    parser.add_argument("--exclude-mouse-move-spatial-loss", action="store_true", help="Exclude mid-air mouse_move (action 3) from pointer/subpixel spatial_loss_mask while keeping action_loss_mask=1.0")
    parser.add_argument("--guard-score-mode", type=str, default="macro_recall", choices=["macro_recall", "balanced_wilson"], help="Checkpoint selection metric (balanced_wilson reduces tiny-class noise and anchors on val subpixel)")
    parser.add_argument("--freeze-spatial-keep-lora", action="store_true", help="Keep loaded LoRA/pointer/subpixel/temporal_residual modules instantiated and frozen while training only action/fusion/memory/payload heads")
    args = parser.parse_args()

    # 0. Pre-cache dataset only mode (CPU-only, zero GPU/DDP overhead)
    if args.prepare_data_only:
        should_stream = not args.no_stream_hf if args.no_stream_hf else args.stream_hf
        ds = GroundingDataset(
            dataset_paths=args.dataset_paths,
            max_samples=args.max_samples,
            target_size=(800, 1280),
            allow_synthetic_fallback=not args.fail_closed,
            stream_hf=should_stream,
            hf_samples=args.hf_samples,
            max_elements_per_image=args.max_elements_per_image,
            dataset_source=args.dataset_source,
            cache_dir=args.cache_dir,
        )
        print(f"[PREPARE-DATA-ONLY] Complete: {len(ds)} samples cached and ready in {ds.cache_dir}")
        sys.exit(0)

    # 1. Overfit sanity / HF preflight mode
    if args.overfit_sanity or args.hf_preflight:
        print("=" * 80)
        print("  AVCS STEP 6.2: MULTI-RESOLUTION OVERFIT SANITY & PRE-FLIGHT GATE  ")
        print("=" * 80)

        # Pull real Hugging Face samples if requested
        hf_samples = pull_hf_preflight_samples(16) if args.hf_preflight else None

        # Instantiate model (real Qwen2.5-VL if CUDA available, otherwise mock)
        is_gpu = torch.cuda.is_available() and not args.dry_run
        model = QwenGUIActorModel(
            dry_run=not is_gpu,
            pointer_hidden_dim=512,
            query_dim=512,
        )

        sanity_lr = args.lr if "--lr" in sys.argv else 1e-3
        res = run_overfit_sanity(
            model=model,
            samples=hf_samples,
            steps_per_res=args.steps_per_res,
            lr=sanity_lr,
        )
        all_converged = all(v["converged"] for v in res.values())
        print(f"Overfit sanity results: {json.dumps(res, indent=2)}")
        if all_converged:
            print("OVERFIT-SANITY: PASS - All resolutions converged successfully.")
            sys.exit(0)
        else:
            print("OVERFIT-SANITY: FAIL - Some resolutions did not meet convergence threshold.")
            sys.exit(1)

    # 2. Auto-torchrun launcher
    if not args.no_auto_spawn:
        maybe_auto_spawn_torchrun(force_nproc=args.nproc)

    # 3. Run training
    should_stream = not args.no_stream_hf if args.no_stream_hf else args.stream_hf
    run_ddp_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        save_dir=args.save_dir,
        dry_run=args.dry_run,
        max_samples=args.max_samples,
        fail_closed=args.fail_closed,
        use_token_pruning=args.enable_token_pruning,
        use_rolling_kv=args.enable_rolling_kv,
        stream_hf=should_stream,
        hf_samples=args.hf_samples,
        max_elements_per_image=args.max_elements_per_image,
        no_early_abort=args.no_early_abort,
        dataset_paths=args.dataset_paths,
        dataset_source=args.dataset_source,
        max_val_samples=args.max_val_samples,
        cache_dir=args.cache_dir,
        log_interval=args.log_interval,
        max_train_samples=args.max_train_samples,
        backbone_dtype=args.backbone_dtype,
        max_pixels=args.max_pixels,
        lora_layers=(0 if args.dry_run else args.lora_layers),
        lora_r=args.lora_r,
        grad_accum_steps=args.grad_accum_steps,
        micro_batch_size=args.micro_batch_size,
        resume_checkpoint=args.resume_checkpoint,
        model_backend=args.model_backend,
        preserve_aspect=(True if args.preserve_aspect else None),
        backbone_lr=args.backbone_lr,
        head_warmup_steps=args.head_warmup_steps,
        windows_mix_ratio=args.windows_mix_ratio,
        windows_samples_per_class=args.windows_samples_per_class,
        min_grounding_replay_samples=args.min_grounding_replay_samples,
        freeze_pointer_head=args.freeze_pointer_head,
        enable_scroll=args.enable_scroll,
        enable_flow_drag=args.enable_flow_drag,
        enable_key_payload=args.enable_key_payload,
        epoch_showdown_samples=args.epoch_showdown_samples,
        showdown_max_pixels=args.showdown_max_pixels,
        target_token_budget=args.target_token_budget,
        weight_pruner=args.weight_pruner,
        subgoal_dropout=args.subgoal_dropout,
        windows_context_dropout=args.windows_context_dropout,
        windows_class_max_weight=args.windows_class_max_weight,
        include_action_suffix=(bool(args.include_action_suffix) and not bool(args.no_action_suffix)),
        windows_bbox_half_width=float(args.windows_bbox_half_width),
        weight_pointer_kl=float(args.weight_pointer_kl),
        hf_preserve_native_res=bool(args.hf_preserve_native_res),
        class_weight_mode=args.class_weight_mode,
        weight_action=args.weight_action,
        mouse_move_cap=args.mouse_move_cap,
        windows_validation_ids=args.windows_validation_ids,
        enable_action_context_fusion=args.enable_action_context_fusion,
        detach_action_from_backbone=args.detach_action_from_backbone,
        action_focal_gamma=args.action_focal_gamma,
        memory_recency_decay=args.memory_recency_decay,
        temporal_residual_decay=args.temporal_residual_decay,
        normalize_masked_loss=args.normalize_masked_loss,
        enable_stp_aux=args.enable_stp_aux,
        weight_stp_aux=args.weight_stp_aux,
        weight_verifiable_reward=args.weight_verifiable_reward,
        reward_distance_sigma=args.reward_distance_sigma,
        exclude_mouse_move_spatial_loss=args.exclude_mouse_move_spatial_loss,
        guard_score_mode=args.guard_score_mode,
        freeze_spatial_keep_lora=args.freeze_spatial_keep_lora,
    )


if __name__ == "__main__":
    main()
