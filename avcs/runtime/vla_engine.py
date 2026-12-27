"""AVCS Fast VLA Production Inference Engine.

The active GUI-Actor path uses one pointer/action forward per RGB observation.
Rolling temporal summaries condition that forward. The backbone recomputes
the visual and text inputs each step. Token pruning requires trained weights.
The sub-350 ms end-to-end budget is a deployment target.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import logging
import math
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from avcs.models.vla_cortex import (
    ACTION_VOCAB_10,
    GUIActorPatchPointer,
    ParallelActionHeads,
    RollingKVMemory,
    RollingMemoryState,
    ShowUITokenPruner,
)
from avcs.runtime.turbo_jpeg import decode_turbo_jpeg, encode_turbo_jpeg
from avcs.protocol.motor_context import MotorContext, model_hid_to_vk, vk_to_model_hid

logger = logging.getLogger("avcs.runtime.vla_engine")


HID_VK_TO_KEY: Dict[int, str] = {
    8: "backspace",
    9: "tab",
    13: "enter",
    27: "esc",
    32: "space",
    33: "page_up",
    34: "page_down",
    35: "end",
    36: "home",
    37: "left",
    38: "up",
    39: "right",
    40: "down",
    45: "insert",
    46: "delete",
    91: "win",
    92: "win",
    **{code: chr(code).lower() for code in range(48, 58)},
    **{code: chr(code).lower() for code in range(65, 91)},
    **{111 + i: f"f{i}" for i in range(1, 13)},
    **{
        vk_to_model_hid(vk): ch
        for vk, ch in (
            (0xBA, ";"),
            (0xBB, "="),
            (0xBC, ","),
            (0xBD, "-"),
            (0xBE, "."),
            (0xBF, "/"),
            (0xC0, "`"),
            (0xDB, "["),
            (0xDC, "\\"),
            (0xDD, "]"),
            (0xDE, "'"),
        )
    },
}


class FastVLAInferenceEngine:
    """High-throughput, sub-350ms real-time VLA inference engine."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        device: Optional[str] = None,
        precision: str = "fp16",
        enable_token_pruning: bool = False,
        target_token_budget: int = 400,
        enable_rolling_kv: bool = True,
        enable_cuda_graphs: bool = False,
        max_history_steps: int = 16,
        canonical_resolution: Tuple[int, int] = (400, 640),
        checkpoint_path: Optional[str] = None,
        dry_run: bool = True,
        max_pixels: int = 560 * 896,
        coord_strategy: Optional[str] = None,
        temperature: float = 0.05,
        confidence_temperature: float = 1.0,
        min_peak_probability: float = 0.75,
        fail_closed_wait: bool = True,
        model_backend: str = "auto",
        scroll_head_trained: bool = False,
        flow_drag_trained: bool = False,
        key_payload_trained: bool = False,
        openvino_dir: Optional[str] = None,
        ov_device: str = "CPU",
        type_text_burst_decoder: Optional[Callable[[torch.Tensor, str], str]] = None,
        collect_stage_timings: bool = False,
        backbone_dtype: Optional[str] = None,
        compile_backbone: bool = False,
        enable_topological_consensus: bool = False,
        reject_ambiguous_pointer: bool = False,
        enable_event_memory: bool = False,
        event_memory_max_events: int = 32,
        clip_frames: int = 1,
        clip_history_max_pixels: int = 0,
        enable_clip_kv_compression: bool = False,
        clip_kv_keep_ratio: float = 0.45,
        enable_low_conf_zoom: bool = False,
        zoom_crop_ratio: float = 0.40,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.precision = precision.lower()
        resolved_backbone_dtype = (backbone_dtype or "").strip().lower()
        if not resolved_backbone_dtype:
            resolved_backbone_dtype = "bf16" if self.precision == "bf16" else "auto"
        self.backbone_dtype = resolved_backbone_dtype
        self.compile_backbone = bool(compile_backbone)
        self.enable_token_pruning = enable_token_pruning
        self.target_token_budget = target_token_budget
        self.enable_rolling_kv = enable_rolling_kv
        self.enable_cuda_graphs = enable_cuda_graphs and torch.cuda.is_available()
        self.max_history_steps = max_history_steps
        self.canonical_resolution = canonical_resolution
        self.checkpoint_path = checkpoint_path
        self.dry_run = bool(dry_run)
        self.checkpoint_sha256: Optional[str] = None
        self.checkpoint_loaded = False
        self.max_pixels = int(max_pixels)
        self.model_backend = (model_backend or "auto").strip().lower()
        self.openvino_dir = str(openvino_dir) if openvino_dir else None
        self.ov_device = (ov_device or "CPU").strip().upper()
        self.collect_stage_timings = bool(collect_stage_timings)
        self.scroll_head_trained = bool(scroll_head_trained)
        self.flow_drag_trained = bool(flow_drag_trained)
        self.key_payload_trained = bool(key_payload_trained)
        if isinstance(confidence_temperature, bool) or not math.isfinite(float(confidence_temperature)) or float(confidence_temperature) <= 0.0:
            raise ValueError("confidence_temperature must be a finite positive float")
        self.temperature = float(temperature)
        self.confidence_temperature = float(confidence_temperature)
        self.min_peak_probability = float(min_peak_probability)
        if not 0.75 <= self.min_peak_probability <= 1.0:
            raise ValueError("min_peak_probability must be finite and in [0.75, 1]")
        self.fail_closed_wait = bool(fail_closed_wait)
        self.enable_topological_consensus = bool(enable_topological_consensus)
        self.reject_ambiguous_pointer = bool(reject_ambiguous_pointer)
        self._topological_consensus_gate: Optional[Any] = None
        if self.enable_topological_consensus:
            from avcs.models.predictive_action_cortex import TopologicalPointerConsensus
            self._topological_consensus_gate = TopologicalPointerConsensus()
        self.enable_event_memory = bool(enable_event_memory)
        self.event_memory_max_events = max(2, int(event_memory_max_events))
        self._session_event_memories: OrderedDict[str, Any] = OrderedDict()
        if int(clip_frames) < 1:
            raise ValueError("clip_frames must be >= 1")
        if int(clip_history_max_pixels) < 0:
            raise ValueError("clip_history_max_pixels must be >= 0")
        if not 0.0 < float(clip_kv_keep_ratio) <= 1.0:
            raise ValueError("clip_kv_keep_ratio must be in (0, 1]")
        if not 0.2 <= float(zoom_crop_ratio) <= 0.8:
            raise ValueError("zoom_crop_ratio must be in [0.2, 0.8]")
        self.enable_low_conf_zoom = bool(enable_low_conf_zoom)
        self.zoom_crop_ratio = float(zoom_crop_ratio)
        self.clip_frames = int(clip_frames)
        self.clip_history_max_pixels = int(clip_history_max_pixels)
        self.enable_clip_kv_compression = bool(enable_clip_kv_compression)
        self.clip_kv_keep_ratio = float(clip_kv_keep_ratio)
        self._session_clip_frames: OrderedDict[str, deque] = OrderedDict()
        self._session_clip_seqs: Dict[str, deque] = {}
        self._session_clip_last_seq: Dict[str, Any] = {}
        self._clip_kv_compressor: Optional[Any] = None
        if self.enable_clip_kv_compression and self.clip_frames > 1:
            from avcs.models.gui_kv import GUIKVCompressor
            self._clip_kv_compressor = GUIKVCompressor(
                keep_ratio=self.clip_kv_keep_ratio,
                latest_frame_keep_ratio=1.0,
            )

        self.session_memories: OrderedDict[str, RollingMemoryState] = OrderedDict()
        self._session_cursors: Dict[str, Tuple[int, Tuple[float, float]]] = {}
        self._memory_lock = threading.Lock()
        self._model_lock = threading.Lock()
        # Per-session locks serialize inference through the memory/cursor update
        # without blocking unrelated desktop sessions from running concurrently.
        self._session_inference_locks: Dict[str, threading.Lock] = {}
        self._session_lock_users: Dict[str, int] = {}
        self._max_sessions = 64
        self._cuda_graph_active = False
        self._cuda_graph: Optional[Any] = None
        self._static_input: Optional[torch.Tensor] = None
        self._static_output: Optional[Dict[str, torch.Tensor]] = None

        # Initialize or assign model
        if model is not None:
            self.model = model
        else:
            self.model = self._build_default_model(
                dry_run=dry_run,
                max_pixels=self.max_pixels,
                checkpoint_path=checkpoint_path,
                model_backend=self.model_backend,
                openvino_dir=self.openvino_dir,
                ov_device=self.ov_device,
                collect_stage_timings=self.collect_stage_timings,
            )

        is_qwen_actor = hasattr(self.model, "extract_features") and hasattr(self.model, "patch_proj")
        is_singlepass = hasattr(self.model, "generate_calls") and hasattr(self.model, "query_proj")
        is_openvino = hasattr(self.model, "ov_ir_dir")
        if is_openvino:
            self.model_backend = "openvino_3b"
        elif is_singlepass and self.model_backend == "auto":
            self.model_backend = "gui_actor_3b"
        if coord_strategy is not None:
            self.coord_strategy = coord_strategy.strip().lower()
        else:
            self.coord_strategy = (
                "subpixel" if (is_singlepass or self.model_backend in ("gui_actor_3b", "openvino_3b")) else "sharpened"
            )

        if self.enable_token_pruning and (is_singlepass or is_openvino):
            if getattr(self.model, "token_pruner", None) is None or not getattr(
                self.model, "token_pruner_weights_loaded", False
            ):
                raise ValueError(
                    "Sequence-level ShowUI pruning requires trained token_pruner weights; "
                    "refusing to run with random weights."
                )
        if type_text_burst_decoder is not None and hasattr(self.model, "type_text_burst"):
            self.model.type_text_burst.decoder = type_text_burst_decoder

        preserves_fp32_heads = is_qwen_actor or is_singlepass
        if getattr(self.model, "load_in_4bit", False):
            for m_name, child in self.model.named_children():
                if m_name != "backbone":
                    child.to(self.device)
        else:
            self.model.to(self.device)
        self.model.eval()

        # Precision handling: keep adapter/pointer heads in FP32 while backbone uses auto FP16/BF16
        if self.device.type == "cuda":
            if self.precision in ("fp16", "half") and not preserves_fp32_heads:
                self.model = self.model.half()
            elif self.precision in ("fp8", "e4m3"):
                self._apply_fp8_quantization()
        else:
            # On CPU, keep FP32 or bfloat16
            self.precision = "fp32"

        # Initialize helper modules if not integrated inside model
        self.pruner = (
            ShowUITokenPruner(in_dim=512, target_budget=target_token_budget, min_budget=64).to(self.device)
            if enable_token_pruning and not (is_singlepass or is_openvino)
            else None
        )
        self.memory = (
            RollingKVMemory(feat_dim=512, context_dim=512, max_history_steps=max_history_steps).to(self.device)
            if enable_rolling_kv
            else None
        )
        if self.device.type == "cuda" and self.precision in ("fp16", "half") and not preserves_fp32_heads:
            if self.pruner is not None:
                self.pruner = self.pruner.half()
            if self.memory is not None:
                self.memory = self.memory.half()

        if self.compile_backbone:
            self.compile_model_backbone()

        logger.info(
            f"FastVLAInferenceEngine initialized on {self.device} (backend={self.model_backend}, "
            f"precision={self.precision}, backbone_dtype={self.backbone_dtype}, coord_strategy={self.coord_strategy}, "
            f"max_pixels={self.max_pixels}, token_pruning={self.enable_token_pruning}, "
            f"rolling_kv={self.enable_rolling_kv}, cuda_graphs={self.enable_cuda_graphs}, "
            f"compiled={getattr(self, '_backbone_compiled', False)}, ckpt_loaded={self.checkpoint_loaded})"
        )

    def compile_model_backbone(self, mode: str = "reduce-overhead") -> bool:
        """Optionally compile the underlying PyTorch backbone with torch.compile on CUDA."""
        self._backbone_compiled = False
        self._compile_restore_info = None
        self._compile_fallback_note = ""
        if self.device.type != "cuda" or not hasattr(torch, "compile"):
            return False
        backbone = getattr(self.model, "backbone", None)
        target = getattr(backbone, "model", None) or backbone or self.model
        if not isinstance(target, nn.Module):
            return False
        try:
            compiled = torch.compile(target, mode=mode, dynamic=True)
            if backbone is not None and hasattr(backbone, "model"):
                self._compile_restore_info = (backbone, "model", target)
                backbone.model = compiled
            elif backbone is not None:
                self._compile_restore_info = (self.model, "backbone", target)
                self.model.backbone = compiled
            else:
                self._compile_restore_info = (self, "model", target)
                self.model = compiled
            self._backbone_compiled = True
            logger.info("Compiled VLA backbone with torch.compile(mode=%s, dynamic=True).", mode)
            return True
        except Exception as exc:
            self._compile_restore_info = None
            logger.warning("torch.compile unavailable or failed (%s); continuing eager.", exc)
            return False

    @staticmethod
    def _is_torch_compile_runtime_error(exc: BaseException) -> bool:
        mod = getattr(type(exc), "__module__", "") or ""
        name = type(exc).__name__
        msg = str(exc)
        if mod.startswith(("torch._dynamo", "torch._inductor")):
            return True
        if name in {"InternalTorchDynamoError", "BackendCompilerFailed", "TorchRuntimeError", "Unsupported"}:
            return True
        return "is_compiling" in msg or "torch._dynamo" in msg

    def _restore_eager_backbone_on_compile_error(self, exc: BaseException) -> bool:
        if not getattr(self, "_backbone_compiled", False):
            return False
        if not self._is_torch_compile_runtime_error(exc):
            return False
        info = getattr(self, "_compile_restore_info", None)
        if not info:
            return False
        holder, attr_name, orig_target = info
        setattr(holder, attr_name, orig_target)
        self._backbone_compiled = False
        self._compile_restore_info = None
        self._compile_fallback_note = f"torch.compile_runtime_fallback:{type(exc).__name__}"
        try:
            dynamo = getattr(torch, "_dynamo", None)
            if dynamo is not None and hasattr(dynamo, "reset"):
                dynamo.reset()
        except Exception:
            pass
        logger.warning(
            "torch.compile failed at first forward (%s: %s); unwrapped back to eager mode.",
            type(exc).__name__,
            exc,
        )
        return True

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        *,
        device: Optional[str] = None,
        precision: str = "fp16",
        dry_run: bool = False,
        max_pixels: int = 560 * 896,
        enable_token_pruning: bool = False,
        target_token_budget: int = 400,
        enable_rolling_kv: bool = True,
        coord_strategy: Optional[str] = None,
        temperature: float = 0.05,
        confidence_temperature: float = 1.0,
        min_peak_probability: float = 0.75,
        fail_closed_wait: bool = True,
        model_backend: str = "auto",
        scroll_head_trained: bool = False,
        openvino_dir: Optional[str] = None,
        ov_device: str = "CPU",
        type_text_burst_decoder: Optional[Callable[[torch.Tensor, str], str]] = None,
        collect_stage_timings: bool = False,
        backbone_dtype: Optional[str] = None,
        compile_backbone: bool = False,
        clip_frames: int = 1,
        clip_history_max_pixels: int = 0,
        enable_clip_kv_compression: bool = False,
        clip_kv_keep_ratio: float = 0.45,
    ) -> "FastVLAInferenceEngine":
        """Constructs a production FastVLAInferenceEngine from a trained Step-6.2/Step-3 LoRA/head checkpoint."""
        return cls(
            device=device,
            precision=precision,
            dry_run=dry_run,
            max_pixels=max_pixels,
            checkpoint_path=checkpoint_path,
            enable_token_pruning=enable_token_pruning,
            target_token_budget=target_token_budget,
            enable_rolling_kv=enable_rolling_kv,
            coord_strategy=coord_strategy,
            temperature=temperature,
            confidence_temperature=confidence_temperature,
            min_peak_probability=min_peak_probability,
            fail_closed_wait=fail_closed_wait,
            model_backend=model_backend,
            scroll_head_trained=scroll_head_trained,
            openvino_dir=openvino_dir,
            ov_device=ov_device,
            type_text_burst_decoder=type_text_burst_decoder,
            collect_stage_timings=collect_stage_timings,
            backbone_dtype=backbone_dtype,
            compile_backbone=compile_backbone,
            clip_frames=clip_frames,
            clip_history_max_pixels=clip_history_max_pixels,
            enable_clip_kv_compression=enable_clip_kv_compression,
            clip_kv_keep_ratio=clip_kv_keep_ratio,
        )

    def _build_default_model(
        self,
        *,
        dry_run: bool = True,
        max_pixels: int = 560 * 896,
        checkpoint_path: Optional[str] = None,
        model_backend: str = "auto",
        openvino_dir: Optional[str] = None,
        ov_device: str = "CPU",
        collect_stage_timings: bool = False,
    ) -> nn.Module:
        """Constructs single-pass GUI-Actor model (openvino_3b, gui_actor_3b, or custom) and restores checkpoint."""
        import importlib.util

        ckpt_blob: Optional[Dict[str, Any]] = None
        resolved_backend = (model_backend or "auto").strip().lower()
        if checkpoint_path is not None:
            ckpt_file = Path(checkpoint_path)
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            try:
                with ckpt_file.open("rb") as stream:
                    digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                    stream.seek(0)
                    loaded_raw = torch.load(stream, map_location="cpu", weights_only=True)
                self.checkpoint_sha256 = digest.hexdigest()
            except Exception as safe_exc:
                raise RuntimeError(
                    f"Checkpoint {ckpt_file} rejected by safe weights_only=True loader: {safe_exc}"
                ) from safe_exc
            if not isinstance(loaded_raw, dict):
                raise ValueError(f"Invalid checkpoint payload in {ckpt_file}: expected dict, got {type(loaded_raw).__name__}")
            ckpt_blob = loaded_raw
            if resolved_backend == "auto":
                resolved_backend = str(ckpt_blob.get("model_backend") or "custom").strip().lower()
            if ckpt_blob.get("scroll_head_trained"):
                self.scroll_head_trained = True
            if ckpt_blob.get("flow_drag_trained"):
                self.flow_drag_trained = True
            if ckpt_blob.get("key_payload_trained"):
                self.key_payload_trained = True

        if openvino_dir and resolved_backend in ("auto", "gui_actor_3b", "openvino_3b"):
            resolved_backend = "openvino_3b"
        self.model_backend = resolved_backend

        def _extract_singlepass_meta(blob: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[int], bool, bool]:
            if blob is None:
                return None, None, None, False, False
            raw_state = blob.get("model_state_dict", blob)
            if not isinstance(raw_state, dict) or len(raw_state) == 0:
                raise ValueError(f"Empty model_state_dict in checkpoint {checkpoint_path}")
            state_clean = {
                (k[len("module."):] if k.startswith("module.") else k): v
                for k, v in raw_state.items()
            }
            qd, hd = None, None
            q_proj_w = state_clean.get("query_proj.0.weight")
            if torch.is_tensor(q_proj_w) and q_proj_w.dim() == 2:
                qd = int(q_proj_w.shape[0])
                hd = int(q_proj_w.shape[1])
            has_rkv = bool(
                blob.get("rolling_kv_enabled")
                or any(k.startswith("rolling_memory.") for k in state_clean)
            )
            has_drag = bool(
                blob.get("flow_drag_trained")
                or any(k.startswith("drag_expert.") for k in state_clean)
            )
            return state_clean, qd, hd, has_rkv, has_drag

        if resolved_backend == "openvino_3b":
            if not openvino_dir:
                raise ValueError("model_backend='openvino_3b' requires openvino_dir pointing to the OpenVINO IR directory.")
            cleaned_state, qd, hd, ckpt_rolling_kv, ckpt_flow_drag = _extract_singlepass_meta(ckpt_blob)
            if (ckpt_blob and (
                    ckpt_blob.get("action_context_fusion_enabled")
                    or float(ckpt_blob.get("memory_recency_decay", 1.0)) != 1.0
                    or float(ckpt_blob.get("temporal_residual_decay", 1.0)) != 1.0
                    or any(k.startswith("action_context_fusion.") for k in (cleaned_state or {})))):
                raise ValueError("This checkpoint requires the gui_actor_3b backend for action geometry and memory parity.")
            from avcs.runtime.openvino_vla import OpenVINOGUIActorSinglePassVLA
            if self.enable_token_pruning and not any(
                key.startswith("token_pruner.") for key in (cleaned_state or {})
            ):
                raise ValueError(
                    "Checkpoint has no sequence-level token_pruner weights; "
                    "keep ShowUI pruning disabled until trained weights are available."
                )
            model = OpenVINOGUIActorSinglePassVLA(
                ov_ir_dir=openvino_dir,
                ov_device=ov_device,
                max_pixels=int(max_pixels),
                query_dim=qd,
                backbone_hidden_dim=hd,
                enable_rolling_kv=ckpt_rolling_kv,
                enable_flow_drag=ckpt_flow_drag,
                max_history_steps=self.max_history_steps,
                enable_token_pruning=self.enable_token_pruning,
                target_token_budget=self.target_token_budget,
                collect_stage_timings=collect_stage_timings,
            )
            if cleaned_state is not None:
                lora_keys = [k for k in cleaned_state.keys() if ".lora_" in k or k.endswith(".base_layer.weight")]
                if lora_keys:
                    logger.warning(
                        "[Single-Pass VLA] OpenVINO backend ignoring %d unmerged LoRA checkpoint tensor(s); "
                        "merge LoRA weights into the exported OpenVINO IR first for parity.",
                        len(lora_keys),
                    )
                incompatible = model.load_state_dict(cleaned_state, strict=False)
                offset_keys = {
                    key for key in model.state_dict() if key.startswith("subpixel_offset_head.")
                }
                if hasattr(model, "subpixel_offset_weights_loaded"):
                    model.subpixel_offset_weights_loaded = bool(
                        offset_keys and offset_keys.issubset(cleaned_state.keys())
                    )
                pruner_keys = [k for k in model.state_dict() if k.startswith("token_pruner.")]
                model.token_pruner_weights_loaded = bool(pruner_keys) and not any(
                    key in incompatible.missing_keys for key in pruner_keys
                )
                if self.enable_token_pruning and not model.token_pruner_weights_loaded:
                    raise ValueError(
                        "Checkpoint has no complete trained sequence-level token_pruner. "
                        "Keep ShowUI pruning disabled until weights are trained and validated."
                    )
                self.checkpoint_loaded = True
            self.device = torch.device("cpu")
            return model

        if resolved_backend == "gui_actor_3b":
            from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

            cleaned_state, qd, hd, ckpt_rolling_kv, ckpt_flow_drag = _extract_singlepass_meta(ckpt_blob)
            qdim = qd if qd is not None else 512
            hdim = hd if hd is not None else 2048
            if self.enable_token_pruning and not any(
                key.startswith("token_pruner.") for key in (cleaned_state or {})
            ):
                raise ValueError(
                    "Checkpoint has no sequence-level token_pruner weights; "
                    "keep ShowUI pruning disabled until trained weights are available."
                )

            model = MSGUIActorSinglePassVLA(
                max_pixels=int(max_pixels),
                backbone_dtype=self.backbone_dtype,
                query_dim=qdim,
                backbone_hidden_dim=hdim,
                train_pointer_head=True,
                enable_rolling_kv=ckpt_rolling_kv,
                enable_flow_drag=ckpt_flow_drag,
                max_history_steps=self.max_history_steps,
                dry_run=bool(dry_run),
                conditional_drag_inference=True,
                enable_token_pruning=self.enable_token_pruning,
                target_token_budget=self.target_token_budget,
                enable_action_context_fusion=bool(
                    (ckpt_blob or {}).get("action_context_fusion_enabled", False)
                    or any(k.startswith("action_context_fusion.") for k in (cleaned_state or {}))
                ),
                detach_action_from_backbone=bool((ckpt_blob or {}).get("detach_action_from_backbone", False)),
                memory_recency_decay=float((ckpt_blob or {}).get("memory_recency_decay", 1.0)),
                temporal_residual_decay=float((ckpt_blob or {}).get("temporal_residual_decay", 1.0)),
            )
            if ckpt_blob is not None and cleaned_state is not None:
                ckpt_lora = ckpt_blob.get("lora_config")
                if not dry_run and isinstance(ckpt_lora, dict) and int(ckpt_lora.get("lora_layers", 0)) > 0:
                    if getattr(model, "lora_config", None) is None:
                        model.enable_lora(
                            lora_layers=int(ckpt_lora["lora_layers"]),
                            r=int(ckpt_lora.get("r", 16)),
                            lora_alpha=float(ckpt_lora.get("lora_alpha", 32.0)),
                            lora_dropout=float(ckpt_lora.get("lora_dropout", 0.05)),
                        )
                incompatible = model.load_state_dict(cleaned_state, strict=False)
                missing_geometry = [
                    k for k in incompatible.missing_keys if k.startswith("action_context_fusion.")
                ]
                if missing_geometry:
                    raise ValueError(f"Incomplete action geometry checkpoint: {missing_geometry}")
                offset_keys = {
                    key for key in model.state_dict() if key.startswith("subpixel_offset_head.")
                }
                if hasattr(model, "subpixel_offset_weights_loaded"):
                    model.subpixel_offset_weights_loaded = bool(
                        offset_keys and offset_keys.issubset(cleaned_state.keys())
                    )
                pruner_keys = [k for k in model.state_dict() if k.startswith("token_pruner.")]
                model.token_pruner_weights_loaded = bool(pruner_keys) and not any(
                    key in incompatible.missing_keys for key in pruner_keys
                )
                if self.enable_token_pruning and not model.token_pruner_weights_loaded:
                    raise ValueError(
                        "Checkpoint has no complete trained sequence-level token_pruner. "
                        "Keep ShowUI pruning disabled until weights are trained and validated."
                    )
                if not dry_run and hasattr(model, "merge_lora_weights"):
                    merged_cnt = model.merge_lora_weights()
                    if merged_cnt > 0:
                        logger.info(f"Merged {merged_cnt} LoRA projections into frozen backbone for zero-overhead single-pass inference.")
                if hasattr(model, "backbone") and hasattr(model.backbone, "multi_patch_pointer_head"):
                    model.backbone.multi_patch_pointer_head.float()
                self.checkpoint_loaded = True
            return model

        try:
            train_script = Path(__file__).resolve().parent.parent.parent / "kaggle" / "train_vla_gui_actor.py"
            if train_script.exists():
                spec = importlib.util.spec_from_file_location("avcs_kaggle_train_vla_gui_actor", train_script)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                model = mod.QwenGUIActorModel(
                    dry_run=dry_run,
                    pointer_hidden_dim=512,
                    query_dim=512,
                    max_pixels=max_pixels,
                    use_token_pruning=self.enable_token_pruning,
                    target_token_budget=self.target_token_budget,
                    use_rolling_kv=self.enable_rolling_kv,
                    max_history_steps=self.max_history_steps,
                )
                if checkpoint_path is not None:
                    mod.load_checkpoint_into_model(model, checkpoint_path)
                    self.checkpoint_loaded = True
                return model
        except FileNotFoundError:
            raise
        except Exception as exc:
            if checkpoint_path is not None:
                raise RuntimeError(f"Failed to load QwenGUIActorModel checkpoint {checkpoint_path}: {exc}") from exc
            # Standalone fallback model
            class StandaloneFastModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.patch_proj = nn.Linear(2048, 512)
                    self.query_proj = nn.Linear(2048, 512)
                    self.pointer = GUIActorPatchPointer(query_dim=512, patch_dim=512, hidden_dim=512)
                    self.action_heads = ParallelActionHeads(in_dim=512, num_actions=len(ACTION_VOCAB_10))

                def forward(self, images, **kwargs):
                    b = images.shape[0]
                    k_patches = 256
                    gw, gh = 16, 16
                    dt = images.dtype
                    dummy_patch = torch.randn(b, k_patches, 2048, device=images.device, dtype=dt)
                    dummy_pooled = torch.randn(b, 2048, device=images.device, dtype=dt)
                    p_patches = self.patch_proj(dummy_patch)
                    p_query = self.query_proj(dummy_pooled)

                    xs = (torch.arange(gw, device=images.device, dtype=dt) + 0.5) / gw
                    ys = (torch.arange(gh, device=images.device, dtype=dt) + 0.5) / gh
                    my, mx = torch.meshgrid(ys, xs, indexing="ij")
                    patch_coords = torch.stack([mx.flatten(), my.flatten()], dim=-1)

                    ptr_out = self.pointer(
                        query_input=p_query.unsqueeze(1),
                        patch_tokens=p_patches,
                        patch_coords=patch_coords,
                        patch_stride=(1.0 / gw, 1.0 / gh),
                    )
                    act_out = self.action_heads(p_query)
                    return {
                        "action_logits": act_out.action_logits,
                        "target_coords": ptr_out.coords,
                        "action_names": act_out.action_name,
                    }

            return StandaloneFastModel()

    def _apply_fp8_quantization(self) -> None:
        """Honest guard: weight-only/kernel FP8 quantization is not wired into this engine."""
        logger.warning(
            "Requested FP8 quantization is not implemented in FastVLAInferenceEngine; keeping fp16."
        )
        self.precision = "fp16"

    def preprocess_image(self, image: Union[Image.Image, np.ndarray, bytes]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Preprocesses input screen frame into normalized tensor with dynamic non-square patch grid."""
        if isinstance(image, bytes):
            image = decode_turbo_jpeg(image)

        if isinstance(image, Image.Image):
            orig_w, orig_h = image.size
            img_resized = image.resize((self.canonical_resolution[1], self.canonical_resolution[0]), Image.BILINEAR)
            arr = np.array(img_resized, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            # (H, W, C) -> (1, C, H, W)
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor, (orig_w, orig_h)

        elif isinstance(image, np.ndarray):
            orig_h, orig_w = image.shape[:2]
            pil_img = Image.fromarray(image.astype(np.uint8))
            return self.preprocess_image(pil_img)

        raise ValueError(f"Unsupported image type: {type(image)}")

    def _to_native_pil(self, image: Union[Image.Image, np.ndarray, bytes]) -> Image.Image:
        if isinstance(image, bytes):
            image = decode_turbo_jpeg(image)
        if isinstance(image, Image.Image):
            return image if image.mode == "RGB" else image.convert("RGB")
        if isinstance(image, np.ndarray):
            arr = image
            if arr.ndim == 2:
                arr_u8 = arr if arr.dtype == np.uint8 else arr.astype(np.uint8)
                return Image.fromarray(arr_u8, mode="L").convert("RGB")
            if arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            arr_u8 = arr if arr.dtype == np.uint8 else arr.astype(np.uint8)
            return Image.fromarray(arr_u8, mode="RGB")
        raise ValueError(f"Unsupported image type: {type(image)}")

    def _evict_lru_unpinned(
        self,
        store: OrderedDict,
        *,
        on_evict: Optional[Callable[[str], None]] = None,
        raise_if_pinned: bool = False,
    ) -> bool:
        """Evict the least-recently-used unpinned session from ``store`` (caller holds ``_memory_lock``)."""
        evicted = next(
            (cid for cid in store if self._session_lock_users.get(cid, 0) == 0),
            None,
        )
        if evicted is None:
            if raise_if_pinned:
                raise RuntimeError(
                    "VLA session capacity is full and every retained session is active; "
                    "retry after an inference finishes."
                )
            return False
        store.pop(evicted, None)
        if on_evict is not None:
            on_evict(evicted)
        return True

    def _drop_clip_session_locked(self, session_id: str) -> None:
        self._session_clip_frames.pop(session_id, None)
        self._session_clip_seqs.pop(session_id, None)
        self._session_clip_last_seq.pop(session_id, None)

    def _get_session_state(self, session_id: Optional[str]) -> Tuple[Optional[RollingMemoryState], int, Tuple[float, float]]:
        """Fetches bounded per-session RollingMemoryState and prior action/cursor context."""
        if not self.enable_rolling_kv or not session_id:
            return None, len(ACTION_VOCAB_10), (0.5, 0.5)
        with self._memory_lock:
            if session_id not in self.session_memories:
                if len(self.session_memories) >= self._max_sessions:
                    def _cleanup_evicted(evicted: str) -> None:
                        self._session_cursors.pop(evicted, None)
                        self._session_event_memories.pop(evicted, None)
                        self._drop_clip_session_locked(evicted)
                        if self._session_lock_users.get(evicted, 0) == 0:
                            self._session_inference_locks.pop(evicted, None)

                    self._evict_lru_unpinned(
                        self.session_memories,
                        on_evict=_cleanup_evicted,
                        raise_if_pinned=True,
                    )
                self.session_memories[session_id] = RollingMemoryState(
                    max_history_steps=self.max_history_steps
                )
            else:
                self.session_memories.move_to_end(session_id)
            mem_state = self.session_memories[session_id]
            prev_act, prev_xy = self._session_cursors.get(session_id, (len(ACTION_VOCAB_10), (0.5, 0.5)))
        return mem_state, prev_act, prev_xy

    def _acquire_session_inference_lock(self, session_id: str) -> threading.Lock:
        """Pin and acquire a session lock so LRU eviction cannot split its lock."""
        with self._memory_lock:
            lock = self._session_inference_locks.setdefault(session_id, threading.Lock())
            self._session_lock_users[session_id] = self._session_lock_users.get(session_id, 0) + 1
        lock.acquire()
        return lock

    def _release_session_inference_lock(self, session_id: str, lock: threading.Lock) -> None:
        lock.release()
        with self._memory_lock:
            remaining = self._session_lock_users.get(session_id, 1) - 1
            if remaining <= 0:
                self._session_lock_users.pop(session_id, None)
                if session_id not in self.session_memories:
                    self._session_inference_locks.pop(session_id, None)
            else:
                self._session_lock_users[session_id] = remaining

    def _update_clip_ring_locked(
        self,
        session_id: str,
        pil_img: Image.Image,
        frame_seq: Optional[Union[int, str]],
        *,
        return_snapshot: bool,
    ) -> Tuple[int, Optional[List[Image.Image]]]:
        """Insert a frame causally into the session clip ring (caller holds ``_memory_lock``)."""
        if isinstance(frame_seq, bool):
            raise ValueError("frame_seq must not be a boolean")
        dq = self._session_clip_frames.get(session_id)
        seq_dq = self._session_clip_seqs.get(session_id)
        if dq is None or dq.maxlen != self.clip_frames or seq_dq is None or seq_dq.maxlen != self.clip_frames:
            if session_id not in self._session_clip_frames:
                while len(self._session_clip_frames) >= self._max_sessions:
                    evicted = self._evict_lru_unpinned(
                        self._session_clip_frames,
                        on_evict=lambda cid: (
                            self._session_clip_seqs.pop(cid, None),
                            self._session_clip_last_seq.pop(cid, None),
                        ),
                    )
                    if not evicted:
                        return 0, ([pil_img.copy()] if return_snapshot else None)
            dq = deque(maxlen=self.clip_frames)
            seq_dq = deque(maxlen=self.clip_frames)
            self._session_clip_frames[session_id] = dq
            self._session_clip_seqs[session_id] = seq_dq
            self._session_clip_last_seq.pop(session_id, None)
        else:
            self._session_clip_frames.move_to_end(session_id)

        last_seq = self._session_clip_last_seq.get(session_id)
        if isinstance(frame_seq, int) and isinstance(last_seq, int):
            if frame_seq < last_seq:
                if not return_snapshot:
                    return len(dq), None
                causal = [img for s, img in zip(seq_dq, dq) if isinstance(s, int) and s <= frame_seq]
                if not causal or not any(s == frame_seq for s in seq_dq if isinstance(s, int)):
                    return len(dq), [pil_img.copy()]
                return len(dq), causal
            if frame_seq == last_seq:
                if not return_snapshot:
                    return len(dq), None
                causal = [img for s, img in zip(seq_dq, dq) if isinstance(s, int) and s <= frame_seq]
                return len(dq), (causal if causal else list(dq))

        if frame_seq is None or last_seq != frame_seq:
            dq.append(pil_img.copy())
            seq_dq.append(frame_seq)
            if frame_seq is not None:
                self._session_clip_last_seq[session_id] = frame_seq
        return len(dq), (list(dq) if return_snapshot else None)

    def push_clip_frame(
        self,
        session_id: str,
        image: Union[Image.Image, np.ndarray, bytes],
        *,
        frame_seq: Optional[Union[int, str]] = None,
    ) -> int:
        """Buffer an arrival-order decoded frame into the session's multi-frame clip ring.

        No-op unless ``clip_frames > 1`` and ``session_id`` is provided. Deduplicates
        consecutive pushes carrying the same non-None ``frame_seq`` and ignores stale
        older integer ``frame_seq`` values without rewinding ``last_seq``.
        """
        if self.clip_frames <= 1 or not session_id:
            return 0
        if isinstance(frame_seq, bool):
            raise ValueError("frame_seq must not be a boolean")
        pil_img = self._to_native_pil(image).copy()
        with self._memory_lock:
            n_frames, _ = self._update_clip_ring_locked(
                session_id, pil_img, frame_seq, return_snapshot=False
            )
            return n_frames

    def act(
        self,
        image: Union[Image.Image, np.ndarray, bytes],
        instruction: str = "Perform action",
        canvas_w: Optional[int] = None,
        canvas_h: Optional[int] = None,
        session_id: Optional[str] = None,
        motor_context: Optional[MotorContext] = None,
        frame_seq: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """Run one observation, optionally conditioned on client-confirmed motor history."""
        if (self.enable_rolling_kv or self.clip_frames > 1 or self.enable_event_memory) and session_id:
            session_lock = self._acquire_session_inference_lock(session_id)
            try:
                return self._act_unlocked(
                    image, instruction, canvas_w, canvas_h, session_id, motor_context, frame_seq=frame_seq
                )
            finally:
                self._release_session_inference_lock(session_id, session_lock)
        return self._act_unlocked(
            image, instruction, canvas_w, canvas_h, session_id, motor_context, frame_seq=frame_seq
        )

    def _act_unlocked(
        self,
        image: Union[Image.Image, np.ndarray, bytes],
        instruction: str,
        canvas_w: Optional[int],
        canvas_h: Optional[int],
        session_id: Optional[str],
        motor_context: Optional[MotorContext] = None,
        frame_seq: Optional[Union[int, str]] = None,
        _allow_zoom: bool = True,
        _stateless_crop: bool = False,
    ) -> Dict[str, Any]:
        """Run one forward step; caller serializes shared session state when needed."""
        t0 = time.perf_counter()
        if _stateless_crop:
            mem_state, prev_act_idx, prev_xy = None, len(ACTION_VOCAB_10), (0.5, 0.5)
        else:
            mem_state, prev_act_idx, prev_xy = self._get_session_state(session_id)
        if motor_context is not None:
            prev_act_idx, prev_xy = motor_context.action_index, motor_context.cursor_xy

        is_singlepass = hasattr(self.model, "generate_calls") and hasattr(self.model, "query_proj")
        if is_singlepass:
            pil_img = self._to_native_pil(image)
            in_w, in_h = pil_img.size
            gh = max(1, in_h // 28)
            gw = max(1, in_w // 28)
            sp_kwargs: Dict[str, Any] = {}
            if getattr(self.model, "enable_rolling_kv", False) and mem_state is not None:
                sp_kwargs["memory_state"] = mem_state
                sp_kwargs["prev_actions"] = torch.tensor([prev_act_idx], dtype=torch.long, device=self.device)
                sp_kwargs["cursor_pre_xy"] = torch.tensor([prev_xy], dtype=torch.float32, device=self.device)
            use_clip_ctx = (
                not _stateless_crop
                and self.clip_frames > 1
                and bool(session_id)
                and hasattr(self.model, "forward_clip")
            )
            clip_snapshot: Optional[List[Image.Image]] = None
            if use_clip_ctx and session_id is not None:
                with self._memory_lock:
                    _, clip_snapshot = self._update_clip_ring_locked(
                        session_id, pil_img, frame_seq, return_snapshot=True
                    )
            comp_arg = (
                self._clip_kv_compressor
                if (
                    use_clip_ctx
                    and self._clip_kv_compressor is not None
                    and not getattr(self.model, "dry_run", False)
                )
                else None
            )
            with self._model_lock, torch.no_grad():
                try:
                    if use_clip_ctx and clip_snapshot is not None:
                        out = self.model.forward_clip(
                            [clip_snapshot],
                            queries=[instruction],
                            history_max_pixels=self.clip_history_max_pixels,
                            kv_compressor=comp_arg,
                            **sp_kwargs,
                        )
                    else:
                        out = self.model([pil_img], queries=[instruction], **sp_kwargs)
                except Exception as exc:
                    if not self._restore_eager_backbone_on_compile_error(exc):
                        raise
                    if use_clip_ctx and clip_snapshot is not None:
                        out = self.model.forward_clip(
                            [clip_snapshot],
                            queries=[instruction],
                            history_max_pixels=self.clip_history_max_pixels,
                            kv_compressor=comp_arg,
                            **sp_kwargs,
                        )
                    else:
                        out = self.model([pil_img], queries=[instruction], **sp_kwargs)
        else:
            # 1. Preprocess & Turbo JPEG decode
            tensor, (in_w, in_h) = self.preprocess_image(image)
            tensor = tensor.to(device=self.device)
            if self.precision in ("fp16", "half"):
                tensor = tensor.half()

            # 2. Dynamic non-square patch grid computation
            # (H_patches, W_patches) = (H_grid // 2, W_grid // 2) matching native canvas aspect ratio
            gh = max(2, self.canonical_resolution[0] // 28)
            gw = max(2, self.canonical_resolution[1] // 28)
            grid_thw = torch.tensor([[1, gh * 2, gw * 2]], dtype=torch.long, device=self.device)

            # 3. Model forward execution (pass instruction when supported by model signature)
            forward_kwargs: Dict[str, Any] = {
                "image_grid_thw": grid_thw,
                "grid_hw": (gh, gw),
                "memory_state": mem_state,
            }
            try:
                sig = inspect.signature(self.model.forward)
                params = sig.parameters
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if "goals" in params or has_var_kw:
                    forward_kwargs["goals"] = [instruction]
                elif "queries" in params:
                    forward_kwargs["queries"] = [instruction]
                elif "instruction" in params:
                    forward_kwargs["instruction"] = instruction
                if not has_var_kw:
                    forward_kwargs = {
                        name: value for name, value in forward_kwargs.items() if name in params
                    }
            except (TypeError, ValueError):
                pass

            with self._model_lock, torch.no_grad():
                # Resolve supported arguments before invocation (above). A TypeError
                # raised inside forward is a model failure, not evidence that its
                # signature differs. Retrying can mutate rolling memory multiple
                # times for one captured frame and can hide the original defect.
                out = self.model(tensor, **forward_kwargs)

        # 5. Extract predicted discrete action, calibrated peak_probability, and coordinates
        if isinstance(out, dict):
            action_names = out.get("action_names") or out.get("action_types")
            action_logits = out.get("action_logits")
            attn_logits = out.get("attn_logits")
            attn_probs_raw = out.get("attn_probs")
            patch_coords = out.get("patch_coords")
            subpixel_coords = out.get("subpixel_coords")
            soft_coords = out.get("target_coords")
            single_action_type = out.get("action_type")
            grid_hw_out = out.get("grid_hw")
        else:
            action_names = getattr(out, "action_types", None) or getattr(out, "action_names", None)
            action_logits = getattr(out, "action_logits", None)
            attn_logits = getattr(out, "attn_logits", None)
            attn_probs_raw = getattr(out, "attn_probs", None)
            patch_coords = getattr(out, "patch_coords", None)
            subpixel_coords = getattr(out, "subpixel_coords", None)
            soft_coords = getattr(out, "target_coords", None)
            single_action_type = getattr(out, "action_type", None)
            grid_hw_out = getattr(out, "grid_hw", None)

        overflow = bool(out.get("backbone_overflow", False) if isinstance(out, dict)
                        else getattr(out, "backbone_overflow", False))
        if action_names and len(action_names) > 0:
            act_name = action_names[0]
        elif single_action_type:
            act_name = single_action_type
        elif action_logits is not None:
            act_idx = int(action_logits.argmax(dim=-1)[0].item())
            act_name = ACTION_VOCAB_10[act_idx] if act_idx < len(ACTION_VOCAB_10) else None
        else:
            act_name = None

        peak_probability = 0.0
        raw_peak_probability: Optional[float] = None
        sharpened_peak_probability: Optional[float] = None
        cluster_3x3_probability: Optional[float] = None
        entropy_certainty: Optional[float] = None
        topological_consensus_info: Optional[Dict[str, Any]] = None
        sharpened_coords = None
        if attn_logits is not None:
            logits_2d = attn_logits.squeeze(1) if (attn_logits.dim() == 3 and attn_logits.shape[1] == 1) else attn_logits.view(attn_logits.shape[0], -1)
            logits_f = logits_2d.float()
            # Keep coordinate sharpening temperature separate from calibrated gate confidence
            # so low T (e.g. 0.05) never inflates diffuse background noise past >= 0.75.
            probs = F.softmax(logits_f / max(self.temperature, 1e-4), dim=-1)

            if (
                attn_probs_raw is not None
                and torch.is_tensor(attn_probs_raw)
                and attn_probs_raw.numel() == logits_f.numel()
            ):
                unsharpened_probs = attn_probs_raw.reshape(logits_f.shape).float()
                row_sums = unsharpened_probs.sum(dim=-1, keepdim=True)
                unsharpened_probs = unsharpened_probs / row_sums.clamp_min(1e-12)
            else:
                unsharpened_probs = F.softmax(logits_f, dim=-1)

            if abs(self.confidence_temperature - 1.0) <= 1e-6:
                conf_probs = unsharpened_probs
            else:
                conf_probs = F.softmax(logits_f / max(self.confidence_temperature, 1e-4), dim=-1)

            # Keep reductions and the peak's neighborhood on device. Read the
            # diagnostics together instead of synchronizing CUDA for each one.
            p0 = unsharpened_probs[0]
            n_patches = int(p0.numel())
            peak = p0.max()
            diagnostics = [
                probs[0].max(), peak, peak if conf_probs is unsharpened_probs else conf_probs[0].max(),
                -(p0 * torch.log(p0.clamp_min(1e-12))).sum(), p0.min(),
            ]
            if isinstance(grid_hw_out, (tuple, list)) and len(grid_hw_out) == 2:
                g_h, g_w = int(grid_hw_out[0]), int(grid_hw_out[1])
                if g_h > 0 and g_w > 0 and g_h * g_w == n_patches:
                    masses = F.avg_pool2d(p0.reshape(1, 1, g_h, g_w), 3, 1, 1, divisor_override=1)
                    diagnostics.append(masses.flatten().gather(0, p0.argmax().view(1))[0])
            if torch.is_tensor(action_logits):
                diagnostics.append(torch.isfinite(action_logits).all().float())
            values = torch.stack(diagnostics).tolist()
            if torch.is_tensor(action_logits) and not values.pop():
                overflow = True
            sharp, raw, conf, ent, lowest, *cluster = values
            sharpened_peak_probability = sharp if math.isfinite(sharp) else 0.0
            raw_peak_probability = raw if math.isfinite(raw) else 0.0
            if math.isfinite(sharp) and 0.0 <= lowest and 0.0 < raw <= 1.0 and 0.0 <= conf <= 1.0:
                peak_probability = conf
            if n_patches >= 2 and math.isfinite(ent):
                entropy_certainty = max(0.0, min(1.0, 1.0 - ent / math.log(n_patches)))
            if cluster and math.isfinite(cluster[0]):
                cluster_3x3_probability = max(0.0, min(1.0, cluster[0]))

            if (
                self._topological_consensus_gate is not None
                and isinstance(grid_hw_out, (tuple, list))
                and len(grid_hw_out) == 2
            ):
                g_h, g_w = int(grid_hw_out[0]), int(grid_hw_out[1])
                tc_probs: Optional[torch.Tensor] = None
                if g_h > 0 and g_w > 0:
                    if g_h * g_w == n_patches:
                        tc_probs = unsharpened_probs[:1]
                    else:
                        kept_idx = out.get("kept_indices") if isinstance(out, dict) else getattr(out, "kept_indices", None)
                        if torch.is_tensor(kept_idx) and kept_idx.numel() == n_patches:
                            dense = torch.zeros(
                                (1, g_h * g_w),
                                dtype=unsharpened_probs.dtype,
                                device=unsharpened_probs.device,
                            )
                            idx_flat = kept_idx.reshape(1, -1).long()
                            if int(idx_flat.min().item()) >= 0 and int(idx_flat.max().item()) < g_h * g_w:
                                dense.scatter_(1, idx_flat, unsharpened_probs[:1])
                                tc_probs = dense
                if tc_probs is not None:
                    tc_out = self._topological_consensus_gate(tc_probs, grid_hw=(g_h, g_w))
                    topological_consensus_info = {
                        "consensus_xy": [
                            round(float(tc_out.consensus_coords[0, 0].item()), 6),
                            round(float(tc_out.consensus_coords[0, 1].item()), 6),
                        ],
                        "mode_mass": round(float(tc_out.mode_mass[0].item()), 6),
                        "secondary_mass": round(float(tc_out.secondary_mass[0].item()), 6),
                        "ambiguity_margin": round(float(tc_out.ambiguity_margin[0].item()), 6),
                        "spatial_spread": round(float(tc_out.spatial_spread[0].item()), 6),
                        "effective_confidence": round(float(tc_out.effective_confidence[0].item()), 6),
                        "is_ambiguous": bool(tc_out.is_ambiguous[0].item()),
                        "is_degenerate": bool(tc_out.is_degenerate[0].item()),
                    }

            if patch_coords is not None and not (
                (self.coord_strategy == "subpixel" and subpixel_coords is not None)
                or (self.coord_strategy == "soft" and soft_coords is not None)
            ):
                pcoords_3d = patch_coords.unsqueeze(0).expand(logits_2d.shape[0], -1, -1) if patch_coords.dim() == 2 else patch_coords
                sharpened_coords = torch.bmm(probs.unsqueeze(1), pcoords_3d.float()).squeeze(1)

        if attn_logits is None and torch.is_tensor(action_logits) and not bool(torch.isfinite(action_logits).all().item()):
            overflow = True

        if self.coord_strategy == "subpixel" and subpixel_coords is not None:
            target_coords = subpixel_coords
        elif self.coord_strategy == "sharpened" and sharpened_coords is not None:
            target_coords = sharpened_coords
        elif self.coord_strategy == "soft" and soft_coords is not None:
            target_coords = soft_coords
        else:
            target_coords = sharpened_coords if sharpened_coords is not None else (subpixel_coords if subpixel_coords is not None else soft_coords)

        # Every motor command needs the confidence floor. The client must
        # independently check the local capability grant before execution.
        point_ops = {
            "left_click",
            "right_click",
            "double_click",
            "triple_click",
            "middle_click",
            "mouse_move",
            "drag",
            "drag_start",
            "left_click_drag",
        }
        authorized = act_name in ("wait", "stop") or (
            (act_name in point_ops or act_name in ("scroll", "hotkey", "type_text"))
            and peak_probability >= self.min_peak_probability
        )
        if (
            self.reject_ambiguous_pointer
            and topological_consensus_info is not None
            and act_name in point_ops
            and (topological_consensus_info["is_ambiguous"] or topological_consensus_info["is_degenerate"])
        ):
            authorized = False
        if overflow:
            # Discard any temporal state updated with sanitized hidden vectors.
            authorized = False
            peak_probability = 0.0
            act_name = "wait"
            if session_id:
                with self._memory_lock:
                    self.session_memories.pop(session_id, None)
                    self._session_cursors.pop(session_id, None)
                    self._session_event_memories.pop(session_id, None)
                    self._drop_clip_session_locked(session_id)
        raw_act_name = act_name
        if act_name is None or (self.fail_closed_wait and not authorized):
            act_name = "wait"

        eff_w = int(canvas_w) if canvas_w is not None else (int(in_w) if is_singlepass else 1280)
        eff_h = int(canvas_h) if canvas_h is not None else (int(in_h) if is_singlepass else 800)

        # Coordinates normalized [0, 1] mapped to canvas pixels; never fabricate a center click when missing or non-finite (C-022)
        if target_coords is not None:
            norm_xy = target_coords[0].detach().cpu().float().numpy().tolist()
            if len(norm_xy) >= 2 and math.isfinite(norm_xy[0]) and math.isfinite(norm_xy[1]):
                nx = float(np.clip(norm_xy[0], 0.0, 1.0))
                ny = float(np.clip(norm_xy[1], 0.0, 1.0))
                pixel_x = min(int(round(nx * eff_w)), max(0, eff_w - 1))
                pixel_y = min(int(round(ny * eff_h)), max(0, eff_h - 1))
                coord: Optional[List[int]] = [pixel_x, pixel_y]
            else:
                nx, ny = 0.0, 0.0
                coord = None
                if act_name in point_ops:
                    act_name = "wait"
                    authorized = False
        else:
            nx, ny = 0.0, 0.0
            coord = None
            if act_name in point_ops:
                act_name = "wait"
                authorized = False

        zoom_refined = False
        zoom_crop_box: Optional[List[int]] = None
        coarse_peak_probability: Optional[float] = None
        if (
            _allow_zoom
            and self.enable_low_conf_zoom
            and not overflow
            and raw_act_name in point_ops
            and peak_probability < self.min_peak_probability
            and coord is not None
        ):
            base_pil = self._to_native_pil(image)
            bw, bh = base_pil.size
            if bw >= 32 and bh >= 32:
                crop_w = max(28, min(bw, int(round(bw * self.zoom_crop_ratio))))
                crop_h = max(28, min(bh, int(round(bh * self.zoom_crop_ratio))))
                cx_px = int(round(nx * bw))
                cy_px = int(round(ny * bh))
                x0 = max(0, min(bw - crop_w, cx_px - crop_w // 2))
                y0 = max(0, min(bh - crop_h, cy_px - crop_h // 2))
                x1, y1 = x0 + crop_w, y0 + crop_h
                zoom_crop = base_pil.crop((x0, y0, x1, y1))
                coarse_peak_probability = peak_probability
                zoom_crop_box = [x0, y0, x1, y1]
                # Stateless 2nd pass: never mutate self flags, rolling memory, or clip ring.
                z_res = self._act_unlocked(
                    zoom_crop,
                    instruction,
                    canvas_w=crop_w,
                    canvas_h=crop_h,
                    session_id=None,
                    motor_context=motor_context,
                    frame_seq=None,
                    _allow_zoom=False,
                    _stateless_crop=True,
                )
                z_peak = float(z_res.get("peak_probability", 0.0) or 0.0)
                z_nxy = z_res.get("normalized_xy")
                if (
                    not bool(z_res.get("backbone_overflow", False))
                    and z_peak >= self.min_peak_probability
                    and isinstance(z_nxy, list)
                    and len(z_nxy) == 2
                    and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in z_nxy)
                ):
                    nx = max(0.0, min(1.0, (x0 + float(z_nxy[0]) * crop_w) / float(bw)))
                    ny = max(0.0, min(1.0, (y0 + float(z_nxy[1]) * crop_h) / float(bh)))
                    pixel_x = min(int(round(nx * eff_w)), max(0, eff_w - 1))
                    pixel_y = min(int(round(ny * eff_h)), max(0, eff_h - 1))
                    coord = [pixel_x, pixel_y]
                    peak_probability = z_peak
                    act_name = raw_act_name
                    authorized = True
                    zoom_refined = True

        raw_sd = out.get("scroll_delta") if isinstance(out, dict) else getattr(out, "scroll_delta", None)
        scroll_delta_val: Optional[List[int]] = None
        if self.scroll_head_trained and torch.is_tensor(raw_sd) and raw_sd.numel() >= 2:
            sd_list = raw_sd.reshape(-1)[:2].detach().cpu().float().tolist()
            if all(math.isfinite(v) for v in sd_list):
                sx_c = max(-1.0, min(1.0, float(sd_list[0])))
                sy_c = max(-1.0, min(1.0, float(sd_list[1])))
                sx_d = int(round(sx_c * 10.0))
                sy_d = int(round(sy_c * 10.0))
                if sx_d != 0 or sy_d != 0:
                    scroll_delta_val = [sx_d, sy_d]

        raw_drag = out.get("drag_trajectory") if isinstance(out, dict) else getattr(out, "drag_trajectory", None)
        start_coordinate_val: Optional[List[int]] = None
        end_coordinate_val: Optional[List[int]] = None
        if self.flow_drag_trained and act_name in ("drag", "drag_start", "left_click_drag") and torch.is_tensor(raw_drag) and raw_drag.dim() >= 2 and raw_drag.shape[-1] == 2:
            flat_drag = raw_drag.reshape(-1, 2)
            if flat_drag.shape[0] > 0:
                start_pt = flat_drag[0].detach().cpu().float().tolist()
                end_pt = flat_drag[-1].detach().cpu().float().tolist()
                if all(math.isfinite(v) for v in start_pt):
                    sx = min(int(round(max(0.0, min(1.0, start_pt[0])) * eff_w)), max(0, eff_w - 1))
                    sy = min(int(round(max(0.0, min(1.0, start_pt[1])) * eff_h)), max(0, eff_h - 1))
                    start_coordinate_val = [sx, sy]
                if all(math.isfinite(v) for v in end_pt):
                    ex = min(int(round(max(0.0, min(1.0, end_pt[0])) * eff_w)), max(0, eff_w - 1))
                    ey = min(int(round(max(0.0, min(1.0, end_pt[1])) * eff_h)), max(0, eff_h - 1))
                    end_coordinate_val = [ex, ey]
        if act_name in ("drag", "drag_start", "left_click_drag") and start_coordinate_val is None and coord is not None:
            start_coordinate_val = list(coord)

        keys_val: Optional[List[str]] = None
        if self.key_payload_trained and act_name == "hotkey":
            raw_hid = out.get("hid_code") if isinstance(out, dict) else getattr(out, "hid_code", None)
            raw_mod = out.get("modifier_flags") if isinstance(out, dict) else getattr(out, "modifier_flags", None)
            hid_int = int(raw_hid.reshape(-1)[0].item()) if torch.is_tensor(raw_hid) and raw_hid.numel() > 0 else -1
            key_name = HID_VK_TO_KEY.get(hid_int)
            if key_name is None and model_hid_to_vk(hid_int) != -1:
                key_name = HID_VK_TO_KEY.get(model_hid_to_vk(hid_int))
            if key_name:
                mods_dict = raw_mod[0] if isinstance(raw_mod, list) and raw_mod and isinstance(raw_mod[0], dict) else {}
                combo = [m for m in ("ctrl", "alt", "shift", "cmd") if mods_dict.get(m)]
                combo.append(key_name)
                keys_val = combo

        if (
            (self.scroll_head_trained and act_name == "scroll" and scroll_delta_val is None)
            or (self.key_payload_trained and act_name == "hotkey" and keys_val is None)
            or (
                self.flow_drag_trained
                and act_name in ("drag", "drag_start", "left_click_drag")
                and (start_coordinate_val is None or end_coordinate_val is None)
            )
        ):
            authorized = False
            if self.fail_closed_wait:
                act_name = "wait"

        if motor_context is None and self.enable_rolling_kv and session_id and authorized and (coord is not None or act_name not in point_ops):
            act_idx_cur = ACTION_VOCAB_10.index(act_name) if act_name in ACTION_VOCAB_10 else len(ACTION_VOCAB_10)
            with self._memory_lock:
                self._session_cursors[session_id] = (act_idx_cur, (nx, ny))

        raw_response = (
            f'{{"action": "{act_name}", "coordinate": [{coord[0]}, {coord[1]}]}}'
            if coord is not None
            else f'{{"action": "{act_name}", "coordinate": null}}'
        )
        grid_hw_out = out.get("grid_hw") if isinstance(out, dict) else (gh, gw)
        if isinstance(out, dict) and out.get("visual_token_count") is not None:
            tok_cnt = int(out["visual_token_count"])
        elif isinstance(grid_hw_out, (tuple, list)) and len(grid_hw_out) == 2:
            tok_cnt = int(grid_hw_out[0]) * int(grid_hw_out[1])
        else:
            tok_cnt = int(self.target_token_budget if self.enable_token_pruning else gh * gw)

        text_payload_val = out.get("type_text_payload") if isinstance(out, dict) else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        event_memory_stats: Optional[Dict[str, int]] = None
        if self.enable_event_memory and session_id and not overflow:
            ctx_t = out.get("context") if isinstance(out, dict) else getattr(out, "context", None)
            if torch.is_tensor(ctx_t) and ctx_t.numel() > 0:
                vec = ctx_t.detach().float().reshape(ctx_t.shape[0], -1)[0].cpu()
                if torch.isfinite(vec).all():
                    from avcs.models.event_memory import EventMemoryForest
                    act_idx_em = ACTION_VOCAB_10.index(act_name) if act_name in ACTION_VOCAB_10 else 8
                    with self._memory_lock:
                        em = self._session_event_memories.get(session_id)
                        if em is None:
                            allocated = True
                            while len(self._session_event_memories) >= self._max_sessions:
                                if not self._evict_lru_unpinned(self._session_event_memories):
                                    allocated = False
                                    break
                            if allocated:
                                em = EventMemoryForest(
                                    window_size=self.max_history_steps,
                                    max_events=self.event_memory_max_events,
                                )
                                self._session_event_memories[session_id] = em
                        else:
                            self._session_event_memories.move_to_end(session_id)
                        if em is not None:
                            em.push(vec, action_idx=act_idx_em)
                            event_memory_stats = em.stats()

        res = {
            "action": act_name,
            "coordinate": coord,
            "start_coordinate": start_coordinate_val,
            "end_coordinate": end_coordinate_val,
            "keys": keys_val,
            "normalized_xy": [round(nx, 6), round(ny, 6)],
            "peak_probability": peak_probability,
            "raw_peak_probability": round(raw_peak_probability, 6) if raw_peak_probability is not None else None,
            "sharpened_peak_probability": round(sharpened_peak_probability, 6) if sharpened_peak_probability is not None else None,
            "cluster_3x3_probability": round(cluster_3x3_probability, 6) if cluster_3x3_probability is not None else None,
            "entropy_certainty": round(entropy_certainty, 6) if entropy_certainty is not None else None,
            "topological_consensus": topological_consensus_info,
            "event_memory": event_memory_stats,
            "authorized": authorized,
            "backbone_overflow": overflow,
            "coord_strategy": self.coord_strategy,
            "zoom_refined": zoom_refined,
            "zoom_crop_box": zoom_crop_box,
            "coarse_peak_probability": coarse_peak_probability,
            "checkpoint_loaded": self.checkpoint_loaded,
            "checkpoint_sha256": self.checkpoint_sha256 if self.checkpoint_loaded else None,
            "model_backend": self.model_backend,
            "max_pixels": self.max_pixels,
            "generate_calls": int(out.get("generate_calls", 0)) if isinstance(out, dict) else 0,
            "text_payload": text_payload_val,
            "type_text_payload": text_payload_val,
            "text": text_payload_val,
            "type_text_status": out.get("type_text_status") if isinstance(out, dict) else "unavailable",
            "type_text_decoder_calls": out.get("type_text_decoder_calls", 0) if isinstance(out, dict) else 0,
            "scroll_delta": scroll_delta_val,
            "raw_response": raw_response,
            "latency_ms": round(dt_ms, 2),
            "token_count": tok_cnt,
            "engine": "FastVLA-Production",
            "precision": self.precision,
            "cuda_graph": self._cuda_graph_active,
        }
        if self.clip_frames > 1 and isinstance(out, dict) and out.get("latest_frame_anchored"):
            counts = out.get("clip_frame_counts") or []
            raw_kv_st = out.get("kv_stats")
            res["clip_frame_count"] = int(counts[0]) if counts else 0
            res["latest_frame_anchored"] = bool(out.get("latest_frame_anchored"))
            res["total_clip_visual_token_count"] = out.get("total_clip_visual_token_count")
            res["clip_kv_stats"] = (
                asdict(raw_kv_st) if (raw_kv_st is not None and is_dataclass(raw_kv_st)) else None
            )
        if isinstance(out, dict) and "compiled_devices" in out:
            res["ov_device"] = out.get("ov_device", self.ov_device)
            res["compiled_devices"] = out["compiled_devices"]
        if isinstance(out, dict) and isinstance(out.get("stage_timings_ms"), dict):
            stage_timings = dict(out["stage_timings_ms"])
            model_ms = float(stage_timings.get("model_forward_total_ms", dt_ms))
            stage_timings["engine_postprocess_ms"] = round(max(0.0, dt_ms - model_ms), 3)
            res["stage_timings_ms"] = stage_timings
        return res

    def clear_session(self, session_id: str) -> None:
        """Clears rolling KV cache for a given session."""
        lock = self._acquire_session_inference_lock(session_id)
        try:
            with self._memory_lock:
                self.session_memories.pop(session_id, None)
                self._session_cursors.pop(session_id, None)
                self._session_event_memories.pop(session_id, None)
                self._drop_clip_session_locked(session_id)
        finally:
            self._release_session_inference_lock(session_id, lock)


# Global singleton instance + creation lock (C-023)
_GLOBAL_FAST_ENGINE: Optional[FastVLAInferenceEngine] = None
_GLOBAL_FAST_ENGINE_LOCK = threading.Lock()


def get_default_fast_engine() -> FastVLAInferenceEngine:
    """Returns or lazily initializes the global fast VLA inference engine."""
    global _GLOBAL_FAST_ENGINE
    with _GLOBAL_FAST_ENGINE_LOCK:
        if _GLOBAL_FAST_ENGINE is None:
            _GLOBAL_FAST_ENGINE = FastVLAInferenceEngine()
        return _GLOBAL_FAST_ENGINE


def set_default_fast_engine(engine: Optional[FastVLAInferenceEngine]) -> None:
    """Sets the global fast VLA inference engine."""
    global _GLOBAL_FAST_ENGINE
    with _GLOBAL_FAST_ENGINE_LOCK:
        _GLOBAL_FAST_ENGINE = engine
