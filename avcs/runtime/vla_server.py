"""AVCS Low-Latency VLA Production Inference Server (FastAPI + WebSocket).

Optimized for Sub-350ms Real-Time Desktop Agency:
1. Zero-Copy Buffer Handoff: memoryview binary header slicing and buffer passthrough.
2. Async Request Pipelining: Non-blocking thread-pool worker with stale-frame coalescing
   to guarantee zero head-of-line queuing lag.
3. Binary TurboJPEG Frame Handling: Raw binary frames (<35KB, <12ms) over persistent WebSocket.
4. Zero-Token Assistant Prefill: Instant coordinate emission without Chain-of-Thought prose leaks.
5. Pluggable Production Backends: TensorRT-LLM profile, CUDA Graph PureRGBVLAPolicy,
   FP16 HuggingFace Transformers, and High-Speed Deterministic Fallback.
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
from contextlib import asynccontextmanager
import hmac
import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, Field

from avcs.protocol.motor_context import MotorContext
from avcs.runtime.turbo_jpeg import (
    decode_turbo_jpeg,
    decode_turbo_jpeg_to_numpy,
    encode_turbo_jpeg,
)

logger = logging.getLogger("avcs.runtime.vla_server")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Assistant prefill prefix enforcing instant coordinate emission without markdown or prose
ASSISTANT_PREFILL = '{"action": "left_click", "coordinate": ['


def get_assistant_prefill(instruction: str = "") -> Tuple[str, str]:
    """Returns (action_type, prefill_prefix) matching instruction intent while defaulting to left_click."""
    inst = (instruction or "").lower()
    if "right" in inst and "click" in inst:
        act = "right_click"
    elif "double" in inst and "click" in inst:
        act = "double_click"
    elif "triple" in inst and "click" in inst:
        act = "triple_click"
    elif "middle" in inst and "click" in inst:
        act = "middle_click"
    elif "scroll" in inst:
        act = "scroll"
    elif "press" in inst or "key" in inst:
        act = "key"
    elif "wait" in inst:
        act = "wait"
    elif "stop" in inst:
        act = "stop"
    else:
        act = "left_click"
    return act, f'{{"action": "{act}", "coordinate": ['


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Initializes configured VLA backend cleanly on server startup."""
    _run_startup_initialization()
    yield


app = FastAPI(
    title="AVCS Low-Latency Production VLA Inference Engine",
    description="Sub-350ms real-time execution engine with zero-copy binary WebSocket streaming and TensorRT-LLM acceleration.",
    version="2.0.0",
    lifespan=_lifespan,
)

# Global model state & backend configuration
_model: Any = None
_processor: Any = None
_cuda_graph_runner: Any = None
_fast_engine: Any = None
_device: str = "cpu"
_custom_inference_handler: Optional[Callable[..., Dict[str, Any]]] = None
_configured_api_key: Optional[str] = None

# Global thread pool for CPU/GPU offloaded inference execution
_inference_executor: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(
    max_workers=max(2, os.cpu_count() or 4),
    thread_name_prefix="vla_infer_worker",
)


class ActRequest(BaseModel):
    instruction: str = Field(..., description="Goal instruction for desktop action")
    image_base64: str = Field(..., description="Base64 encoded JPEG or PNG screen frame")
    width: int = Field(1280, gt=0, description="Native canvas width")
    height: int = Field(800, gt=0, description="Native canvas height")
    seq: Optional[Union[int, str]] = Field(None, description="Client sequence or correlation ID")
    session_id: Optional[str] = Field(None, description="Optional stateful session ID for RollingKV")


class ActResponse(BaseModel):
    action: str = Field("wait", description="Predicted action kind")
    coordinate: Optional[List[int]] = Field(None, description="Predicted (x, y) screen coordinates")
    start_coordinate: Optional[List[int]] = Field(None, description="Predicted drag start coordinates")
    end_coordinate: Optional[List[int]] = Field(None, description="Predicted drag end coordinates")
    normalized_xy: Optional[List[float]] = Field(None, description="Normalized [0, 1] pointer coordinates")
    keys: Optional[List[str]] = Field(None, description="Predicted hotkey/key sequence")
    text_payload: Optional[str] = Field(None, description="Predicted text payload for type_text")
    scroll_delta: Optional[List[int]] = Field(None, description="Predicted continuous scroll delta")
    peak_probability: Optional[float] = Field(None, description="Calibrated spatial peak confidence")
    authorized: Optional[bool] = Field(None, description="Whether prediction met confidence floor")
    coord_strategy: Optional[str] = Field(None, description="Pointer decoding strategy")
    checkpoint_loaded: Optional[bool] = Field(None, description="Whether custom checkpoint weights were restored")
    checkpoint_sha256: Optional[str] = Field(None, description="Digest of the loaded checkpoint")
    error: Optional[str] = Field(None, description="Optional server execution error detail")
    raw_response: str = Field("", description="Raw model generation or assistant prefill output")
    latency_ms: float = Field(..., description="Server model execution latency in milliseconds")
    decode_ms: float = Field(0.0, description="Image decompression latency in milliseconds")
    queue_ms: float = Field(0.0, description="Pipeline queuing latency in milliseconds")
    total_server_ms: float = Field(0.0, description="Total server-side processing latency")
    seq: Optional[Union[int, str]] = Field(None, description="Echoed sequence or correlation ID")


_cuda_graph_lock = threading.Lock()


def set_inference_handler(handler: Optional[Callable[..., Dict[str, Any]]]) -> None:
    """Sets a custom model inference handler (useful for testing and pluggable backends)."""
    global _custom_inference_handler
    _custom_inference_handler = handler


def set_cuda_graph_runner(runner: Any) -> None:
    """Registers a captured CUDA Graph or static policy runner for sub-40ms execution."""
    global _cuda_graph_runner
    _cuda_graph_runner = runner


def set_fast_engine(engine: Any) -> None:
    """Registers FastVLAInferenceEngine for sub-350ms production inference."""
    global _fast_engine, _device
    _fast_engine = engine
    if engine is not None and getattr(engine, "device", None) is not None:
        _device = str(engine.device)


def get_fast_engine() -> Any:
    """Returns the registered FastVLAInferenceEngine."""
    global _fast_engine
    return _fast_engine


def set_api_key(api_key: Optional[str]) -> None:
    """Configures the expected API key for /act and /ws/act (None reverts to env check)."""
    global _configured_api_key
    cleaned = api_key.strip() if isinstance(api_key, str) else None
    _configured_api_key = cleaned or None


def get_api_key() -> Optional[str]:
    """Returns the active API key from programmatic config or environment."""
    if _configured_api_key:
        return _configured_api_key
    env_key = os.environ.get("AVCS_VLA_API_KEY") or os.environ.get("VLA_SERVER_API_KEY") or ""
    cleaned = env_key.strip()
    return cleaned or None


def _is_loopback_host(host: str) -> bool:
    normalized = (host or "").strip().lower().strip("[]")
    return normalized in _LOOPBACK_HOSTS


def _extract_token_from_headers(headers: Any, query_token: Optional[str] = None) -> Optional[str]:
    if headers is not None:
        x_api = headers.get("x-api-key")
        if isinstance(x_api, str) and x_api.strip():
            return x_api.strip()
        auth_hdr = headers.get("authorization")
        if isinstance(auth_hdr, str):
            parts = auth_hdr.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
    if isinstance(query_token, str) and query_token.strip():
        return query_token.strip()
    return None


def _verify_api_key(headers: Any, query_token: Optional[str] = None) -> bool:
    expected = get_api_key()
    if expected is None:
        return True
    provided = _extract_token_from_headers(headers, query_token=query_token)
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def load_fast_vla_engine(
    checkpoint_path: Optional[str] = None,
    *,
    model_backend: str = "gui_actor_3b",
    device: Optional[str] = None,
    precision: str = "auto",
    backbone_dtype: Optional[str] = None,
    max_pixels: int = 560 * 896,
    min_peak_probability: float = 0.75,
    enable_rolling_kv: bool = True,
    compile_backbone: bool = False,
    clip_frames: int = 1,
    clip_history_max_pixels: int = 0,
    enable_clip_kv_compression: bool = False,
    clip_kv_keep_ratio: float = 0.45,
    dry_run: bool = False,
) -> Any:
    """Loads single-pass FastVLAInferenceEngine and registers it with the server."""
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    if checkpoint_path:
        engine = FastVLAInferenceEngine.from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            precision=precision,
            backbone_dtype=backbone_dtype,
            dry_run=dry_run,
            max_pixels=int(max_pixels),
            min_peak_probability=float(min_peak_probability),
            enable_rolling_kv=bool(enable_rolling_kv),
            model_backend=model_backend,
            compile_backbone=bool(compile_backbone),
            clip_frames=int(clip_frames),
            clip_history_max_pixels=int(clip_history_max_pixels),
            enable_clip_kv_compression=bool(enable_clip_kv_compression),
            clip_kv_keep_ratio=float(clip_kv_keep_ratio),
        )
    else:
        engine = FastVLAInferenceEngine(
            device=device,
            precision=precision,
            backbone_dtype=backbone_dtype,
            dry_run=dry_run,
            max_pixels=int(max_pixels),
            min_peak_probability=float(min_peak_probability),
            enable_rolling_kv=bool(enable_rolling_kv),
            model_backend=model_backend,
            compile_backbone=bool(compile_backbone),
            clip_frames=int(clip_frames),
            clip_history_max_pixels=int(clip_history_max_pixels),
            enable_clip_kv_compression=bool(enable_clip_kv_compression),
            clip_kv_keep_ratio=float(clip_kv_keep_ratio),
        )
    set_fast_engine(engine)
    return engine


def _run_startup_initialization() -> None:
    """Initializes single-pass FastVLA engine when configured, or legacy model on VLA_AUTO_LOAD=1."""
    ckpt_env = (os.environ.get("AVCS_VLA_CHECKPOINT") or os.environ.get("VLA_CHECKPOINT_PATH") or "").strip()
    base_model_env = os.environ.get("AVCS_VLA_BASE_MODEL_ONLY", "0") == "1"
    if (ckpt_env or base_model_env) and _fast_engine is None:
        max_px = int(os.environ.get("VLA_MAX_PIXELS", str(560 * 896)))
        backend = os.environ.get("VLA_MODEL_BACKEND", "gui_actor_3b")
        dtype_env = os.environ.get("VLA_BACKBONE_DTYPE") or None
        device_env = os.environ.get("VLA_DEVICE") or None
        min_peak = float(os.environ.get("VLA_MIN_PEAK_PROB", "0.75"))
        compile_env = os.environ.get("VLA_COMPILE", "0") == "1"
        clip_frames_env = int(os.environ.get("AVCS_CLIP_FRAMES", "1"))
        clip_hist_px_env = int(os.environ.get("AVCS_CLIP_HISTORY_MAX_PIXELS", "0"))
        clip_kv_env = os.environ.get("AVCS_CLIP_KV_COMPRESSION", "0") == "1"
        clip_kv_ratio_env = float(os.environ.get("AVCS_CLIP_KV_KEEP_RATIO", "0.45"))
        logger.info(
            "[STARTUP] Loading single-pass FastVLAInferenceEngine (%s)...",
            ckpt_env or "base_model_only",
        )
        load_fast_vla_engine(
            checkpoint_path=ckpt_env or None,
            model_backend=backend,
            device=device_env,
            backbone_dtype=dtype_env,
            max_pixels=max_px,
            min_peak_probability=min_peak,
            compile_backbone=compile_env,
            clip_frames=clip_frames_env,
            clip_history_max_pixels=clip_hist_px_env,
            enable_clip_kv_compression=clip_kv_env,
            clip_kv_keep_ratio=clip_kv_ratio_env,
            dry_run=False,
        )
        return

    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    # Do not implicitly start the legacy autoregressive Qwen server on GPU.
    # The active single-policy VLA is loaded explicitly via AVCS_VLA_CHECKPOINT or load_fast_vla_engine().
    auto_load = os.environ.get("VLA_AUTO_LOAD", "0") == "1"
    if auto_load and has_cuda:
        logger.info("[STARTUP] GPU detected: Loading real Qwen/Qwen2.5-VL-3B-Instruct in pure FP16 (device_map={'': 0})...")
        load_vla_model(
            model_id=os.environ.get("VLA_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"),
            adapter_path=os.environ.get("VLA_ADAPTER_PATH", None),
            device="cuda",
            fp16=True,
        )


def load_vla_model(
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    adapter_path: Optional[str] = None,
    device: Optional[str] = None,
    fp16: bool = True,
) -> Tuple[Any, Any]:
    """Loads Qwen2.5-VL in pure FP16 on target device with SDPA attention."""
    global _model, _processor, _device
    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as e:
        logger.warning(f"PyTorch or Transformers not available for live model loading: {e}")
        return None, None

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    _device = device

    dtype = torch.float16 if (device == "cuda" and fp16) else torch.float32

    logger.info(f"Loading {model_id} on {_device} in {dtype} (Pure FP16 with device_map={{'': 0}})...")
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map={"": 0} if _device == "cuda" else None,
            attn_implementation="sdpa",
            local_files_only=True,
        )

        if adapter_path and os.path.exists(adapter_path):
            logger.info(f"Merging LoRA adapter from {adapter_path} into base model...")
            try:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True)
                model = model.merge_and_unload()
                logger.info("LoRA successfully merged and unloaded into pure FP16.")
            except Exception as exc:
                logger.error(f"Failed to merge LoRA adapter: {exc}")

        processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        model.eval()
        _model = model
        _processor = processor
        logger.info(f"Real vision-language model {model_id} successfully initialized on {_device}.")
        return _model, _processor
    except Exception as err:
        logger.warning(f"Live model loading skipped or failed: {err}")
        return None, None


def run_inference_with_prefill(
    image: Union[Image.Image, np.ndarray],
    instruction: str,
    canvas_w: int = 1280,
    canvas_h: int = 800,
    session_id: Optional[str] = None,
    motor_context: Optional[MotorContext] = None,
    clip_frame_seq: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Executes model inference using Assistant Prefill for zero syntax error and minimal latency."""
    global _custom_inference_handler, _model, _processor, _device, _cuda_graph_runner, _fast_engine

    t0 = time.perf_counter()
    action_type, prefill = get_assistant_prefill(instruction)

    # 1. Custom inference handler (e.g. registered mock or test handler)
    if _custom_inference_handler is not None:
        res = _custom_inference_handler(image, instruction, canvas_w, canvas_h)
        if "latency_ms" not in res:
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    # 2. Fast VLA Production Inference Engine (Sub-350ms path)
    if _fast_engine is not None:
        try:
            act_kwargs: Dict[str, Any] = {"session_id": session_id}
            if motor_context is not None:
                act_kwargs["motor_context"] = motor_context
            if clip_frame_seq is not None:
                act_kwargs["frame_seq"] = clip_frame_seq
            return _fast_engine.act(image, instruction, canvas_w, canvas_h, **act_kwargs)
        except Exception as exc:
            logger.warning(f"FastVLA engine execution error ({exc}); failing closed to WAIT.")
            latency_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
            return {
                "action": "wait",
                "coordinate": None,
                "authorized": False,
                "peak_probability": 0.0,
                "error": str(exc),
                "raw_response": '{"action": "wait", "coordinate": null}',
                "latency_ms": round(latency_ms, 2),
            }

    # 2. CUDA Graph / Static Tensor PureRGBVLAPolicy Runner (Sub-40ms Cloud GPU path)
    if _cuda_graph_runner is not None:
        try:
            import torch
            import torch.nn.functional as F
            # Prepare tensor
            if isinstance(image, np.ndarray):
                arr = image
            else:
                arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            # Expect (H, W, 3) uint8 -> (1, 3, H, W) float32 in [0, 1]
            img_t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            with _cuda_graph_lock:
                static_img = getattr(_cuda_graph_runner, "static_image", None)
                if isinstance(static_img, torch.Tensor):
                    if img_t.shape[-2:] != static_img.shape[-2:]:
                        img_t = F.interpolate(img_t, size=static_img.shape[-2:], mode="bilinear", align_corners=False)
                    img_t = img_t.to(device=static_img.device, dtype=static_img.dtype)
                if callable(_cuda_graph_runner):
                    out = _cuda_graph_runner(image=img_t, goals=[instruction])
                else:
                    out = _cuda_graph_runner.replay(image_tensor=img_t)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            # Extract predicted coordinates and action with NaN/Inf guard + edge clamp (C-015)
            coords_norm = out.subpixel_coords[0].detach().cpu().numpy()
            if not (math.isfinite(float(coords_norm[0])) and math.isfinite(float(coords_norm[1]))):
                return {
                    "action": "wait",
                    "coordinate": None,
                    "authorized": False,
                    "raw_response": '{"action": "wait", "coordinate": null}',
                    "latency_ms": round(latency_ms, 2),
                }
            nx_g = max(0.0, min(1.0, float(coords_norm[0])))
            ny_g = max(0.0, min(1.0, float(coords_norm[1])))
            pred_x = min(int(round(nx_g * canvas_w)), max(0, canvas_w - 1))
            pred_y = min(int(round(ny_g * canvas_h)), max(0, canvas_h - 1))
            pred_action = (
                out.action_name[0]
                if getattr(out, "action_name", None)
                else getattr(out, "action_type", action_type)
            )

            raw_response = f'{{"action": "{pred_action}", "coordinate": [{pred_x}, {pred_y}]}}'
            return {
                "action": pred_action,
                "coordinate": [pred_x, pred_y],
                "raw_response": raw_response,
                "latency_ms": round(latency_ms, 2),
            }
        except Exception as exc:
            logger.warning(f"CUDA Graph runner error ({exc}); falling back to standard inference.")

    # 3. Check loaded Qwen2.5-VL model with Assistant Prefill
    if _model is not None and _processor is not None:
        try:
            import torch
            pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image)
            prompt_text = (
                f"Instruction: {instruction}\n"
                f"Screen Resolution: {canvas_w}x{canvas_h}\n"
                f"Coordinate Space: absolute screen pixels [0 to {canvas_w}, 0 to {canvas_h}]\n"
                "Output the physical click coordinate:\n"
            )

            # Build ChatML with Assistant Prefill
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            base_prompt = _processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            # Inject Assistant Prefill
            full_prompt = base_prompt + f"<|im_start|>assistant\n{prefill}"

            try:
                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(messages)
            except Exception:
                image_inputs, video_inputs = [pil_img], None

            proc_kwargs = {
                "text": [full_prompt],
                "images": image_inputs,
                "padding": True,
                "return_tensors": "pt",
            }
            if video_inputs is not None:
                proc_kwargs["videos"] = video_inputs
            inputs = _processor(**proc_kwargs).to(_device)

            with torch.no_grad():
                generated_ids = _model.generate(
                    **inputs,
                    max_new_tokens=16,  # With prefill, only need coordinates ~5-8 tokens
                    do_sample=False,
                )

            # Slice only new tokens
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            continuation = _processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()

            raw_response = prefill + continuation
            latency_ms = (time.perf_counter() - t0) * 1000.0

            # Calculate smart_resize space for accurate coordinate mapping
            # Qwen2.5-VL image_grid_thw stores (T, H // 14, W // 14) unmerged patch grid dimensions
            from benchmarks.eval_qwen_showdown import parse_prediction, smart_resize

            resized_h, resized_w = smart_resize(pil_img.height, pil_img.width)
            if "image_grid_thw" in inputs:
                grid = inputs["image_grid_thw"]
                resized_h = int(grid[0, 1].item()) * 14
                resized_w = int(grid[0, 2].item()) * 14

            coord = parse_prediction(raw_response, canvas_w=resized_w, canvas_h=resized_h, raw_w=canvas_w, raw_h=canvas_h)
            return {
                "action": action_type,
                "coordinate": [coord[0], coord[1]] if coord else None,
                "raw_response": raw_response,
                "latency_ms": round(latency_ms, 2),
            }
        except Exception as exc:
            logger.error(f"Model generation error: {exc}")

    # 4. Fail closed to WAIT if no model weights or inference handler succeeded (C-022)
    latency_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
    return {
        "action": "wait",
        "coordinate": None,
        "authorized": False,
        "peak_probability": 0.0,
        "raw_response": '{"action": "wait", "coordinate": null}',
        "latency_ms": round(latency_ms, 2),
    }


class AsyncInferencePipeline:
    """Non-blocking inference pipeline with stale-frame coalescing for real-time WebSocket serving."""

    def __init__(self, executor: Optional[concurrent.futures.ThreadPoolExecutor] = None) -> None:
        self.executor = executor or _inference_executor
        self._lock = asyncio.Lock()
        self._pending_task: Optional[asyncio.Task] = None
        self._latest_payload: Optional[Tuple[Any, str, int, int, Optional[Union[int, str]], float]] = None

    async def execute_async(
        self,
        image: Union[Image.Image, np.ndarray],
        instruction: str,
        canvas_w: int,
        canvas_h: int,
        seq: Optional[Union[int, str]] = None,
        t_decode_ms: float = 0.0,
        session_id: Optional[str] = None,
        motor_context: Optional[MotorContext] = None,
        clip_frame_seq: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """Executes inference off the event loop, reporting granular latency telemetry."""
        loop = asyncio.get_running_loop()
        t_queue_start = time.perf_counter()

        # Run inference in worker thread pool without blocking asyncio loop.
        # Keep the 6-argument call unchanged when clip_frame_seq is unset so
        # legacy /act and /ws/act handlers taking positional *args stay intact.
        if clip_frame_seq is not None:
            result = await loop.run_in_executor(
                self.executor,
                run_inference_with_prefill,
                image,
                instruction,
                canvas_w,
                canvas_h,
                session_id,
                motor_context,
                clip_frame_seq,
            )
        else:
            result = await loop.run_in_executor(
                self.executor,
                run_inference_with_prefill,
                image,
                instruction,
                canvas_w,
                canvas_h,
                session_id,
                motor_context,
            )

        queue_ms = (time.perf_counter() - t_queue_start) * 1000.0 - result.get("latency_ms", 0.0)
        queue_ms = max(0.0, queue_ms)

        result["decode_ms"] = round(t_decode_ms, 2)
        result["queue_ms"] = round(queue_ms, 2)
        result["total_server_ms"] = round(t_decode_ms + result.get("latency_ms", 0.0) + queue_ms, 2)
        if seq is not None:
            result["seq"] = seq

        return result


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Health check endpoint exposing server capability and active runtime mode."""
    return {
        "status": "healthy",
        "engine": "AVCS Production VLA Server v2.0",
        "device": _device,
        "has_weights": (_model is not None) or bool(getattr(_fast_engine, "checkpoint_loaded", False)),
        "has_fast_engine": _fast_engine is not None,
        "checkpoint_loaded": bool(getattr(_fast_engine, "checkpoint_loaded", False)),
        "checkpoint_sha256": getattr(_fast_engine, "checkpoint_sha256", None),
        "dry_run": getattr(_fast_engine, "dry_run", None),
        "model_backend": getattr(_fast_engine, "model_backend", None),
        "max_pixels": getattr(_fast_engine, "max_pixels", None),
        "auth_enabled": get_api_key() is not None,
        "has_cuda_graph": _cuda_graph_runner is not None,
        "has_custom_handler": _custom_inference_handler is not None,
    }


_MAX_BASE64_IMAGE_BYTES = 32 * 1024 * 1024


def _decode_base64_image(b64_str: str) -> bytes:
    max_b64_chars = ((_MAX_BASE64_IMAGE_BYTES + 2) // 3) * 4 + 1024
    if len(b64_str) > max_b64_chars:
        raise ValueError(f"base64 payload exceeds maximum allowed size ({_MAX_BASE64_IMAGE_BYTES} bytes)")
    raw = base64.b64decode(b64_str, validate=True)
    if len(raw) > _MAX_BASE64_IMAGE_BYTES:
        raise ValueError(f"decoded image exceeds maximum allowed size ({_MAX_BASE64_IMAGE_BYTES} bytes)")
    return raw


def _parse_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be a positive integer")
    if val <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return val


def _parse_stream_config(
    obj: Dict[str, Any],
    cur_inst: str,
    cur_w: int,
    cur_h: int,
) -> Tuple[str, int, int]:
    """Atomically parse optional instruction/width/height updates from a WS message."""
    new_inst = str(obj["instruction"]) if obj.get("instruction") is not None else cur_inst
    new_w = _parse_positive_int(obj["width"], "width") if obj.get("width") is not None else cur_w
    new_h = _parse_positive_int(obj["height"], "height") if obj.get("height") is not None else cur_h
    return new_inst, new_w, new_h


@app.post("/act", response_model=ActResponse)
async def http_act(req: ActRequest, request: Request) -> ActResponse:
    """HTTP POST /act endpoint for single-turn actuation."""
    if not _verify_api_key(request.headers):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid VLA API key",
        )
    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()
    try:
        raw_bytes = _decode_base64_image(req.image_base64)
        t_dec_0 = time.perf_counter()
        image = await loop.run_in_executor(_inference_executor, decode_turbo_jpeg, raw_bytes)
        decode_ms = (time.perf_counter() - t_dec_0) * 1000.0
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 JPEG payload: {exc}",
        ) from exc

    t_inf_0 = time.perf_counter()
    res = await loop.run_in_executor(
        _inference_executor,
        run_inference_with_prefill,
        image,
        req.instruction,
        req.width,
        req.height,
        req.session_id,
    )
    inference_ms = res.get("latency_ms", 0.0)
    queue_ms = max(0.0, (time.perf_counter() - t_inf_0) * 1000.0 - inference_ms)
    total_ms = (time.perf_counter() - t0) * 1000.0

    return ActResponse(
        action=res.get("action", "wait"),
        coordinate=res.get("coordinate"),
        start_coordinate=res.get("start_coordinate"),
        end_coordinate=res.get("end_coordinate"),
        normalized_xy=res.get("normalized_xy"),
        keys=res.get("keys"),
        text_payload=res.get("text_payload", res.get("type_text_payload", res.get("text"))),
        scroll_delta=res.get("scroll_delta"),
        peak_probability=res.get("peak_probability"),
        authorized=res.get("authorized"),
        coord_strategy=res.get("coord_strategy"),
        checkpoint_loaded=res.get("checkpoint_loaded"),
        checkpoint_sha256=res.get("checkpoint_sha256"),
        error=res.get("error"),
        raw_response=res.get("raw_response", ""),
        latency_ms=inference_ms,
        decode_ms=round(decode_ms, 2),
        queue_ms=round(queue_ms, 2),
        total_server_ms=round(total_ms, 2),
        seq=req.seq,
    )


@app.websocket("/ws/act")
async def websocket_act(
    websocket: WebSocket,
    instruction: str = Query("Perform a left click on the primary target"),
    width: int = Query(1280, gt=0),
    height: int = Query(800, gt=0),
    api_key: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
):
    """Persistent WebSocket streaming endpoint accepting zero-copy binary Turbo JPEG frames."""
    if not _verify_api_key(websocket.headers, query_token=api_key):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized")
        return
    await websocket.accept()
    session_instruction = instruction
    session_width = width
    session_height = height
    ws_session_id = session_id or f"ws_{id(websocket)}"

    loop = asyncio.get_running_loop()
    pipeline = AsyncInferencePipeline(_inference_executor)
    logger.info(f"WebSocket client connected for /ws/act: {session_instruction} ({session_width}x{session_height})")

    latest_event = asyncio.Event()
    latest_item: Optional[
        Tuple[Union[memoryview, str], str, int, int, Optional[Union[int, str]], float, str, Optional[MotorContext]]
    ] = None
    frames_coalesced = 0
    closed = False
    send_lock = asyncio.Lock()

    async def _send_json_safe(payload: Dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    async def _inference_worker() -> None:
        nonlocal latest_item, frames_coalesced
        pending_action: Optional[Tuple[str, int]] = None
        skipped_during_action = 0

        def decode_payload(payload: Union[memoryview, str]) -> Any:
            frame = _decode_base64_image(payload) if isinstance(payload, str) else payload.tobytes()
            return decode_turbo_jpeg(frame)

        while True:
            await latest_event.wait()
            latest_event.clear()
            item = latest_item
            latest_item = None
            if item is None:
                if closed:
                    break
                continue
            encoded, inst, cw, ch, seq, received_at, item_sess_id, motor_context = item
            resolved = motor_context.resolved_seq if motor_context is not None else None
            if pending_action is not None:
                expected_session, expected_seq = pending_action
                if item_sess_id != expected_session or resolved is None or resolved > expected_seq:
                    await _send_json_safe({"error": "Invalid action resolution for this stream",
                                           "action": "wait", "authorized": False, "seq": seq})
                    continue
                if resolved < expected_seq:
                    # Video continues to arrive during local actuation. These
                    # frames would pollute temporal memory and occupy the GPU
                    # just when the first post-action observation arrives.
                    skipped_during_action += 1
                    continue
                pending_action = None
            dropped_frames, frames_coalesced = frames_coalesced, 0
            decode_start = time.perf_counter()
            pending_ms = (decode_start - received_at) * 1000.0
            try:
                img = await loop.run_in_executor(_inference_executor, decode_payload, encoded)
            except Exception as exc:
                label = "base64 JPEG payload" if isinstance(encoded, str) else "binary JPEG frame"
                await _send_json_safe({
                    "error": f"Failed to decode {label}: {exc}",
                    "action": "wait",
                    "coordinate": None,
                    "authorized": False,
                    "latency_ms": 0.0,
                    "total_server_ms": 0.0,
                    "seq": seq,
                })
                continue
            dec_ms = (time.perf_counter() - decode_start) * 1000.0
            try:
                res = await pipeline.execute_async(
                    image=img,
                    instruction=inst,
                    canvas_w=cw,
                    canvas_h=ch,
                    seq=seq,
                    t_decode_ms=dec_ms,
                    session_id=item_sess_id,
                    motor_context=motor_context,
                )
                if motor_context is not None:
                    res["motor_context_seq"] = motor_context.seq
                if resolved is not None:
                    res["resolved_seq"] = resolved
                    if res.get("action") != "wait" and not res.get("error"):
                        pending_action = (item_sess_id, seq)
                        res["resolve_before_next"] = True
                    res["stream_skipped_during_action"] = skipped_during_action
                    skipped_during_action = 0
                res["stream_pending_ms"] = round(pending_ms, 2)
                res["stream_frames_coalesced"] = dropped_frames
                res["total_server_ms"] = round(res["total_server_ms"] + pending_ms, 2)
                await _send_json_safe(res)
            except WebSocketDisconnect:
                break
            except Exception as exc:
                logger.error(f"WebSocket worker error: {exc}")
                try:
                    await _send_json_safe({
                        "error": f"Inference failed: {exc}",
                        "action": "wait",
                        "coordinate": None,
                        "authorized": False,
                        "latency_ms": 0.0,
                        "total_server_ms": 0.0,
                        "seq": seq,
                    })
                except Exception:
                    break
            if closed and latest_item is None:
                break

    worker_task = asyncio.create_task(_inference_worker())

    try:
        while True:
            message = await websocket.receive()
            received_at = time.perf_counter()
            if message.get("type") == "websocket.disconnect":
                break

            # --------------------------------------------------------------- #
            # Fast Path: Zero-Copy Binary Turbo JPEG Framing
            # --------------------------------------------------------------- #
            if "bytes" in message and message["bytes"]:
                raw_data: bytes = message["bytes"]
                req_seq: Optional[Union[int, str]] = None
                req_sess_id = ws_session_id
                motor_context = None

                # Zero-copy memoryview wrapper
                mv = memoryview(raw_data)
                frame_bytes = mv
                header_error: Optional[str] = None

                # Check if binary message has a prefixed 4-byte JSON header
                # Packet Format: [4 bytes header_len: uint32 BE] [JSON string] [JPEG binary]
                if len(mv) > 4:
                    # Check first 2 bytes: if JPEG SOI magic \xff\xd8, treat as pure raw frame
                    if mv[0] != 0xFF or mv[1] != 0xD8:
                        header_len = int.from_bytes(mv[:4], byteorder="big")
                        if 0 < header_len < len(mv) - 4:
                            try:
                                header_json = json.loads(mv[4 : 4 + header_len].tobytes().decode("utf-8"))
                                if not isinstance(header_json, dict):
                                    raise ValueError("Header JSON must be an object")
                                req_seq = header_json.get("seq")
                                motor_context = MotorContext.from_frame(header_json)
                                new_inst, new_w, new_h = _parse_stream_config(
                                    header_json, session_instruction, session_width, session_height
                                )
                                next_sess_id = str(header_json["session_id"]) if header_json.get("session_id") else ws_session_id
                                frame_bytes = mv[4 + header_len :]
                                session_instruction = new_inst
                                session_width = new_w
                                session_height = new_h
                                req_sess_id = next_sess_id
                            except Exception as exc:
                                header_error = f"Invalid binary frame header: {exc}"
                        else:
                            header_error = "Invalid binary frame header length"

                if header_error is not None:
                    await _send_json_safe({
                        "error": header_error,
                        "action": "wait",
                        "coordinate": None,
                        "authorized": False,
                        "latency_ms": 0.0,
                        "total_server_ms": 0.0,
                        "seq": req_seq,
                    })
                    continue

                if latest_item is not None:
                    frames_coalesced += 1
                latest_item = (
                    frame_bytes, session_instruction, session_width, session_height, req_seq, received_at, req_sess_id,
                    motor_context,
                )
                latest_event.set()

            # --------------------------------------------------------------- #
            # Backward Compatibility Path: JSON Text Messages
            # --------------------------------------------------------------- #
            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    if not isinstance(payload, dict):
                        raise ValueError("Payload must be a JSON object")
                except Exception as exc:
                    await _send_json_safe({"error": f"Invalid JSON text message: {exc}"})
                    continue

                # Session configuration update message
                if payload.get("type") == "config":
                    try:
                        session_instruction, session_width, session_height = _parse_stream_config(
                            payload, session_instruction, session_width, session_height
                        )
                    except ValueError as exc:
                        await _send_json_safe({
                            "error": f"Invalid config message: {exc}",
                            "action": "wait",
                            "authorized": False,
                        })
                        continue
                    await _send_json_safe({"status": "configured", "instruction": session_instruction})
                    continue

                try:
                    req_instruction, req_w, req_h = _parse_stream_config(
                        payload, session_instruction, session_width, session_height
                    )
                except ValueError as exc:
                    await _send_json_safe({
                        "error": str(exc),
                        "action": "wait",
                        "coordinate": None,
                        "authorized": False,
                        "latency_ms": 0.0,
                        "total_server_ms": 0.0,
                        "seq": payload.get("seq"),
                    })
                    continue
                req_seq = payload.get("seq")
                try:
                    motor_context = MotorContext.from_frame(payload)
                except (KeyError, ValueError) as exc:
                    await _send_json_safe({"error": str(exc), "action": "wait", "authorized": False, "seq": req_seq})
                    continue
                req_sess_id = str(payload.get("session_id") or ws_session_id)
                b64_str = payload.get("image_base64", "")
                if not isinstance(b64_str, str):
                    await _send_json_safe({
                        "error": "Invalid base64 JPEG payload: expected a string",
                        "action": "wait",
                        "coordinate": None,
                        "authorized": False,
                        "latency_ms": 0.0,
                        "total_server_ms": 0.0,
                        "seq": req_seq,
                    })
                    continue

                if latest_item is not None:
                    frames_coalesced += 1
                latest_item = (b64_str, req_instruction, req_w, req_h, req_seq, received_at, req_sess_id, motor_context)
                latest_event.set()

    except (WebSocketDisconnect, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and "disconnect" not in str(exc).lower():
            logger.error(f"WebSocket server error: {exc}")
        else:
            logger.info("WebSocket client disconnected from /ws/act.")
    except Exception as exc:
        logger.error(f"WebSocket server error: {exc}")
    finally:
        closed = True
        latest_item = None
        latest_event.set()
        try:
            await worker_task
        except Exception:
            pass


@app.websocket("/ws/stream")
async def websocket_h264_stream(
    websocket: WebSocket,
    instruction: str = Query("Perform a left click on the primary target"),
    width: int = Query(1280, gt=0),
    height: int = Query(800, gt=0),
    api_key: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
):
    """Persistent continuous H.264 Annex-B video stream endpoint (decoupled decode vs inference).

    Every P-frame is decoded strictly in arrival order on a dedicated 1-worker thread so
    the H.264 reference buffer never corrupts; only the *decoded* RGB frames coalesce for
    the GPU inference worker. On missing sequence numbers or missing IDR sync, the server
    immediately emits ``{"type": "pli", ...}`` to trigger an on-demand IDR keyframe.
    """
    if not _verify_api_key(websocket.headers, query_token=api_key):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized")
        return

    from concurrent.futures import ThreadPoolExecutor
    from avcs.runtime.video_stream import H264StreamDecoder, unpack_h264_packet

    await websocket.accept()
    session_instruction = instruction
    session_width = width
    session_height = height
    ws_session_id = session_id or f"ws_h264_{id(websocket)}"

    loop = asyncio.get_running_loop()
    pipeline = AsyncInferencePipeline(_inference_executor)
    decode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avcs-h264-dec")
    try:
        decoder = H264StreamDecoder()
    except ImportError as exc:
        decode_executor.shutdown(wait=False)
        await websocket.send_json({"error": str(exc), "action": "wait", "authorized": False})
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason="PyAV unavailable")
        return

    latest_event = asyncio.Event()
    latest_item: Optional[
        Tuple[
            Any,
            str,
            int,
            int,
            Optional[Union[int, str]],
            float,
            str,
            Optional[MotorContext],
            float,
            bool,
            int,
            Optional[Union[int, str]],
        ]
    ] = None
    frames_coalesced = 0
    closed = False
    cancel_through_seq = 0
    send_lock = asyncio.Lock()

    async def _send_json_safe(payload: Dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    async def _inference_worker() -> None:
        nonlocal latest_item, frames_coalesced, cancel_through_seq
        pending_action: Optional[Tuple[str, int]] = None
        skipped_during_action = 0
        while True:
            await latest_event.wait()
            latest_event.clear()
            item = latest_item
            latest_item = None
            if item is None:
                if closed:
                    break
                continue
            rgb_arr, inst, cw, ch, seq, received_at, item_sess_id, motor_ctx, dec_ms, is_key, h264_len, wire_seq = item
            if isinstance(seq, int) and not isinstance(seq, bool) and seq <= cancel_through_seq:
                await _send_json_safe({
                    "action": "wait",
                    "coordinate": None,
                    "authorized": False,
                    "cancelled": True,
                    "cancel_through_seq": cancel_through_seq,
                    "seq": seq,
                    "stream_codec": "h264",
                })
                continue
            resolved = motor_ctx.resolved_seq if motor_ctx is not None else None
            if pending_action is not None:
                expected_session, expected_seq = pending_action
                if expected_seq <= cancel_through_seq:
                    pending_action = None
                elif item_sess_id != expected_session or resolved is None or resolved > expected_seq:
                    await _send_json_safe({
                        "error": "Invalid action resolution for this stream",
                        "action": "wait",
                        "authorized": False,
                        "seq": seq,
                        "stream_codec": "h264",
                    })
                    continue
                elif resolved < expected_seq:
                    skipped_during_action += 1
                    continue
                else:
                    pending_action = None
            dropped, frames_coalesced = frames_coalesced, 0
            pending_ms = (time.perf_counter() - received_at) * 1000.0
            try:
                img = Image.fromarray(rgb_arr, mode="RGB")
                res = await pipeline.execute_async(
                    image=img,
                    instruction=inst,
                    canvas_w=cw,
                    canvas_h=ch,
                    seq=seq,
                    t_decode_ms=dec_ms,
                    session_id=item_sess_id,
                    motor_context=motor_ctx,
                    clip_frame_seq=wire_seq,
                )
                if isinstance(seq, int) and not isinstance(seq, bool) and seq <= cancel_through_seq:
                    await _send_json_safe({
                        "action": "wait",
                        "coordinate": None,
                        "authorized": False,
                        "cancelled": True,
                        "cancel_through_seq": cancel_through_seq,
                        "seq": seq,
                        "stream_codec": "h264",
                    })
                    continue
                if motor_ctx is not None:
                    res["motor_context_seq"] = motor_ctx.seq
                if resolved is not None:
                    res["resolved_seq"] = resolved
                    if res.get("action") != "wait" and not res.get("error"):
                        pending_action = (item_sess_id, seq)
                        res["resolve_before_next"] = True
                    res["stream_skipped_during_action"] = skipped_during_action
                    skipped_during_action = 0
                res["stream_codec"] = "h264"
                res["is_keyframe"] = bool(is_key)
                res["h264_bytes"] = int(h264_len)
                res["h264_decode_ms"] = round(dec_ms, 2)
                res["stream_pending_ms"] = round(pending_ms, 2)
                res["stream_frames_coalesced"] = dropped
                res["total_server_ms"] = round(res["total_server_ms"] + pending_ms, 2)
                await _send_json_safe(res)
            except WebSocketDisconnect:
                break
            except Exception as exc:
                logger.error(f"H.264 stream worker error: {exc}")
                try:
                    await _send_json_safe({
                        "error": f"Inference failed: {exc}",
                        "action": "wait",
                        "coordinate": None,
                        "authorized": False,
                        "seq": seq,
                        "stream_codec": "h264",
                    })
                except Exception:
                    break
            if closed and latest_item is None:
                break

    worker_task = asyncio.create_task(_inference_worker())

    try:
        while True:
            message = await websocket.receive()
            received_at = time.perf_counter()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"]:
                try:
                    header, nal_bytes = unpack_h264_packet(message["bytes"])
                    req_seq = header.get("seq")
                    wire_seq = header.get("h264_seq", req_seq)
                    motor_ctx = MotorContext.from_frame(header)
                    new_inst, new_w, new_h = _parse_stream_config(
                        header, session_instruction, session_width, session_height
                    )
                    req_sess_id = str(header.get("session_id") or ws_session_id)
                    orig_w = _parse_positive_int(header["orig_w"], "orig_w") if header.get("orig_w") is not None else new_w
                    orig_h = _parse_positive_int(header["orig_h"], "orig_h") if header.get("orig_h") is not None else new_h
                    orig_wh = (orig_w, orig_h)
                    session_instruction = new_inst
                    session_width = new_w
                    session_height = new_h
                    is_key = bool(header.get("is_keyframe", False))
                except Exception as exc:
                    await _send_json_safe({
                        "error": f"Invalid H.264 packet header: {exc}",
                        "action": "wait",
                        "authorized": False,
                        "stream_codec": "h264",
                    })
                    continue

                t_dec0 = time.perf_counter()
                rgb_arr, needs_keyframe = await loop.run_in_executor(
                    decode_executor,
                    lambda b=nal_bytes, s=wire_seq, wh=orig_wh: decoder.decode_access_unit(b, seq=s, orig_wh=wh),
                )
                dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                if needs_keyframe or rgb_arr is None:
                    await _send_json_safe({
                        "type": "pli",
                        "reason": "keyframe_required_for_h264_sync",
                        "action": "wait",
                        "authorized": False,
                        "seq": req_seq,
                        "stream_codec": "h264",
                        "pli_requests": decoder.pli_requests,
                    })
                    continue

                engine = _fast_engine
                if engine is not None and getattr(engine, "clip_frames", 1) > 1:
                    try:
                        await loop.run_in_executor(
                            decode_executor,
                            lambda eng=engine, sid=req_sess_id, arr=rgb_arr, ws=wire_seq: eng.push_clip_frame(
                                sid, arr, frame_seq=ws
                            ),
                        )
                    except Exception as exc:
                        await _send_json_safe({
                            "error": f"Failed to buffer clip frame: {exc}",
                            "action": "wait",
                            "authorized": False,
                            "seq": req_seq,
                            "stream_codec": "h264",
                        })
                        continue
                if latest_item is not None:
                    frames_coalesced += 1
                latest_item = (
                    rgb_arr,
                    session_instruction,
                    session_width,
                    session_height,
                    req_seq,
                    received_at,
                    req_sess_id,
                    motor_ctx,
                    dec_ms,
                    is_key,
                    len(nal_bytes),
                    wire_seq,
                )
                latest_event.set()
            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                    if not isinstance(payload, dict):
                        raise ValueError("JSON control message must be an object")
                    if payload.get("type") == "config":
                        session_instruction, session_width, session_height = _parse_stream_config(
                            payload, session_instruction, session_width, session_height
                        )
                        await _send_json_safe({"status": "configured", "stream_codec": "h264"})
                    elif payload.get("type") == "cancel":
                        raw_through = payload.get("through_seq", payload.get("seq"))
                        if isinstance(raw_through, bool) or not isinstance(raw_through, int) or raw_through < 0:
                            raise ValueError("through_seq must be a non-negative integer")
                        cancel_through_seq = max(cancel_through_seq, raw_through)
                        if latest_item is not None:
                            queued_seq = latest_item[4]
                            if isinstance(queued_seq, int) and not isinstance(queued_seq, bool) and queued_seq <= cancel_through_seq:
                                latest_item = None
                        await _send_json_safe({
                            "type": "cancelled",
                            "through_seq": cancel_through_seq,
                            "stream_codec": "h264",
                        })
                except Exception as exc:
                    await _send_json_safe({
                        "error": f"Invalid JSON control message: {exc}",
                        "action": "wait",
                        "authorized": False,
                        "stream_codec": "h264",
                    })
                    continue
    except (WebSocketDisconnect, RuntimeError):
        logger.info("WebSocket client disconnected from /ws/stream.")
    except Exception as exc:
        logger.error(f"H.264 WebSocket server error: {exc}")
    finally:
        closed = True
        latest_item = None
        latest_event.set()
        try:
            await worker_task
        except Exception:
            pass
        decode_executor.shutdown(wait=True)
        decoder.close()


def cli_main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for launching the Option A Cloud/Local GPU VLA server."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="AVCS Production VLA Inference Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=str, default=os.environ.get("AVCS_VLA_CHECKPOINT", ""))
    parser.add_argument("--model-backend", type=str, default="gui_actor_3b")
    parser.add_argument("--backbone-dtype", type=str, default="auto", choices=["auto", "fp16", "bf16"])
    parser.add_argument("--max-pixels", type=int, default=560 * 896)
    parser.add_argument("--min-peak-prob", type=float, default=0.75)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--compile", action="store_true", help="Attempt torch.compile on backbone")
    parser.add_argument(
        "--clip-frames",
        type=int,
        default=int(os.environ.get("AVCS_CLIP_FRAMES", "1")),
        help="Multi-frame clip window size for forward_clip() (1 keeps single-frame default)",
    )
    parser.add_argument(
        "--clip-history-max-pixels",
        type=int,
        default=int(os.environ.get("AVCS_CLIP_HISTORY_MAX_PIXELS", "0")),
        help="Optional pixel cap for historical frames only (0 preserves full max_pixels)",
    )
    parser.add_argument(
        "--clip-kv-compression",
        action="store_true",
        default=os.environ.get("AVCS_CLIP_KV_COMPRESSION", "0") == "1",
        help="Enable eval-only GUI-KV compression on multi-frame clips (latest frame protected)",
    )
    parser.add_argument(
        "--clip-kv-keep-ratio",
        type=float,
        default=float(os.environ.get("AVCS_CLIP_KV_KEEP_RATIO", "0.45")),
        help="Historical-frame KV retention ratio when --clip-kv-compression is enabled",
    )
    parser.add_argument(
        "--base-model-only",
        action="store_true",
        help="Load untouched microsoft/GUI-Actor-3B-Qwen2.5-VL without a custom .pt checkpoint",
    )
    parser.add_argument("--dry-run", action="store_true", help="Boot dry single-pass engine without 3B weights")
    parser.add_argument("--api-key", type=str, default=None, help="Require API key on /act, /ws/act, and /ws/stream")
    parser.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Allow non-loopback bind without an API key (use only inside isolated VPCs)",
    )
    args = parser.parse_args(argv)

    if args.api_key:
        set_api_key(args.api_key)

    if not _is_loopback_host(args.host) and get_api_key() is None and not args.allow_unauthenticated:
        raise SystemExit(
            f"Refusing to bind non-loopback host '{args.host}' without an API key. "
            "Pass --api-key (or set AVCS_VLA_API_KEY) or explicitly pass --allow-unauthenticated."
        )

    if args.checkpoint or args.base_model_only or args.dry_run:
        load_fast_vla_engine(
            checkpoint_path=args.checkpoint or None,
            model_backend=args.model_backend,
            device=args.device,
            backbone_dtype=args.backbone_dtype,
            max_pixels=args.max_pixels,
            min_peak_probability=args.min_peak_prob,
            compile_backbone=bool(args.compile),
            clip_frames=int(args.clip_frames),
            clip_history_max_pixels=int(args.clip_history_max_pixels),
            enable_clip_kv_compression=bool(args.clip_kv_compression),
            clip_kv_keep_ratio=float(args.clip_kv_keep_ratio),
            dry_run=args.dry_run,
        )

    uvicorn.run(app, host=args.host, port=int(args.port), reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
