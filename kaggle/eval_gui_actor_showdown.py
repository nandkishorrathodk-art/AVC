"""Evaluation Script: Fine-Tuned Qwen2.5-VL-3B + GUIActorPatchPointer on showdown-clicks-dev.

Evaluates the non-autoregressive single-pass GUIActorPatchPointer adapter head attached to
the frozen Qwen2.5-VL-3B backbone on the held-out General Agents Showdown-Clicks benchmark.

Primary Gate Metric: Strict inside-bounding-box (0.0px tolerance) >= 65.0%.
Secondary Diagnostic: hit_at_15px (Euclidean edge distance <= 15px).
Latency Metric: Single forward pass time in milliseconds (target: < 50ms).
"""
from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import io
import json
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
import torch.nn.functional as F
from PIL import Image

# Ensure current directory and repository root are prioritized on sys.path
current_dir = os.path.abspath(os.path.dirname(__file__))
repo_root = os.path.abspath(os.path.join(current_dir, ".."))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

try:
    from train_vla_gui_actor import QwenGUIActorModel
except ImportError:
    import importlib.util
    train_script = os.path.join(current_dir, "train_vla_gui_actor.py")
    spec = importlib.util.spec_from_file_location("train_vla_gui_actor", train_script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_vla_gui_actor"] = mod
    spec.loader.exec_module(mod)
    QwenGUIActorModel = mod.QwenGUIActorModel

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [STEP-6.2-EVAL] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval.gui_actor")


def _gate_eligible(evaluation_role: str, coverage_complete: bool) -> bool:
    """Only a full-coverage locked test set can produce a confirmatory gate pass."""
    return evaluation_role == "locked_test" and coverage_complete


def _primary_pointer_metric(
    strategy: str, *, subpixel: float, sharpened: float, soft: float
) -> Tuple[str, float]:
    """Return the predeclared primary metric; never select it from benchmark results."""
    metrics = {
        "subpixel_argmax": subpixel,
        "sharpened_centroid": sharpened,
        "soft_centroid": soft,
    }
    if strategy not in metrics:
        raise ValueError(f"Unsupported primary pointer strategy: {strategy}")
    return strategy, float(metrics[strategy])


def _nearest_rank_percentile(values: List[float], percentile: float) -> float:
    """Return a deterministic nearest-rank percentile (1-based rank)."""
    if not values:
        return 0.0
    if not 0.0 < percentile <= 1.0:
        raise ValueError("percentile must be in (0, 1]")
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) or value < 0 for value in ordered):
        raise ValueError("latencies must be finite and non-negative")
    return ordered[math.ceil(percentile * len(ordered)) - 1]

HF_RAW_BASE = "https://huggingface.co/datasets/generalagents/showdown-clicks/resolve/main/showdown-clicks-dev"
CSV_URL = f"{HF_RAW_BASE}/data.csv"
PRIMARY_POINTER_STRATEGY = "subpixel_argmax"


def wilson_interval(successes: int, total: int, z: float = 1.95996) -> Tuple[float, float]:
    """Calculates Wilson score 95% confidence interval for binomial proportions."""
    if total <= 0:
        return 0.0, 0.0
    p_hat = successes / total
    denom = 1.0 + (z**2) / total
    center = p_hat + (z**2) / (2.0 * total)
    spread = z * math.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * total)) / total)
    lower = max(0.0, (center - spread) / denom)
    upper = min(1.0, (center + spread) / denom)
    return round(lower * 100.0, 2), round(upper * 100.0, 2)


def bootstrap_interval(
    outcomes: List[bool], *, resamples: int = 5000, seed: int = 7
) -> Tuple[float, float]:
    """Percentile bootstrap 95% CI for a per-sample binary hit metric."""
    if not outcomes:
        return 0.0, 0.0
    import numpy as np

    values = np.asarray(outcomes, dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=np.float64)
    batch_size = 256
    for start in range(0, resamples, batch_size):
        size = min(batch_size, resamples - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        estimates[start : start + size] = values[indices].mean(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return round(float(low) * 100.0, 2), round(float(high) * 100.0, 2)


def _restore_custom_checkpoint(model: Any, checkpoint_path: Path) -> Dict[str, Any]:
    """Restore a custom AVCS checkpoint or fail on missing trainable weights."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Custom AVCS checkpoint not found: {checkpoint_path}")
    checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Custom AVCS checkpoint payload must be a dictionary")
    lora_cfg = payload.get("lora_config")
    if isinstance(lora_cfg, dict) and lora_cfg.get("lora_layers", 0) > 0 and not getattr(model, "dry_run", False):
        if getattr(model, "lora_config", None) is None:
            model.enable_lora(**lora_cfg)
    state_dict = payload.get("model_state_dict", payload)
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Custom AVCS checkpoint has no non-empty model_state_dict")
    cleaned = {key.removeprefix("module."): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    trainable_keys = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing_trainable = sorted(trainable_keys.intersection(missing))
    if unexpected:
        raise RuntimeError(f"Custom AVCS checkpoint has unexpected tensors: {unexpected[:12]}")
    if missing_trainable:
        raise RuntimeError(f"Custom AVCS checkpoint omitted trainable tensors: {missing_trainable[:12]}")
    model_state = model.state_dict()
    loaded_tensors = sum(
        key in model_state
        and torch.is_tensor(value)
        and tuple(value.shape) == tuple(model_state[key].shape)
        for key, value in cleaned.items()
    )
    if loaded_tensors == 0 or not trainable_keys.intersection(cleaned):
        raise RuntimeError("Custom AVCS checkpoint restored no trainable model tensors")
    return {
        "sha256": checkpoint_sha256,
        "loaded_tensors": int(loaded_tensors),
        "missing_trainable": missing_trainable,
        "unexpected": list(unexpected),
    }


def compute_edge_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Computes Euclidean distance from a predicted point to the nearest bounding box edge.

    Returns 0.0 if the point is strictly inside the box.
    """
    bx1, bx2 = min(x1, x2), max(x1, x2)
    by1, by2 = min(y1, y2), max(y1, y2)
    dx = max(0.0, max(bx1 - px, px - bx2))
    dy = max(0.0, max(by1 - py, py - by2))
    return math.hypot(dx, dy)


def _set_model_max_pixels(model: Any, max_pixels: int) -> Tuple[Optional[int], Any, Any]:
    """Temporarily sets `max_pixels` on single-pass model/processor and returns previous values."""
    prev_model_px = getattr(model, "max_pixels", None)
    proc = getattr(model, "processor", None)
    ip = getattr(proc, "image_processor", None) if proc is not None else None
    prev_ip_max = getattr(ip, "max_pixels", None) if ip is not None else None
    prev_ip_size = dict(ip.size) if (ip is not None and isinstance(getattr(ip, "size", None), dict)) else None
    if max_pixels > 0:
        if hasattr(model, "max_pixels"):
            model.max_pixels = int(max_pixels)
        if ip is not None:
            min_px = min(256 * 28 * 28, int(max_pixels))
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = min_px
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = int(max_pixels)
            if isinstance(getattr(ip, "size", None), dict):
                ip.size["shortest_edge"] = min_px
                ip.size["longest_edge"] = int(max_pixels)
    return prev_model_px, prev_ip_max, prev_ip_size


def _checkpoint_model_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Recreate the recorded Step 4 topology before loading its checkpoint tensors."""
    if payload.get("model_backend") != "gui_actor_3b":
        raise ValueError("Checkpoint is not a GUI-Actor-3B AVCS training checkpoint")
    lora = payload.get("lora_config") or {}
    if not isinstance(lora, dict):
        raise ValueError("Checkpoint lora_config must be a mapping")
    kwargs: Dict[str, Any] = {
        "lora_layers": int(lora.get("lora_layers", 0)),
        "lora_r": int(lora.get("r", 16)),
        "lora_alpha": float(lora.get("lora_alpha", 32.0)),
        "lora_dropout": float(lora.get("lora_dropout", 0.05)),
        "train_pointer_head": not bool(payload.get("pointer_frozen", True)),
        "enable_rolling_kv": bool(payload.get("rolling_kv_enabled", False)),
        "enable_flow_drag": bool(payload.get("flow_drag_trained", False)),
        "enable_action_context_fusion": bool(payload.get("action_context_fusion_enabled", False)),
        "memory_recency_decay": float(payload.get("memory_recency_decay", 1.0)),
        "temporal_residual_decay": float(payload.get("temporal_residual_decay", 1.0)),
        "detach_action_from_backbone": bool(payload.get("detach_action_from_backbone", True)),
        # Token pruning is intentionally disabled until trained weights exist.
        "enable_token_pruning": False,
        "train_token_pruner": False,
    }
    state = payload.get("model_state_dict")
    if isinstance(state, dict):
        qp = state.get("query_proj.0.weight")
        if qp is None:
            qp = state.get("query_proj.weight")
        if hasattr(qp, "ndim") and qp.ndim == 2:
            kwargs["query_dim"] = int(qp.shape[0])
            kwargs["backbone_hidden_dim"] = int(qp.shape[1])
        pp = state.get("patch_proj.0.weight")
        if pp is None:
            pp = state.get("patch_proj.weight")
        if hasattr(pp, "ndim") and pp.ndim == 2:
            kwargs["backbone_hidden_dim"] = int(pp.shape[1])
    return kwargs


def _ensure_writable_cache_dir(cache_dir: str) -> Path:
    """Create cache_dir or fall back to a writable directory when CWD is read-only."""
    cache_path = Path(cache_dir)
    try:
        cache_path.mkdir(parents=True, exist_ok=True)
        return cache_path
    except OSError as exc:
        if cache_path.is_absolute() or exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
            raise
    for candidate in (Path("/kaggle/working/data_showdown_clicks_dev"), Path(tempfile.gettempdir()) / "data_showdown_clicks_dev"):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            print(f"[BENCHMARK] Cache path {cache_dir!r} is read-only; redirected to {candidate}.")
            return candidate
        except OSError:
            continue
    return cache_path


def run_evaluation(
    checkpoint_path: str = "runs/checkpoints/gui_actor_step6_2_epoch_3.pt",
    limit: Optional[int] = None,
    output_path: str = "benchmarks/results/showdown_gui_actor_step6_2.json",
    cache_dir: str = "data/showdown-clicks-dev",
    eval_w: int = 1280,
    eval_h: int = 800,
    native_size: bool = True,
    temperature: float = 0.05,
    model_name: str = "avcs",
    backbone_dtype: str = "auto",
    max_pixels: Optional[int] = None,
    allow_untrained: bool = False,
    legacy_ms_generate: bool = False,
    preloaded_model: Optional[Any] = None,
) -> Dict[str, Any]:
    print("=" * 80)
    print("  AVCS STEP 6.2: HELD-OUT BENCHMARK EVALUATION (showdown-clicks-dev)  ")
    is_ms_gui_actor = "gui-actor" in model_name.lower() or "microsoft" in model_name.lower()
    if preloaded_model is not None:
        model_label = f"In-Memory {type(preloaded_model).__name__} (0-generate single-pass)"
    elif is_ms_gui_actor:
        mode_tag = "legacy generate()" if legacy_ms_generate else "0-generate single-pass"
        model_label = f"GUI-Actor-3B ({model_name}, {mode_tag})"
    else:
        model_label = "Model: Qwen2.5-VL-3B + GUIActorPatchPointer"
    print(f"  {model_label}   ")
    print("=" * 80)

    explicit_ckpt = bool(checkpoint_path and str(checkpoint_path).strip())
    if preloaded_model is None and not allow_untrained:
        if (not is_ms_gui_actor and not Path(checkpoint_path).exists()) or (
            is_ms_gui_actor and explicit_ckpt and not Path(checkpoint_path).exists()
        ):
            raise FileNotFoundError(
                f"Fail-closed eval gate: checkpoint not found at '{checkpoint_path}'. "
                "Refusing to evaluate un-finetuned weights (pass --allow-untrained to override or --checkpoint '' for pretrained baseline)."
            )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")
    res_mode = "Native Screen Resolution" if native_size else f"Desktop Canvas ({eval_w}x{eval_h})"
    print(f"Resolution Mode:   {res_mode}")
    print(f"Max Visual Pixels: {max_pixels}")
    print(f"Sharpening Temp:   T = {temperature}")

    # 1. Download or load benchmark manifest
    cache_path = _ensure_writable_cache_dir(cache_dir)
    local_csv = cache_path / "data.csv"

    if not local_csv.exists():
        print(f"Downloading benchmark manifest from {CSV_URL}...")
        resp = requests.get(CSV_URL, timeout=20)
        resp.raise_for_status()
        local_csv.write_text(resp.text, encoding="utf-8")
        manifest_text = resp.text
    else:
        print(f"Loading cached manifest from {local_csv}...")
        manifest_text = local_csv.read_text(encoding="utf-8")

    reader = csv.DictReader(io.StringIO(manifest_text))
    samples = list(reader)
    if limit and limit > 0:
        samples = samples[:limit]
    total_samples = len(samples)
    print(f"Loaded {total_samples} held-out evaluation samples.")

    # 2. Instantiate Model (AVCS QwenGUIActorModel or Microsoft GUI-Actor Baseline)
    ms_model = None
    ms_tokenizer = None
    ms_processor = None
    checkpoint_load: Optional[Dict[str, Any]] = None
    checkpoint_sha256: Optional[str] = None
    model = None
    ms_generate_calls = 0
    use_legacy_ms_gen = bool(is_ms_gui_actor and legacy_ms_generate)

    if preloaded_model is not None:
        model = preloaded_model
        was_training = bool(getattr(model, "training", False))
        prev_px_state = _set_model_max_pixels(model, max_pixels)
        model.eval()
    elif use_legacy_ms_gen:
        print(f"\n[BENCHMARK] Loading Microsoft Reference Baseline (legacy generate): {model_name}...")
        # Patch transformers.trainer.ALL_LAYERNORM_LAYERS if missing on newer transformers versions
        try:
            import transformers.trainer
            if not hasattr(transformers.trainer, "ALL_LAYERNORM_LAYERS"):
                try:
                    from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
                    transformers.trainer.ALL_LAYERNORM_LAYERS = ALL_LAYERNORM_LAYERS
                except Exception:
                    transformers.trainer.ALL_LAYERNORM_LAYERS = [torch.nn.LayerNorm]
        except Exception:
            pass

        # Pre-populate gui_actor.trainer with lightweight rank0_print to avoid broken dependencies
        import types
        if "gui_actor.trainer" not in sys.modules:
            mock_trainer = types.ModuleType("gui_actor.trainer")
            def rank0_print(*args, **kwargs):
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    print(*args, **kwargs)
            mock_trainer.rank0_print = rank0_print
            sys.modules["gui_actor.trainer"] = mock_trainer

        # Ensure qwen_vl_utils is available on fresh containers
        try:
            import qwen_vl_utils  # noqa: F401
        except ImportError:
            print("[BENCHMARK] qwen_vl_utils not installed; installing qwen-vl-utils...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "qwen-vl-utils"])

        try:
            from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer
            from gui_actor.inference import inference as ms_inference
        except ImportError:
            ms_repo_dir = Path("/tmp/GUI-Actor")
            if not ms_repo_dir.exists():
                print("[BENCHMARK] Cloning https://github.com/microsoft/GUI-Actor.git to /tmp/GUI-Actor to bypass Python 3.13 pip gate...")
                subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/microsoft/GUI-Actor.git", str(ms_repo_dir)])
            ms_src = str(ms_repo_dir / "src")
            if ms_src not in sys.path:
                sys.path.insert(0, ms_src)
            from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer
            from gui_actor.inference import inference as ms_inference

        # 1. Patch Qwen2_5_VLForConditionalGenerationWithPointer:
        # - visual property -> self.model.visual
        # - is_custom_code -> False (so transformers treats it as native and applies conversions)
        if not hasattr(Qwen2_5_VLForConditionalGenerationWithPointer, "visual"):
            def _get_visual(self):
                if hasattr(self, "model") and hasattr(self.model, "visual"):
                    return self.model.visual
                return getattr(self, "_visual", None)
            def _set_visual(self, val):
                self._visual = val
            Qwen2_5_VLForConditionalGenerationWithPointer.visual = property(_get_visual, _set_visual)

        Qwen2_5_VLForConditionalGenerationWithPointer.is_custom_code = classmethod(lambda cls: False)

        # 2. Patch Qwen2_5_VLModel to forward embed_tokens, layers, norm to language_model
        try:
            try:
                from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
            except ImportError:
                from transformers import Qwen2_5_VLModel

            if not hasattr(Qwen2_5_VLModel, "embed_tokens"):
                Qwen2_5_VLModel.embed_tokens = property(
                    lambda self: getattr(self, "language_model", self).embed_tokens
                )
            if not hasattr(Qwen2_5_VLModel, "layers"):
                Qwen2_5_VLModel.layers = property(
                    lambda self: getattr(self, "language_model", self).layers
                )
            if not hasattr(Qwen2_5_VLModel, "norm"):
                Qwen2_5_VLModel.norm = property(
                    lambda self: getattr(self, "language_model", self).norm
                )
        except Exception as e:
            print(f"[BENCHMARK] Warning: could not patch Qwen2_5_VLModel: {e}")

        # 3. Patch transformers conversion_mapping to remap checkpoint keys:
        # model.layers -> model.language_model.layers
        # model.embed_tokens -> model.language_model.embed_tokens
        # model.norm -> model.language_model.norm
        try:
            import transformers.conversion_mapping as cm
            import transformers.modeling_utils as mu

            if hasattr(cm, "USER_REGISTERED_MAPPINGS"):
                cm.USER_REGISTERED_MAPPINGS.add("Qwen2_5_VLForConditionalGenerationWithPointer")
                cm.USER_REGISTERED_MAPPINGS.add("qwen2_5_vl")

            orig_get_mapping = getattr(cm, "get_model_conversion_mapping", None)
            if orig_get_mapping is not None:
                def custom_get_model_conversion_mapping(model, key_mapping=None, hf_quantizer=None, add_legacy=True):
                    conversions = orig_get_mapping(model, key_mapping, hf_quantizer, add_legacy)
                    has_lm_rename = any(
                        getattr(c, "target_patterns", None) == "model.language_model" for c in conversions
                    )
                    if not has_lm_rename and ("Qwen" in type(model).__name__ or getattr(getattr(model, "config", None), "model_type", "") == "qwen2_5_vl"):
                        conversions.extend([
                            cm.WeightRenaming(source_patterns=r"^visual", target_patterns="model.visual"),
                            cm.WeightRenaming(
                                source_patterns=r"^model(?!\.(language_model|visual))", target_patterns="model.language_model"
                            ),
                        ])
                    return conversions

                cm.get_model_conversion_mapping = custom_get_model_conversion_mapping
                mu.get_model_conversion_mapping = custom_get_model_conversion_mapping

            if hasattr(cm, "register_checkpoint_conversion_mapping"):
                cm.register_checkpoint_conversion_mapping(
                    "Qwen2_5_VLForConditionalGenerationWithPointer",
                    [
                        cm.WeightRenaming(source_patterns=r"^visual", target_patterns="model.visual"),
                        cm.WeightRenaming(
                            source_patterns=r"^model(?!\.(language_model|visual))", target_patterns="model.language_model"
                        ),
                    ],
                    overwrite=True,
                )
        except Exception as e:
            print(f"[BENCHMARK] Warning: could not patch conversion_mapping: {e}")

        # Patch Qwen2_5_VLConfig for compatibility with modern transformers (4.48+)
        # where hidden_size was moved to text_config.hidden_size.
        try:
            try:
                from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
            except ImportError:
                from transformers import Qwen2_5_VLConfig

            if not hasattr(Qwen2_5_VLConfig, "hidden_size"):
                def _get_hidden_size(self):
                    if hasattr(self, "text_config") and hasattr(self.text_config, "hidden_size"):
                        return self.text_config.hidden_size
                    return self.__dict__.get("hidden_size", 2048)
                def _set_hidden_size(self, val):
                    self.__dict__["hidden_size"] = val
                Qwen2_5_VLConfig.hidden_size = property(_get_hidden_size, _set_hidden_size)

            if not hasattr(Qwen2_5_VLConfig, "vocab_size"):
                def _get_vocab_size(self):
                    if hasattr(self, "text_config") and hasattr(self.text_config, "vocab_size"):
                        return self.text_config.vocab_size
                    return self.__dict__.get("vocab_size", 152064)
                def _set_vocab_size(self, val):
                    self.__dict__["vocab_size"] = val
                Qwen2_5_VLConfig.vocab_size = property(_get_vocab_size, _set_vocab_size)

            _orig_getattr = getattr(Qwen2_5_VLConfig, "__getattr__", None)
            def _qwen_getattr(self, item):
                if item != "text_config" and hasattr(self, "text_config") and hasattr(self.text_config, item):
                    return getattr(self.text_config, item)
                if _orig_getattr is not None:
                    return _orig_getattr(self, item)
                raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")
            Qwen2_5_VLConfig.__getattr__ = _qwen_getattr
        except Exception as e:
            print(f"[BENCHMARK] Warning: could not monkeypatch Qwen2_5_VLConfig: {e}")

        from transformers import AutoConfig, AutoProcessor
        ms_config = AutoConfig.from_pretrained(model_name)
        if not hasattr(ms_config, "hidden_size") and hasattr(ms_config, "text_config"):
            ms_config.hidden_size = ms_config.text_config.hidden_size
        if not hasattr(ms_config, "pointer_pad_token_id") or ms_config.pointer_pad_token_id is None:
            ms_config.pointer_pad_token_id = 151669
        if not hasattr(ms_config, "pointer_start_token_id") or ms_config.pointer_start_token_id is None:
            ms_config.pointer_start_token_id = 151667
        if not hasattr(ms_config, "pointer_end_token_id") or ms_config.pointer_end_token_id is None:
            ms_config.pointer_end_token_id = 151668

        ms_processor = AutoProcessor.from_pretrained(model_name)
        ms_tokenizer = ms_processor.tokenizer
        if max_pixels is None:
            max_pixels = 1_003_520
        if max_pixels > 0:
            min_px = 0 if max_pixels < 784 else min(256 * 28 * 28, int(max_pixels))
            ip = getattr(ms_processor, "image_processor", None)
            if ip is not None:
                if hasattr(ip, "min_pixels"):
                    ip.min_pixels = min_px
                if hasattr(ip, "max_pixels"):
                    ip.max_pixels = int(max_pixels)
                if hasattr(ip, "size") and isinstance(ip.size, dict):
                    ip.size["shortest_edge"] = min_px
                    ip.size["longest_edge"] = int(max_pixels)
            print(f"[BENCHMARK] Configured MS GUI-Actor pixel budget: min_pixels={min_px}, max_pixels={max_pixels}")

        # Wrap ms_processor to strip mm_token_type_ids (causes ValueError in generate)
        orig_proc_call = ms_processor.__call__
        def safe_proc_call(*args, **kwargs):
            out = orig_proc_call(*args, **kwargs)
            if hasattr(out, "pop"):
                out.pop("mm_token_type_ids", None)
            return out
        ms_processor.__call__ = safe_proc_call

        ms_model = Qwen2_5_VLForConditionalGenerationWithPointer.from_pretrained(
            model_name,
            config=ms_config,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        ).eval()
        if not hasattr(ms_model.config, "pointer_pad_token_id") or ms_model.config.pointer_pad_token_id is None:
            ms_model.config.pointer_pad_token_id = 151669
        if not hasattr(ms_model, "rope_deltas"):
            ms_model.rope_deltas = None

        import functools
        import inspect

        # In modern transformers, visual.forward returns BaseModelOutputWithPooling:
        # - last_hidden_state: unmerged pre-merger patch tokens (e.g. 4x tokens, dim 1280)
        # - pooler_output: post-merger visual tokens matching image_token_id count (dim 2048)
        # modeling_qwen25vl.py line 173 expects self.visual() to return the merged Tensor.
        if hasattr(ms_model, "visual") and hasattr(ms_model.visual, "forward"):
            orig_visual_forward = ms_model.visual.forward
            @functools.wraps(orig_visual_forward)
            def safe_visual_forward(*args, **kwargs):
                out = orig_visual_forward(*args, **kwargs)
                if hasattr(out, "pooler_output") and out.pooler_output is not None:
                    if isinstance(out.pooler_output, torch.Tensor):
                        return out.pooler_output
                    if isinstance(out.pooler_output, (tuple, list)) and len(out.pooler_output) > 0:
                        return torch.cat(list(out.pooler_output), dim=0)
                if hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, torch.Tensor):
                    return out.last_hidden_state
                elif isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                    return out[0]
                return out
            ms_model.visual.forward = safe_visual_forward
            if hasattr(ms_model, "model") and hasattr(ms_model.model, "visual"):
                ms_model.model.visual.forward = safe_visual_forward

        # Compat shim for get_rope_index (moved to model.get_rope_index and added mm_token_type_ids in v5)
        rope_owner = ms_model if hasattr(ms_model, "get_rope_index") else getattr(ms_model, "model", None)
        if rope_owner is not None and hasattr(rope_owner, "get_rope_index"):
            orig_get_rope_index = rope_owner.get_rope_index
            rope_params = list(inspect.signature(orig_get_rope_index).parameters.keys())
            if "mm_token_type_ids" in rope_params or not hasattr(ms_model, "get_rope_index"):
                def compat_get_rope_index(input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
                    if "mm_token_type_ids" in rope_params:
                        mm_tok = torch.zeros_like(input_ids, dtype=torch.int32)
                        img_tok_id = getattr(ms_model.config, "image_token_id", 151655)
                        vid_tok_id = getattr(ms_model.config, "video_token_id", 151656)
                        mm_tok[input_ids == img_tok_id] = 1
                        mm_tok[input_ids == vid_tok_id] = 2
                        return orig_get_rope_index(
                            input_ids=input_ids,
                            mm_token_type_ids=mm_tok,
                            image_grid_thw=image_grid_thw,
                            video_grid_thw=video_grid_thw,
                            attention_mask=attention_mask,
                        )
                    return orig_get_rope_index(
                        input_ids,
                        image_grid_thw=image_grid_thw,
                        video_grid_thw=video_grid_thw,
                        attention_mask=attention_mask,
                    )
                ms_model.get_rope_index = compat_get_rope_index

        # Compat shim for past_key_values <-> cache between transformers v4/v5
        if hasattr(ms_model, "model") and hasattr(ms_model.model, "forward"):
            orig_base_forward = ms_model.model.forward
            base_fwd_params = set(inspect.signature(orig_base_forward).parameters.keys())
            if "cache" in base_fwd_params and "past_key_values" not in base_fwd_params:
                @functools.wraps(orig_base_forward)
                def safe_base_forward(*args, **kwargs):
                    if "past_key_values" in kwargs:
                        kwargs["cache"] = kwargs.pop("past_key_values")
                    out = orig_base_forward(*args, **kwargs)
                    if not hasattr(out, "past_key_values") and hasattr(out, "cache"):
                        type(out).past_key_values = property(lambda self: getattr(self, "cache", None))
                    return out
                ms_model.model.forward = safe_base_forward

        try:
            from gui_actor.modeling_qwen25vl import QwenVLwithVisionHeadOutputWithPast
            out_init_params = set(inspect.signature(QwenVLwithVisionHeadOutputWithPast.__init__).parameters.keys())
            if "cache" in out_init_params and "past_key_values" not in out_init_params:
                orig_out_init = QwenVLwithVisionHeadOutputWithPast.__init__
                def safe_out_init(self, lm_loss=None, pointer_loss=None, pointer_scores=None, *args, **kwargs):
                    if "past_key_values" in kwargs and "cache" not in kwargs:
                        kwargs["cache"] = kwargs.pop("past_key_values")
                    return orig_out_init(self, lm_loss, pointer_loss, pointer_scores, *args, **kwargs)
                QwenVLwithVisionHeadOutputWithPast.__init__ = safe_out_init
                if not hasattr(QwenVLwithVisionHeadOutputWithPast, "past_key_values"):
                    QwenVLwithVisionHeadOutputWithPast.past_key_values = property(lambda self: getattr(self, "cache", None))
        except Exception:
            pass

        # Bypass _validate_model_kwargs to allow all multimodal arguments (pixel_values, image_grid_thw, etc.)
        ms_model._validate_model_kwargs = lambda model_kwargs: None

        ms_generate_calls = 0
        orig_generate = ms_model.generate
        @functools.wraps(orig_generate)
        def safe_generate(*args, **kwargs):
            nonlocal ms_generate_calls
            ms_generate_calls += 1
            kwargs.pop("mm_token_type_ids", None)
            return orig_generate(*args, **kwargs)
        ms_model.generate = safe_generate

        ms_forward_calls = 0
        orig_forward = ms_model.forward
        orig_fwd_params = set(inspect.signature(orig_forward).parameters.keys())
        @functools.wraps(orig_forward)
        def safe_forward(*args, **kwargs):
            nonlocal ms_forward_calls
            ms_forward_calls += 1
            kwargs.pop("mm_token_type_ids", None)
            if "cache" in kwargs and "cache" not in orig_fwd_params and "past_key_values" in orig_fwd_params:
                kwargs["past_key_values"] = kwargs.pop("cache")
            return orig_forward(*args, **kwargs)
        ms_model.forward = safe_forward
    elif is_ms_gui_actor:
        from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

        print(f"Initializing MSGUIActorSinglePassVLA (0-generate single-pass): {model_name} on {device}...")
        ckpt_file = Path(checkpoint_path) if checkpoint_path else None
        raw_ckpt: Any = None
        model_kwargs: Dict[str, Any] = {}
        if ckpt_file is not None and ckpt_file.is_file():
            raw_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            if isinstance(raw_ckpt, dict) and raw_ckpt.get("model_backend") == "gui_actor_3b":
                model_kwargs = _checkpoint_model_kwargs(raw_ckpt)
                ckpt_px = raw_ckpt.get("training_max_pixels")
                if max_pixels is None:
                    if isinstance(ckpt_px, int) and not isinstance(ckpt_px, bool) and ckpt_px > 0:
                        max_pixels = ckpt_px
                        print(f"[BENCHMARK] Using checkpoint training_max_pixels={max_pixels}.")
                checkpoint_sha256 = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
        if max_pixels is None:
            max_pixels = 1_003_520
        model = MSGUIActorSinglePassVLA(
            model_name=model_name,
            max_pixels=max_pixels,
            backbone_dtype=backbone_dtype,
            dry_run=not torch.cuda.is_available(),
            **model_kwargs,
        ).to(device).eval()
        if ckpt_file is not None and ckpt_file.is_file():
            if isinstance(raw_ckpt, dict) and raw_ckpt.get("model_backend") == "gui_actor_3b":
                from train_vla_gui_actor import load_checkpoint_into_model

                checkpoint_load = load_checkpoint_into_model(model, ckpt_file)
                if checkpoint_load.get("unexpected"):
                    raise RuntimeError(
                        "Checkpoint topology mismatch; unexpected tensors: "
                        f"{checkpoint_load['unexpected'][:12]}"
                    )
                optional_head_prefixes = ("subpixel_offset_head.",)
                required_head_missing = [
                    k for k in (checkpoint_load.get("head_missing") or [])
                    if not str(k).startswith(optional_head_prefixes)
                ]
                if required_head_missing:
                    raise RuntimeError(
                        "Checkpoint topology mismatch; trainable head tensors were not restored: "
                        f"{required_head_missing[:12]}"
                    )
                if not checkpoint_load.get("loaded_tensors"):
                    raise RuntimeError("Checkpoint loader restored zero tensors")
                if torch.cuda.is_available() and hasattr(model, "merge_lora_weights"):
                    merged_cnt = model.merge_lora_weights()
                    if merged_cnt:
                        print(f"Merged {merged_cnt} LoRA projections into base weights for eval.")
                model.to(device).eval()
                print(
                    "Restored checkpoint with matching topology "
                    f"(sha256={checkpoint_sha256}, tensors={checkpoint_load['loaded_tensors']})."
                )
            else:
                raise ValueError(
                    f"Refusing checkpoint with unsupported backend: "
                    f"{raw_ckpt.get('model_backend') if isinstance(raw_ckpt, dict) else type(raw_ckpt).__name__}"
                )
    else:
        if max_pixels is None:
            max_pixels = 1_003_520
        print(f"Initializing QwenGUIActorModel on {device}...")
        model = QwenGUIActorModel(
            dry_run=not torch.cuda.is_available(),
            pointer_hidden_dim=512,
            query_dim=512,
            backbone_dtype=backbone_dtype,
            max_pixels=max_pixels,
        )

        ckpt_file = Path(checkpoint_path)
        if ckpt_file.exists():
            print(f"Loading adapter weights from checkpoint: {ckpt_file}...")
            checkpoint_load = _restore_custom_checkpoint(model, ckpt_file)
            checkpoint_sha256 = checkpoint_load["sha256"]
            print(
                f"Checkpoint restored (sha256={checkpoint_sha256}, "
                f"tensors={checkpoint_load['loaded_tensors']})."
            )
        else:
            print(f"WARNING: Checkpoint {checkpoint_path} not found; evaluating un-finetuned adapter head.")

        model.to(device)
        model.eval()

    # 3. Evaluation Tracking across 3 pointer decoding strategies
    sub_strict_hits = 0
    sub_15_hits = 0

    sharp_strict_hits = 0
    sharp_15_hits = 0

    soft_strict_hits = 0
    soft_15_hits = 0

    region_strict_hits = 0
    region_15_hits = 0

    try:
        from avcs.models.gui_actor_singlepass import ms_region_point_from_attn
    except ImportError:
        ms_region_point_from_attn = None

    total_latency_ms = 0.0
    latencies: List[float] = []
    results_detail: List[Dict[str, Any]] = []
    skipped_samples: List[Dict[str, str]] = []

    print(f"\nEvaluating {total_samples} samples across pointer decoding heads...", flush=True)
    t_start = time.time()

    for idx, row in enumerate(samples):
        sample_id = row.get("id", str(idx))
        img_rel = row.get("image") or row.get("image_rel_path") or row.get("image_path")
        if not img_rel:
            skipped_samples.append({"id": str(sample_id), "reason": "missing_image_path"})
            continue
        instruction = row["instruction"]
        x1, y1 = float(row["x1"]), float(row["y1"])
        x2, y2 = float(row["x2"]), float(row["y2"])
        raw_w, raw_h = int(row["width"]), int(row["height"])

        # Fetch / cache sample image
        img_file = cache_path / img_rel
        if not img_file.exists():
            img_file.parent.mkdir(parents=True, exist_ok=True)
            img_url = f"{HF_RAW_BASE}/{img_rel}"
            try:
                r_img = requests.get(img_url, timeout=15)
                r_img.raise_for_status()
                img_file.write_bytes(r_img.content)
            except Exception as e:
                logger.warning(f"Failed to fetch {img_url}: {e}")
                skipped_samples.append({"id": str(sample_id), "reason": "image_fetch_failed"})
                continue

        try:
            pil_img = Image.open(img_file).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to open image {img_file}: {e}")
            skipped_samples.append({"id": str(sample_id), "reason": "image_decode_failed"})
            continue

        # Resize image to canvas size if not in native_size mode
        if not native_size and eval_w > 0 and eval_h > 0:
            model_img = pil_img.resize((eval_w, eval_h), Image.Resampling.BILINEAR)
        else:
            model_img = pil_img

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_legacy_ms_gen:
            img_entry: Dict[str, Any] = {"type": "image", "image": model_img}
            if max_pixels > 0:
                img_entry["min_pixels"] = 0 if max_pixels < 784 else min(256 * 28 * 28, int(max_pixels))
                img_entry["max_pixels"] = int(max_pixels)
            conversation = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "You are a GUI agent. Given a screenshot of the current GUI and a human instruction, "
                                "your task is to locate the screen element that corresponds to the instruction. "
                                "You should output a PyAutoGUI action that performs a click on the correct position. "
                                "To indicate the click location, we will use some special tokens, which is used to refer "
                                "to a visual patch later. For example, you can output: pyautogui.click(<your_special_token_here>)."
                            ),
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        img_entry,
                        {"type": "text", "text": instruction},
                    ],
                },
            ]
            gen_before, fwd_before = ms_generate_calls, ms_forward_calls
            pred = ms_inference(conversation, ms_model, ms_tokenizer, ms_processor, use_placeholder=True, topk=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0
            if idx == 0:
                print(
                    f"[BENCHMARK] MS GUI-Actor sample 0 call telemetry: "
                    f"generate_calls={ms_generate_calls - gen_before}, "
                    f"forward_calls={ms_forward_calls - fwd_before} "
                    f"(use_placeholder=True)"
                )
            if pred and isinstance(pred.get("topk_points"), list) and len(pred["topk_points"]) > 0:
                px_norm, py_norm = pred["topk_points"][0]
            else:
                px_norm, py_norm = 0.5, 0.5
            sub_px = float(px_norm * raw_w)
            sub_py = float(py_norm * raw_h)
            sharp_px = sub_px
            sharp_py = sub_py
            soft_px = sub_px
            soft_py = sub_py
            region_px = sub_px
            region_py = sub_py
        else:
            # Discard warmup passes on the first evaluated image so CUDA kernel init does not skew P50.
            if idx == 0 and device.type == "cuda":
                with torch.no_grad():
                    for _ in range(2):
                        _ = model(images=model_img, queries=[instruction])
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            # Single-pass model forward step (measure pure inference latency)
            with torch.no_grad():
                out = model(images=model_img, queries=[instruction])
                if device.type == "cuda":
                    torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            # 1. Subpixel coordinates (Argmax patch + subpatch offset MLP)
            sub_norm_xy = out["subpixel_coords"][0].cpu().numpy()
            sub_px = float(sub_norm_xy[0] * raw_w)
            sub_py = float(sub_norm_xy[1] * raw_h)

            # 2. Temperature-sharpened centroid
            attn_logits = out["attn_logits"]
            patch_coords = out["patch_coords"]
            if patch_coords.dim() == 2:
                patch_coords = patch_coords.unsqueeze(0)
            sharp_weights = F.softmax(attn_logits / max(temperature, 1e-4), dim=-1)
            sharp_norm_xy = torch.bmm(sharp_weights, patch_coords).squeeze(1)[0].cpu().numpy()
            sharp_px = float(sharp_norm_xy[0] * raw_w)
            sharp_py = float(sharp_norm_xy[1] * raw_h)

            # 3. Soft unsharpened centroid (T=1.0)
            soft_weights = F.softmax(attn_logits / 1.0, dim=-1)
            soft_norm_xy = torch.bmm(soft_weights, patch_coords).squeeze(1)[0].cpu().numpy()
            soft_px = float(soft_norm_xy[0] * raw_w)
            soft_py = float(soft_norm_xy[1] * raw_h)

            # 4. Upstream GUI-Actor connected-component region center (diagnostic parity vs Base 3B)
            grid_hw = out.get("grid_hw")
            if ms_region_point_from_attn is not None and grid_hw and len(grid_hw) == 2:
                gh, gw = int(grid_hw[0]), int(grid_hw[1])
                probs_1d = out.get("attn_probs", soft_weights)[0].reshape(-1)
                rx, ry = ms_region_point_from_attn(probs_1d, gw, gh)
                region_px = float(rx * raw_w)
                region_py = float(ry * raw_h)
            else:
                region_px = sub_px
                region_py = sub_py

        latencies.append(infer_ms)
        total_latency_ms += infer_ms

        # Evaluate bounding box inclusion
        bx1, bx2 = min(x1, x2), max(x1, x2)
        by1, by2 = min(y1, y2), max(y1, y2)

        is_sub_strict = (bx1 <= sub_px <= bx2) and (by1 <= sub_py <= by2)
        dist_sub = compute_edge_distance(sub_px, sub_py, bx1, by1, bx2, by2)
        is_sub_15 = is_sub_strict or (dist_sub <= 15.0)

        is_sharp_strict = (bx1 <= sharp_px <= bx2) and (by1 <= sharp_py <= by2)
        dist_sharp = compute_edge_distance(sharp_px, sharp_py, bx1, by1, bx2, by2)
        is_sharp_15 = is_sharp_strict or (dist_sharp <= 15.0)

        is_soft_strict = (bx1 <= soft_px <= bx2) and (by1 <= soft_py <= by2)
        dist_soft = compute_edge_distance(soft_px, soft_py, bx1, by1, bx2, by2)
        is_soft_15 = is_soft_strict or (dist_soft <= 15.0)

        is_region_strict = (bx1 <= region_px <= bx2) and (by1 <= region_py <= by2)
        dist_region = compute_edge_distance(region_px, region_py, bx1, by1, bx2, by2)
        is_region_15 = is_region_strict or (dist_region <= 15.0)

        if is_sub_strict:
            sub_strict_hits += 1
        if is_sub_15:
            sub_15_hits += 1

        if is_sharp_strict:
            sharp_strict_hits += 1
        if is_sharp_15:
            sharp_15_hits += 1

        if is_soft_strict:
            soft_strict_hits += 1
        if is_soft_15:
            soft_15_hits += 1

        if is_region_strict:
            region_strict_hits += 1
        if is_region_15:
            region_15_hits += 1

        results_detail.append({
            "id": sample_id,
            "instruction": instruction,
            "target_bbox": [x1, y1, x2, y2],
            "subpixel_px": [round(sub_px, 1), round(sub_py, 1)],
            "subpixel_strict": is_sub_strict,
            "subpixel_edge_dist": round(dist_sub, 2),
            "sharpened_px": [round(sharp_px, 1), round(sharp_py, 1)],
            "sharpened_strict": is_sharp_strict,
            "soft_px": [round(soft_px, 1), round(soft_py, 1)],
            "soft_strict": is_soft_strict,
            "region_center_px": [round(region_px, 1), round(region_py, 1)],
            "region_center_strict": is_region_strict,
            "region_center_edge_dist": round(dist_region, 2),
            "latency_ms": round(infer_ms, 2),
        })

        if (idx + 1) % 25 == 0 or (idx + 1) == total_samples:
            evaluated_so_far = len(results_detail)
            denom = max(1, evaluated_so_far)
            acc_sub = (sub_strict_hits / denom) * 100.0
            acc_sharp = (sharp_strict_hits / denom) * 100.0
            acc_soft = (soft_strict_hits / denom) * 100.0
            avg_lat = total_latency_ms / denom
            print(
                f"[{evaluated_so_far:3d}/{total_samples} evaluated] "
                f"Subpixel (Argmax): {acc_sub:5.2f}% ({sub_strict_hits}/{evaluated_so_far}) | "
                f"Sharpened (T={temperature}): {acc_sharp:5.2f}% | "
                f"Soft Centroid: {acc_soft:5.2f}% | "
                f"Latency: {avg_lat:5.1f}ms/step",
                flush=True,
            )

    elapsed_sec = time.time() - t_start
    evaluated_count = len(results_detail)
    coverage_complete = evaluated_count == total_samples
    evaluation_role = "development"
    gate_eligible = _gate_eligible(evaluation_role, coverage_complete)

    acc_sub = (sub_strict_hits / max(1, evaluated_count)) * 100.0
    acc_sub_15 = (sub_15_hits / max(1, evaluated_count)) * 100.0
    wilson_sub = wilson_interval(sub_strict_hits, evaluated_count)

    acc_sharp = (sharp_strict_hits / max(1, evaluated_count)) * 100.0
    acc_sharp_15 = (sharp_15_hits / max(1, evaluated_count)) * 100.0
    wilson_sharp = wilson_interval(sharp_strict_hits, evaluated_count)

    acc_soft = (soft_strict_hits / max(1, evaluated_count)) * 100.0
    acc_soft_15 = (soft_15_hits / max(1, evaluated_count)) * 100.0
    wilson_soft = wilson_interval(soft_strict_hits, evaluated_count)

    acc_region = (region_strict_hits / max(1, evaluated_count)) * 100.0
    acc_region_15 = (region_15_hits / max(1, evaluated_count)) * 100.0
    wilson_region = wilson_interval(region_strict_hits, evaluated_count)

    primary_strategy, primary_accuracy = _primary_pointer_metric(
        PRIMARY_POINTER_STRATEGY, subpixel=acc_sub, sharpened=acc_sharp, soft=acc_soft
    )
    best_strategy = max(
        (("subpixel_argmax", acc_sub), ("sharpened_centroid", acc_sharp), ("soft_centroid", acc_soft)),
        key=lambda item: item[1],
    )[0]

    p50_lat = _nearest_rank_percentile(latencies, 0.50)
    p90_lat = _nearest_rank_percentile(latencies, 0.90)
    p95_lat = _nearest_rank_percentile(latencies, 0.95)
    p99_lat = _nearest_rank_percentile(latencies, 0.99)
    mean_lat = total_latency_ms / max(1, evaluated_count)

    summary = {
        "benchmark": "generalagents/showdown-clicks-dev",
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_loaded_tensors": int(checkpoint_load["loaded_tensors"]) if checkpoint_load else 0,
        "max_pixels": int(max_pixels),
        "inference_mode": (
            (f"generate_calls_{ms_generate_calls}" if use_legacy_ms_gen else "single_pass_pointer_0_gen")
            if is_ms_gui_actor
            else "single_pass_pointer"
        ),
        "total_samples": evaluated_count,
        "requested_samples": total_samples,
        "evaluated_samples": evaluated_count,
        "skipped_samples": skipped_samples,
        "skipped_count": len(skipped_samples),
        "coverage_complete": coverage_complete,
        "evaluation_role": evaluation_role,
        "confirmatory": False,
        "primary_strategy_selection_uses_evaluation_set": False,
        "gate_eligible": gate_eligible,
        "confidence_interval_config": {
            "wilson_z": 1.95996,
            "bootstrap_method": "percentile",
            "bootstrap_resamples": 5000,
            "bootstrap_seed": 7,
        },
        "elapsed_seconds": round(elapsed_sec, 2),
        "resolution": {
            "mode": "native" if native_size else "canvas",
            "canvas_size": None if native_size else [eval_w, eval_h],
        },
        "primary_strategy": primary_strategy,
        "primary_accuracy_percent": round(primary_accuracy, 2),
        # This is a descriptive dev-set diagnostic only. Gate metrics always
        # use PRIMARY_POINTER_STRATEGY above, never this post-hoc maximum.
        "diagnostic_best_strategy_on_evaluation_set": best_strategy,
        "subpixel_argmax": {
            "name": "subpixel_argmax_plus_offset",
            "hits": sub_strict_hits,
            "accuracy_percent": round(acc_sub, 2),
            "hit_15px_percent": round(acc_sub_15, 2),
            "wilson_95_ci": wilson_sub,
            "bootstrap_95_ci": bootstrap_interval(
                [bool(row["subpixel_strict"]) for row in results_detail]
            ),
            "development_threshold_met": acc_sub >= 65.0,
            "pass_gate_65_pct": gate_eligible and acc_sub >= 65.0,
        },
        "sharpened_centroid": {
            "name": f"sharpened_attention_centroid_T_{temperature}",
            "hits": sharp_strict_hits,
            "accuracy_percent": round(acc_sharp, 2),
            "hit_15px_percent": round(acc_sharp_15, 2),
            "wilson_95_ci": wilson_sharp,
            "bootstrap_95_ci": bootstrap_interval(
                [bool(row["sharpened_strict"]) for row in results_detail]
            ),
            "development_threshold_met": acc_sharp >= 65.0,
            "pass_gate_65_pct": gate_eligible and acc_sharp >= 65.0,
        },
        "soft_centroid": {
            "name": "soft_unsharpened_centroid_T_1.0",
            "hits": soft_strict_hits,
            "accuracy_percent": round(acc_soft, 2),
            "hit_15px_percent": round(acc_soft_15, 2),
            "wilson_95_ci": wilson_soft,
            "bootstrap_95_ci": bootstrap_interval(
                [bool(row["soft_strict"]) for row in results_detail]
            ),
            "development_threshold_met": acc_soft >= 65.0,
            "pass_gate_65_pct": gate_eligible and acc_soft >= 65.0,
        },
        "ms_region_center": {
            "name": "ms_connected_component_region_center",
            "hits": region_strict_hits,
            "accuracy_percent": round(acc_region, 2),
            "hit_15px_percent": round(acc_region_15, 2),
            "wilson_95_ci": wilson_region,
            "bootstrap_95_ci": bootstrap_interval(
                [bool(row["region_center_strict"]) for row in results_detail]
            ),
            "development_threshold_met": acc_region >= 65.0,
            "pass_gate_65_pct": gate_eligible and acc_region >= 65.0,
        },
        "latency_telemetry": {
            "scope": "model_inference_call_only; excludes image fetch, decode, resize, capture, and action safety checks",
            "mean_ms": round(mean_lat, 2),
            "p50_ms": round(p50_lat, 2),
            "p90_ms": round(p90_lat, 2),
            "p95_ms": round(p95_lat, 2),
            "p99_ms": round(p99_lat, 2),
            "speed_comparison": {
                "status": "not_measured",
                "reason": (
                    "No matched same-task, same-hardware end-to-end autoregressive run was measured. "
                    "The historical 3,580.4 ms Qwen2.5-VL reference includes per-step HTTPS image download "
                    "and is not a comparable speed baseline."
                ),
            },
        },
        "predictions": results_detail,
    }

    print("\n" + "=" * 80)
    print("  FINAL EVALUATION REPORT: STEP 6.2 GUI-ACTOR POINTER  ")
    print("=" * 80)
    print(f"Evaluated Samples:              {evaluated_count}/{total_samples}")
    if not coverage_complete:
        print(f"Coverage incomplete: {len(skipped_samples)} samples skipped; benchmark gate cannot pass.")
    print(f"Subpixel (Argmax + Offset):     {acc_sub:.2f}% (Wilson 95% CI: [{wilson_sub[0]}%, {wilson_sub[1]}%]) | 15px: {acc_sub_15:.2f}%")
    print(f"Sharpened Centroid (T={temperature}): {acc_sharp:.2f}% (Wilson 95% CI: [{wilson_sharp[0]}%, {wilson_sharp[1]}%]) | 15px: {acc_sharp_15:.2f}%")
    print(f"Soft Centroid (T=1.0):          {acc_soft:.2f}% (Wilson 95% CI: [{wilson_soft[0]}%, {wilson_soft[1]}%]) | 15px: {acc_soft_15:.2f}%")
    print(f"MS Region Center (diagnostic):  {acc_region:.2f}% (Wilson 95% CI: [{wilson_region[0]}%, {wilson_region[1]}%]) | 15px: {acc_region_15:.2f}%")
    print(f"Latency per Step:               {mean_lat:.2f}ms (P50: {p50_lat:.2f}ms, P90: {p90_lat:.2f}ms)")
    print("Speed comparison:               not measured (no matched end-to-end baseline)")
    gate_str = "PASS (>= 65.0%)" if gate_eligible and primary_accuracy >= 65.0 else "NOT CONFIRMATORY (development set; locked full-coverage test required)"
    print(f"Primary Metric ({primary_strategy}): {primary_accuracy:.2f}%")
    print(f"Milestone Gate ({primary_strategy}): {gate_str}")
    print("=" * 80)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation artifact to: {out_file}")

    if preloaded_model is not None:
        prev_model_px, prev_ip_max, prev_ip_size = prev_px_state
        if prev_model_px is not None and hasattr(preloaded_model, "max_pixels"):
            preloaded_model.max_pixels = prev_model_px
        proc = getattr(preloaded_model, "processor", None)
        ip = getattr(proc, "image_processor", None) if proc is not None else None
        if ip is not None:
            if prev_ip_max is not None and hasattr(ip, "max_pixels"):
                ip.max_pixels = prev_ip_max
            if prev_ip_size is not None and isinstance(getattr(ip, "size", None), dict):
                ip.size.update(prev_ip_size)
        if was_training:
            preloaded_model.train()

    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate Fine-Tuned GUI-Actor Pointer on showdown-clicks-dev")
    parser.add_argument("--checkpoint", type=str, default="runs/checkpoints/gui_actor_step6_2_epoch_3.pt", help="Path to adapter checkpoint")
    parser.add_argument("--model-name", type=str, default="avcs", help="Model to evaluate: 'avcs' or 'microsoft/GUI-Actor-3B-Qwen2.5-VL'")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of evaluation samples")
    parser.add_argument("--output", type=str, default="benchmarks/results/showdown_gui_actor_step6_2.json", help="Output JSON path")
    parser.add_argument("--cache-dir", type=str, default="data/showdown-clicks-dev", help="Benchmark cache directory")
    parser.add_argument("--eval-size", nargs=2, type=int, default=[1280, 800], help="Evaluation canvas size W H (default: 1280 800)")
    parser.add_argument("--native-size", action="store_true", default=True, help="Evaluate at native screen resolution without downscaling (default: True)")
    parser.add_argument("--resize-canvas", action="store_true", help="Force downscaling to eval-size instead of native resolution")
    parser.add_argument("--temperature", type=float, default=0.05, help="Attention sharpening temperature (default: 0.05)")
    parser.add_argument("--backbone-dtype", type=str, default="auto", choices=["auto", "fp16", "bf16"], help="Frozen Qwen2.5-VL backbone precision")
    parser.add_argument("--max-pixels", type=int, default=None, help="Max visual pixels for Qwen2.5-VL processor (default: checkpoint training_max_pixels or 1003520; 0=uncapped)")
    parser.add_argument("--allow-untrained", action="store_true", help="Explicitly allow evaluating un-finetuned weights if --checkpoint is missing")
    parser.add_argument("--legacy-ms-generate", action="store_true", help="Use upstream gui_actor.inference(use_placeholder=True) generate() wrapper instead of 0-generate single-pass")
    parser.add_argument("--disable-fp16-guards", action="store_true", help="Disable per-layer FP16 clamp hooks for A/B latency benchmarking on CUDA")
    args = parser.parse_args()

    if args.disable_fp16_guards:
        os.environ["AVCS_FP16_GUARDS"] = "0"

    use_native = False if args.resize_canvas else args.native_size
    run_evaluation(
        checkpoint_path=args.checkpoint,
        limit=args.limit,
        output_path=args.output,
        cache_dir=args.cache_dir,
        eval_w=args.eval_size[0],
        eval_h=args.eval_size[1],
        native_size=use_native,
        temperature=args.temperature,
        model_name=args.model_name,
        backbone_dtype=args.backbone_dtype,
        max_pixels=args.max_pixels,
        allow_untrained=args.allow_untrained,
        legacy_ms_generate=args.legacy_ms_generate,
    )


if __name__ == "__main__":
    main()
