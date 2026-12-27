"""True 0-generate() single-pass GUI-Actor-3B backbone + ParallelActionHeads.

Replaces microsoft/GUI-Actor's `model.generate(max_new_tokens=1)` boilerplate with
a direct single-pass `backbone.model(...)` + `multi_patch_pointer_head` forward
call (skipping the 152k-vocab `lm_head` projection and generation loop) while
preserving mathematical parity with `GUI-Actor-3B-Qwen2.5-VL` and attaching AVCS's
10-primitive `ParallelActionHeads` onto the `<|pointer_pad|>` hidden state.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import nullcontext
import functools
import inspect
import logging
import math
import re
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from avcs.models.vla_cortex import (
    ACTION_VOCAB_10,
    FlowMatchingDragExpert,
    ParallelActionHeads,
    RollingKVMemory,
    RollingMemoryState,
    ShowUITokenPruner,
)
from avcs.models.gui_kv import GUIKVCompressor, GUIKVStats
from avcs.models.stage2_wiring import ConditionalTypeTextBurst, compress_visual_sequence

logger = logging.getLogger("avcs.models.gui_actor_singlepass")

MS_GUI_ACTOR_SYSTEM_PROMPT = (
    "You are a GUI agent. Given a screenshot of the current GUI and a human instruction, "
    "your task is to locate the screen element that corresponds to the instruction. "
    "You should output a PyAutoGUI action that performs a click on the correct position. "
    "To indicate the click location, we will use some special tokens, which is used to refer "
    "to a visual patch later. For example, you can output: pyautogui.click(<your_special_token_here>)."
)

MS_GUI_ACTOR_CHAT_TEMPLATE = (
    "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}"
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n"
    "{% else %}{% for content in message['content'] %}"
    "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
    "{% set image_count.value = image_count.value + 1 %}"
    "{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}"
    "<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif content['type'] == 'video' or 'video' in content %}"
    "{% set video_count.value = video_count.value + 1 %}"
    "{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}"
    "<|vision_start|><|video_pad|><|vision_end|>"
    "{% elif 'text' in content %}{{ content['text'] }}{% endif %}"
    "{% endfor %}<|im_end|>\n{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

MS_POINTER_ASSISTANT_PREFIX = (
    "<|im_start|>assistant<|recipient|>os\n"
    "pyautogui.click(<|pointer_start|><|pointer_pad|><|pointer_end|>)"
)


def ms_region_point_from_attn(
    attn_scores: torch.Tensor,
    n_width: int,
    n_height: int,
    activation_threshold: float = 0.3,
) -> Tuple[float, float]:
    """Connected-component peak region center matching GUI-Actor's inference decoding.

    Args:
        attn_scores: Attention probabilities shaped (K,) or (1, K).
        n_width: Patch grid width.
        n_height: Patch grid height.
        activation_threshold: Fraction of max attention defining active patches.
    """
    scores_1d = attn_scores.reshape(-1).detach().float().cpu()
    if scores_1d.numel() == 0 or n_width <= 0 or n_height <= 0:
        return (0.5, 0.5)

    max_score = float(scores_1d.max().item())
    if not math.isfinite(max_score) or max_score <= 0.0:
        idx = int(torch.argmax(scores_1d).item())
        return ((idx % n_width + 0.5) / n_width, (idx // n_width + 0.5) / n_height)

    thresh = max_score * float(activation_threshold)
    active_idx = torch.nonzero(scores_1d > thresh, as_tuple=False).squeeze(-1).tolist()
    if not active_idx:
        idx = int(torch.argmax(scores_1d).item())
        return ((idx % n_width + 0.5) / n_width, (idx // n_width + 0.5) / n_height)

    active_map: Dict[Tuple[int, int], float] = {}
    for idx in active_idx:
        y = idx // n_width
        x = idx % n_width
        if y < n_height and x < n_width:
            active_map[(y, x)] = float(scores_1d[idx].item())

    visited = set()
    best_avg = -1.0
    best_pt = (0.5, 0.5)

    for start_yx in active_map:
        if start_yx in visited:
            continue
        visited.add(start_yx)
        q = deque([start_yx])
        region: List[Tuple[int, int, float]] = []
        while q:
            cy, cx = q.popleft()
            region.append((cy, cx, active_map[(cy, cx)]))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (cy + dy, cx + dx)
                if nb in active_map and nb not in visited:
                    visited.add(nb)
                    q.append(nb)

        avg_score = sum(item[2] for item in region) / float(len(region))
        if avg_score > best_avg:
            total_w = sum(item[2] for item in region)
            if total_w > 0.0:
                wx = sum(((item[1] + 0.5) / n_width) * item[2] for item in region) / total_w
                wy = sum(((item[0] + 0.5) / n_height) * item[2] for item in region) / total_w
                best_pt = (float(wx), float(wy))
                best_avg = avg_score

    return (
        min(1.0, max(0.0, best_pt[0])),
        min(1.0, max(0.0, best_pt[1])),
    )


def resolve_backbone_dtype(backbone_dtype: str = "auto") -> torch.dtype:
    choice = (backbone_dtype or "auto").strip().lower()
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float16


def sanitize_fp16_value(obj: Any, max_abs: float = 60000.0) -> Any:
    """Recursively clamps FP16 tensors out-of-place to prevent Inf -> (Inf * 0 = NaN) inside RMSNorm."""
    if isinstance(obj, torch.Tensor):
        if obj.dtype == torch.float16:
            return torch.nan_to_num(obj, nan=0.0, posinf=max_abs, neginf=-max_abs).clamp(-max_abs, max_abs)
        return obj
    if isinstance(obj, tuple):
        return tuple(sanitize_fp16_value(item, max_abs=max_abs) for item in obj)
    if isinstance(obj, list):
        return [sanitize_fp16_value(item, max_abs=max_abs) for item in obj]
    if isinstance(obj, dict):
        return {k: sanitize_fp16_value(v, max_abs=max_abs) for k, v in obj.items()}
    return obj


def _sanitize_fp16(x: torch.Tensor, max_abs: float = 32768.0) -> torch.Tensor:
    return sanitize_fp16_value(x, max_abs=max_abs)


def resolve_fp16_guards_enabled(enable_fp16_guards: Optional[bool] = None) -> bool:
    """Resolve whether FP16 RMSNorm overflow clamp hooks should be installed.

    Defaults to True for Turing T4 FP16 safety. Set `AVCS_FP16_GUARDS=0` (or
    pass `enable_fp16_guards=False`) to benchmark/run without the per-layer
    Python hook dispatch overhead.
    """
    if enable_fp16_guards is not None:
        return bool(enable_fp16_guards)
    raw = os.environ.get("AVCS_FP16_GUARDS", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    return True


def install_fp16_overflow_guards(
    backbone: nn.Module,
    max_abs: float = 32768.0,
    skip_prefixes: Tuple[str, ...] = ("multi_patch_pointer_head",),
) -> int:
    """Attaches lightweight clamp hooks on frozen Norm/MLP/Attention/down_proj layers for FP16 stability."""
    if getattr(backbone, "_fp16_guards_installed", False):
        return 0

    def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        return (
            sanitize_fp16_value(args, max_abs=max_abs),
            sanitize_fp16_value(kwargs, max_abs=max_abs),
        )

    def _post_hook(_mod: nn.Module, _args: Tuple[Any, ...], output: Any) -> Any:
        return sanitize_fp16_value(output, max_abs=max_abs)

    handles: List[Any] = []
    post_suffixes = ("MLP", "Attention", "DecoderLayer", "Block", "PatchMerger", "PatchEmbed")
    for mod_name, mod in backbone.named_modules():
        if skip_prefixes and any(mod_name == p or mod_name.startswith(f"{p}.") for p in skip_prefixes):
            continue
        if isinstance(mod, LoRALinear):
            continue
        cls_name = type(mod).__name__
        if "Norm" in cls_name or mod_name.endswith(("down_proj", "o_proj")):
            handles.append(mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        elif cls_name.endswith(post_suffixes):
            handles.append(mod.register_forward_hook(_post_hook))

    setattr(backbone, "_fp16_guards_installed", True)
    setattr(backbone, "_fp16_guard_handles", handles)
    return len(handles)


def remove_fp16_overflow_guards(backbone: nn.Module) -> int:
    """Remove previously installed FP16 overflow clamp hooks from `backbone`."""
    handles = list(getattr(backbone, "_fp16_guard_handles", ()) or ())
    removed = 0
    for handle in handles:
        try:
            handle.remove()
            removed += 1
        except Exception:
            continue
    setattr(backbone, "_fp16_guard_handles", [])
    setattr(backbone, "_fp16_guards_installed", False)
    return removed


def preserve_aspect_resize(
    rgb_img: Image.Image,
    max_w: int = 1280,
    max_h: int = 800,
) -> Image.Image:
    """Proportionally downscales an image only if larger than (max_w, max_h), preserving aspect ratio."""
    w, h = rgb_img.size
    if w <= 0 or h <= 0:
        return rgb_img
    scale = min(float(max_w) / float(w), float(max_h) / float(h), 1.0)
    if scale >= 0.999:
        return rgb_img
    new_w = max(28, int(round(w * scale)))
    new_h = max(28, int(round(h * scale)))
    return rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter wrapping a frozen nn.Linear without peft dependency."""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        fp16_guards_enabled: bool = True,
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
        self.fp16_guards_enabled = bool(fp16_guards_enabled)
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        dev = getattr(getattr(base_layer, "weight", None), "device", torch.device("cpu"))
        self.lora_A = nn.Linear(in_features, self.r, bias=False).to(device=dev, dtype=torch.float32)
        self.lora_B = nn.Linear(self.r, out_features, bias=False).to(device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_safe = (
            _sanitize_fp16(x, max_abs=32768.0)
            if (self.fp16_guards_enabled and x.dtype == torch.float16)
            else x
        )
        base_out = self.base_layer(x_safe)
        lora_in = self.lora_dropout(x_safe.to(dtype=self.lora_A.weight.dtype))
        lora_delta = self.lora_B(self.lora_A(lora_in)) * self.scaling
        return base_out + lora_delta.to(dtype=base_out.dtype)


def _resolve_decoder_layers(backbone: nn.Module) -> Optional[nn.ModuleList]:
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


def _resolve_visual_modules(backbone: nn.Module) -> List[nn.Module]:
    found: List[nn.Module] = []
    seen_ids: set = set()
    for path in (("model", "visual"), ("visual",), ("model", "vision_tower"), ("vision_tower",)):
        cur: Any = backbone
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.Module) and id(cur) not in seen_ids:
            seen_ids.add(id(cur))
            found.append(cur)
    return found


def _apply_transformers_compat_shims(Qwen2_5_VLForConditionalGenerationWithPointer: Any) -> None:
    """Patches transformers v4/v5 attribute & conversion differences for GUI-Actor."""
    if not hasattr(Qwen2_5_VLForConditionalGenerationWithPointer, "visual"):
        def _get_visual(self):
            mods = self.__dict__.get("_modules", {})
            if "visual" in mods:
                return mods["visual"]
            model_mod = mods.get("model") or self.__dict__.get("model")
            if model_mod is not None and hasattr(model_mod, "visual"):
                return model_mod.visual
            return self.__dict__.get("_visual")

        def _set_visual(self, val):
            mods = self.__dict__.get("_modules", {})
            model_mod = mods.get("model") or self.__dict__.get("model")
            if model_mod is not None and hasattr(model_mod, "visual"):
                self.__dict__["_visual"] = val
            elif isinstance(val, nn.Module):
                nn.Module.__setattr__(self, "visual", val)
            else:
                self.__dict__["_visual"] = val

        def _del_visual(self):
            mods = self.__dict__.get("_modules", {})
            if "visual" in mods:
                nn.Module.__delattr__(self, "visual")
            else:
                self.__dict__.pop("_visual", None)

        Qwen2_5_VLForConditionalGenerationWithPointer.visual = property(_get_visual, _set_visual, _del_visual)

    Qwen2_5_VLForConditionalGenerationWithPointer.is_custom_code = classmethod(lambda cls: False)

    try:
        try:
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
        except ImportError:
            from transformers import Qwen2_5_VLModel

        def _make_lm_forwarder(attr_name: str):
            def _getter(self):
                mods = self.__dict__.get("_modules", {})
                if attr_name in mods:
                    return mods[attr_name]
                lm = mods.get("language_model")
                if lm is not None:
                    return getattr(lm, attr_name)
                raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr_name}'")

            def _setter(self, val):
                nn.Module.__setattr__(self, attr_name, val)

            def _deleter(self):
                nn.Module.__delattr__(self, attr_name)

            return property(_getter, _setter, _deleter)

        for _attr in ("embed_tokens", "layers", "norm"):
            if not hasattr(Qwen2_5_VLModel, _attr):
                setattr(Qwen2_5_VLModel, _attr, _make_lm_forwarder(_attr))
    except Exception:
        pass

    try:
        import transformers.conversion_mapping as cm
        import transformers.modeling_utils as mu

        if hasattr(cm, "USER_REGISTERED_MAPPINGS"):
            cm.USER_REGISTERED_MAPPINGS.add("Qwen2_5_VLForConditionalGenerationWithPointer")
            cm.USER_REGISTERED_MAPPINGS.add("qwen2_5_vl")

        orig_get_mapping = getattr(cm, "get_model_conversion_mapping", None)
        if orig_get_mapping is not None and not getattr(orig_get_mapping, "_avcs_patched", False):
            def custom_get_model_conversion_mapping(model, key_mapping=None, hf_quantizer=None, add_legacy=True):
                conversions = orig_get_mapping(model, key_mapping, hf_quantizer, add_legacy)
                has_lm_rename = any(getattr(c, "target_patterns", None) == "model.language_model" for c in conversions)
                if not has_lm_rename and (
                    "Qwen" in type(model).__name__
                    or getattr(getattr(model, "config", None), "model_type", "") == "qwen2_5_vl"
                ):
                    conversions.extend([
                        cm.WeightRenaming(source_patterns=r"^visual", target_patterns="model.visual"),
                        cm.WeightRenaming(
                            source_patterns=r"^model(?!\.(language_model|visual))",
                            target_patterns="model.language_model",
                        ),
                    ])
                return conversions

            custom_get_model_conversion_mapping._avcs_patched = True  # type: ignore[attr-defined]
            cm.get_model_conversion_mapping = custom_get_model_conversion_mapping
            mu.get_model_conversion_mapping = custom_get_model_conversion_mapping

        if hasattr(cm, "register_checkpoint_conversion_mapping"):
            cm.register_checkpoint_conversion_mapping(
                "Qwen2_5_VLForConditionalGenerationWithPointer",
                [
                    cm.WeightRenaming(source_patterns=r"^visual", target_patterns="model.visual"),
                    cm.WeightRenaming(
                        source_patterns=r"^model(?!\.(language_model|visual))",
                        target_patterns="model.language_model",
                    ),
                ],
                overwrite=True,
            )
    except Exception:
        pass

    try:
        try:
            from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
        except ImportError:
            from transformers import Qwen2_5_VLConfig

        if not hasattr(Qwen2_5_VLConfig, "hidden_size"):
            Qwen2_5_VLConfig.hidden_size = property(
                lambda self: self.text_config.hidden_size if hasattr(self, "text_config") else self.__dict__.get("hidden_size", 2048),
                lambda self, val: self.__dict__.__setitem__("hidden_size", val),
            )
        if not hasattr(Qwen2_5_VLConfig, "vocab_size"):
            Qwen2_5_VLConfig.vocab_size = property(
                lambda self: self.text_config.vocab_size if hasattr(self, "text_config") else self.__dict__.get("vocab_size", 152064),
                lambda self, val: self.__dict__.__setitem__("vocab_size", val),
            )
        _orig_getattr = getattr(Qwen2_5_VLConfig, "__getattr__", None)
        if not getattr(_orig_getattr, "_avcs_patched", False):
            def _qwen_getattr(self, item):
                if item != "text_config" and hasattr(self, "text_config") and hasattr(self.text_config, item):
                    return getattr(self.text_config, item)
                if _orig_getattr is not None:
                    return _orig_getattr(self, item)
                raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

            _qwen_getattr._avcs_patched = True  # type: ignore[attr-defined]
            Qwen2_5_VLConfig.__getattr__ = _qwen_getattr
    except Exception:
        pass


def _attach_instance_compat_shims(ms_model: Any) -> None:
    """Normalizes BaseModelOutputWithPooling / rope / cache attributes on an instance."""
    if hasattr(ms_model, "visual") and hasattr(ms_model.visual, "forward"):
        orig_visual_forward = ms_model.visual.forward
        if not getattr(orig_visual_forward, "_avcs_wrapped", False):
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
                if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                    return out[0]
                return out

            safe_visual_forward._avcs_wrapped = True  # type: ignore[attr-defined]
            ms_model.visual.forward = safe_visual_forward
            if hasattr(ms_model, "model") and hasattr(ms_model.model, "visual"):
                ms_model.model.visual.forward = safe_visual_forward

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


def load_ms_gui_actor_backbone(
    model_name: Optional[str] = None,
    max_pixels: int = 1003520,
    backbone_dtype: str = "auto",
) -> Tuple[Any, Any]:
    """Load the GUI-Actor backbone from local files/cache only.

    Set ``AVCS_GUI_ACTOR_MODEL_PATH`` to a local model directory, or ensure the
    named model is already present in the Hugging Face cache. This function
    never clones source code or downloads model files.
    """
    import types

    model_name = model_name or os.environ.get(
        "AVCS_GUI_ACTOR_MODEL_PATH", "microsoft/GUI-Actor-3B-Qwen2.5-VL"
    )

    try:
        import transformers.trainer
        if not hasattr(transformers.trainer, "ALL_LAYERNORM_LAYERS"):
            try:
                from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
                transformers.trainer.ALL_LAYERNORM_LAYERS = ALL_LAYERNORM_LAYERS
            except Exception:
                transformers.trainer.ALL_LAYERNORM_LAYERS = [nn.LayerNorm]
    except Exception:
        pass

    if "gui_actor.trainer" not in sys.modules:
        mock_trainer = types.ModuleType("gui_actor.trainer")

        def rank0_print(*args: Any, **kwargs: Any) -> None:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(*args, **kwargs)

        mock_trainer.rank0_print = rank0_print  # type: ignore[attr-defined]
        sys.modules["gui_actor.trainer"] = mock_trainer

    try:
        from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer
    except ImportError as import_error:
        repo_local_ref = Path(__file__).resolve().parent.parent.parent / "runs" / "_ref_gui_actor"
        configured_source = os.environ.get("AVCS_GUI_ACTOR_SOURCE_PATH")
        source_candidates = ([Path(configured_source)] if configured_source else []) + [repo_local_ref, Path("/tmp/GUI-Actor")]
        ms_repo_dir = next(
            (candidate for candidate in source_candidates
             if (candidate / "src" / "gui_actor" / "modeling_qwen25vl.py").is_file()),
            None,
        )
        if ms_repo_dir is None:
            raise ImportError(
                "GUI-Actor model code is not installed or staged locally. "
                "Set AVCS_GUI_ACTOR_SOURCE_PATH to a local GUI-Actor repository, "
                "stage it under runs/_ref_gui_actor, or install its gui_actor "
                "package; automatic network cloning is disabled."
            ) from import_error
        ms_src = str(ms_repo_dir / "src")
        if ms_src not in sys.path:
            sys.path.insert(0, ms_src)
        from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer

    _apply_transformers_compat_shims(Qwen2_5_VLForConditionalGenerationWithPointer)

    from transformers import AutoConfig, AutoProcessor
    ms_config = AutoConfig.from_pretrained(model_name, local_files_only=True)
    if not hasattr(ms_config, "hidden_size") and hasattr(ms_config, "text_config"):
        ms_config.hidden_size = ms_config.text_config.hidden_size
    if not getattr(ms_config, "pointer_pad_token_id", None):
        ms_config.pointer_pad_token_id = 151669
    if not getattr(ms_config, "pointer_start_token_id", None):
        ms_config.pointer_start_token_id = 151667
    if not getattr(ms_config, "pointer_end_token_id", None):
        ms_config.pointer_end_token_id = 151668

    ms_processor = AutoProcessor.from_pretrained(model_name, local_files_only=True)
    if max_pixels > 0:
        min_px = min(256 * 28 * 28, int(max_pixels))
        ip = getattr(ms_processor, "image_processor", None)
        if ip is not None:
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = min_px
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = int(max_pixels)
            if hasattr(ip, "size") and isinstance(ip.size, dict):
                ip.size["shortest_edge"] = min_px
                ip.size["longest_edge"] = int(max_pixels)

    dtype = resolve_backbone_dtype(backbone_dtype) if torch.cuda.is_available() else torch.float32
    load_kwargs: Dict[str, Any] = {
        "config": ms_config,
        "torch_dtype": dtype,
        "local_files_only": True,
    }
    if torch.cuda.is_available():
        load_kwargs["attn_implementation"] = "sdpa"
    try:
        ms_model = Qwen2_5_VLForConditionalGenerationWithPointer.from_pretrained(
            model_name,
            **load_kwargs,
        )
    except TypeError:
        load_kwargs.pop("attn_implementation", None)
        ms_model = Qwen2_5_VLForConditionalGenerationWithPointer.from_pretrained(
            model_name,
            **load_kwargs,
        )
    if not getattr(ms_model.config, "pointer_pad_token_id", None):
        ms_model.config.pointer_pad_token_id = 151669
    if not hasattr(ms_model, "rope_deltas"):
        ms_model.rope_deltas = None

    _attach_instance_compat_shims(ms_model)
    return ms_model, ms_processor


def _pil_from_image_item(item: Any) -> Image.Image:
    if isinstance(item, Image.Image):
        return item if item.mode == "RGB" else item.convert("RGB")
    if isinstance(item, torch.Tensor):
        t = item.detach().cpu()
        arr = t.permute(1, 2, 0).numpy()
        if t.dtype != torch.uint8:
            if arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        return img if img.mode == "RGB" else img.convert("RGB")
    if isinstance(item, np.ndarray):
        arr = item
        if arr.dtype != np.uint8:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8) if arr.max() <= 1.0 else arr.clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        return img if img.mode == "RGB" else img.convert("RGB")
    return Image.new("RGB", (1280, 800), color=(128, 128, 128))


def _standardize_pil_batch(images: Any) -> List[Image.Image]:
    if isinstance(images, torch.Tensor):
        if images.dim() == 3:
            return [_pil_from_image_item(images)]
        return [_pil_from_image_item(images[i]) for i in range(images.shape[0])]
    if isinstance(images, (list, tuple)):
        return [_pil_from_image_item(im) for im in images]
    return [_pil_from_image_item(images)]


def build_temporal_residual_head(query_dim: int, backbone_hidden_dim: int) -> nn.Sequential:
    """Builds zero-initialized temporal pointer residual MLP (query_dim -> backbone_hidden_dim)."""
    trh_hidden = max(64, int(query_dim) // 4)
    out_proj = nn.Linear(trh_hidden, int(backbone_hidden_dim), bias=False)
    nn.init.zeros_(out_proj.weight)
    return nn.Sequential(
        nn.Linear(int(query_dim), trh_hidden),
        nn.GELU(),
        out_proj,
    )


class ActionContextFusionHead(nn.Module):
    """Fuses pointer-attended visual features and cursor-to-target geometry into action logits.

    Inputs are strictly runtime-observable and leak-free:
    - attended_vis: (B, backbone_hidden_dim) from attn_probs @ vis_emb
    - geom_vec: (B, 9) = [tx, ty, cpx, cpy, dx, dy, dist, peak_prob, norm_entropy]

    The final projection is zero-initialized so enabling this module preserves
    baseline step-0 predictions exactly while giving ParallelActionHeads visual
    target appearance + cursor distance to distinguish move/click/drag/wait/stop.
    """

    GEOM_DIM = 9

    def __init__(self, backbone_hidden_dim: int, query_dim: int) -> None:
        super().__init__()
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(int(backbone_hidden_dim)),
            nn.Linear(int(backbone_hidden_dim), int(query_dim)),
            nn.GELU(),
        )
        self.geom_proj = nn.Sequential(
            nn.Linear(self.GEOM_DIM, int(query_dim) // 2),
            nn.GELU(),
            nn.Linear(int(query_dim) // 2, int(query_dim)),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(int(query_dim) * 2),
            nn.Linear(int(query_dim) * 2, int(query_dim)),
            nn.GELU(),
            nn.Linear(int(query_dim), int(query_dim)),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, attended_vis: torch.Tensor, geom_vec: torch.Tensor) -> torch.Tensor:
        v_feat = self.vis_proj(attended_vis.float())
        g_feat = self.geom_proj(geom_vec.float())
        return self.out_proj(torch.cat([v_feat, g_feat], dim=-1))


class _DryVisionHead(nn.Module):
    """Lightweight mock pointer head matching VisionHead_MultiPatch forward contract."""

    def __init__(self, d_model: int = 2048, hidden_dim: int = 256) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_enc = nn.Linear(d_model, hidden_dim)
        self.proj_dec = nn.Linear(d_model, hidden_dim)

    def forward(
        self,
        hidden_state_enc: torch.Tensor,
        hidden_state_dec: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        enc = self.proj_enc(hidden_state_enc)
        dec = self.proj_dec(hidden_state_dec)
        logits = torch.matmul(dec, enc.transpose(0, 1)) / math.sqrt(enc.shape[-1])
        attn = F.softmax(logits, dim=-1)
        return attn, None


class PatchLocalOffsetHead(nn.Module):
    """Predict a normalized within-patch action point from visual and query features."""

    def __init__(self, hidden_dim: int, feature_dim: int = 16, bottleneck_dim: int = 32) -> None:
        super().__init__()
        self.visual_proj = nn.Linear(hidden_dim, feature_dim, bias=False)
        self.query_proj = nn.Linear(hidden_dim, feature_dim, bias=False)
        self.proj = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, 2),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, visual_features: torch.Tensor, pointer_query: torch.Tensor) -> torch.Tensor:
        if visual_features.dim() != 2 or pointer_query.dim() != 1:
            raise ValueError("expected visual_features (K,H) and pointer_query (H,)")
        query = pointer_query.unsqueeze(0).expand(visual_features.shape[0], -1)
        features = torch.cat(
            (self.visual_proj(visual_features.float()), self.query_proj(query.float())), dim=-1
        )
        return 0.5 * torch.tanh(self.proj(features))


def _smart_resize_for_qwen25vl(
    img: Image.Image,
    min_pixels: int,
    max_pixels: int,
    factor: int = 28,
) -> Image.Image:
    """Resize PIL image preserving aspect ratio to satisfy [min_pixels, max_pixels] on a `factor` grid.

    Protects against transformers v5 image-processor changes that ignore mutating
    `ip.max_pixels` / `ip.size["longest_edge"]` after construction (which otherwise
    sends full 1920x1200 = 2,967 visual tokens regardless of `max_pixels`).
    """
    w, h = img.size
    if w <= 0 or h <= 0 or max_pixels <= 0:
        return img
    if w * h <= max_pixels and w * h >= min_pixels and (w % factor == 0) and (h % factor == 0):
        return img
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / float(max_pixels))
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif min_pixels > 0 and h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (h * w))
        h_bar = max(factor, math.ceil(h * beta / factor) * factor)
        w_bar = max(factor, math.ceil(w * beta / factor) * factor)
    while h_bar * w_bar > max_pixels and (h_bar > factor or w_bar > factor):
        if w_bar >= h_bar and w_bar > factor:
            w_bar -= factor
        elif h_bar > factor:
            h_bar -= factor
        else:
            break
    if (w_bar, h_bar) == (w, h):
        return img
    return img.resize((w_bar, h_bar), Image.Resampling.BICUBIC)


def prepare_qwen25vl_inputs(
    processor: Any,
    pil_images: List[Image.Image],
    batch_queries: List[str],
    max_pixels: int = 0,
) -> Dict[str, Any]:
    """Build Qwen2.5-VL processor inputs without requiring torchvision."""
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        process_vision_info = None

    if max_pixels > 0 and max_pixels < 28 * 28:
        raise ValueError(f"max_pixels must be 0 (uncapped) or >= {28 * 28}, got {max_pixels}")
    min_px = 0
    if max_pixels > 0:
        min_px = min(256 * 28 * 28, max(28 * 28, int(max_pixels) // 2))
        ip = getattr(processor, "image_processor", None)
        if ip is not None:
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = min_px
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = int(max_pixels)
            if isinstance(getattr(ip, "size", None), dict):
                ip.size["shortest_edge"] = min_px
                ip.size["longest_edge"] = int(max_pixels)
    else:
        # Explicitly restore high uncapped budget & zero min_pixels so earlier capped calls do not leak.
        uncapped_max = 16384 * 28 * 28
        ip = getattr(processor, "image_processor", None)
        if ip is not None:
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = 0
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = uncapped_max
            if isinstance(getattr(ip, "size", None), dict):
                ip.size["shortest_edge"] = 0
                ip.size["longest_edge"] = uncapped_max

    sized_images = (
        [_smart_resize_for_qwen25vl(im, min_px, int(max_pixels), factor=28) for im in pil_images]
        if max_pixels > 0
        else list(pil_images)
    )

    texts: List[str] = []
    image_inputs_all: List[Any] = []
    for img, instr in zip(sized_images, batch_queries):
        img_entry: Dict[str, Any] = {"type": "image", "image": img}
        if max_pixels > 0:
            img_entry["min_pixels"] = min_px
            img_entry["max_pixels"] = int(max_pixels)
        conv = [
            {"role": "system", "content": [{"type": "text", "text": MS_GUI_ACTOR_SYSTEM_PROMPT}]},
            {"role": "user", "content": [img_entry, {"type": "text", "text": instr}]},
        ]
        txt = processor.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=False,
            chat_template=MS_GUI_ACTOR_CHAT_TEMPLATE,
        )
        texts.append(txt + MS_POINTER_ASSISTANT_PREFIX)
        if process_vision_info is not None:
            imgs_i, _ = process_vision_info(conv)
            if imgs_i:
                image_inputs_all.extend(imgs_i)

    return processor(
        text=texts,
        images=image_inputs_all if image_inputs_all else sized_images,
        padding=True,
        return_tensors="pt",
    )


def extract_visual_token_ranges(
    input_ids_row: torch.Tensor,
    image_token_id: int,
) -> List[Tuple[int, int]]:
    """Return ordered contiguous ``[start, end)`` spans of ``image_token_id`` in one sequence.

    Accepts a 1D tensor ``(T,)`` or a single-sample 2D tensor ``(1, T)``.
    """
    if input_ids_row.ndim == 2:
        if input_ids_row.shape[0] != 1:
            raise ValueError(
                f"extract_visual_token_ranges expects shape (T,) or (1, T), got {tuple(input_ids_row.shape)}"
            )
        row = input_ids_row[0]
    elif input_ids_row.ndim == 1:
        row = input_ids_row
    else:
        raise ValueError(
            f"extract_visual_token_ranges expects 1D or (1, T) tensor, got {tuple(input_ids_row.shape)}"
        )

    positions = torch.nonzero(row == int(image_token_id), as_tuple=False).squeeze(-1).tolist()
    if not positions:
        return []

    ranges: List[Tuple[int, int]] = []
    start = int(positions[0])
    prev = start
    for pos in positions[1:]:
        p = int(pos)
        if p == prev + 1:
            prev = p
        else:
            ranges.append((start, prev + 1))
            start = p
            prev = p
    ranges.append((start, prev + 1))
    return ranges


def prepare_qwen25vl_video_inputs(
    processor: Any,
    frame_clips: Sequence[Sequence[Image.Image]],
    batch_queries: Sequence[str],
    *,
    max_pixels: int = 0,
    history_max_pixels: int = 0,
    add_vision_id: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build multi-frame Qwen2.5-VL inputs using distinct ``<|image_pad|>`` slots.

    Unlike ``<|video_pad|>``, separate ``<|image_pad|>`` blocks avoid Qwen2.5-VL's
    temporal Conv3d merge across frames so the latest frame remains unmerged and
    exact ``(start, end)`` spans can feed both latest-frame pointer anchoring and
    ``GUIKVCompressor`` historical pruning.

    By default ``history_max_pixels=0`` preserves full ``max_pixels`` (or uncapped
    resolution when ``max_pixels=0``) across every frame in the clip.
    """
    if not frame_clips:
        raise ValueError("frame_clips must be non-empty")
    if len(batch_queries) != len(frame_clips):
        raise ValueError(
            f"batch_queries length ({len(batch_queries)}) must match frame_clips ({len(frame_clips)})"
        )
    if max_pixels < 0 or history_max_pixels < 0:
        raise ValueError("max_pixels and history_max_pixels must be >= 0")
    if 0 < max_pixels < 28 * 28:
        raise ValueError(f"max_pixels must be 0 or >= {28 * 28}, got {max_pixels}")
    if 0 < history_max_pixels < 28 * 28:
        raise ValueError(f"history_max_pixels must be 0 or >= {28 * 28}, got {history_max_pixels}")

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        process_vision_info = None

    normalized_clips: List[List[Image.Image]] = []
    for idx, clip in enumerate(frame_clips):
        if isinstance(clip, (Image.Image, str, bytes)) or not clip:
            raise ValueError(f"frame_clips[{idx}] must be a non-empty sequence of PIL images")
        normalized_clips.append(list(clip))

    cur_max_px = int(max_pixels)
    hist_max_px = int(history_max_pixels) if history_max_pixels > 0 else cur_max_px
    cur_min_px = min(256 * 28 * 28, max(28 * 28, cur_max_px // 2)) if cur_max_px > 0 else 0
    hist_min_px = min(256 * 28 * 28, max(28 * 28, hist_max_px // 2)) if hist_max_px > 0 else 0
    uncapped_max = 16384 * 28 * 28

    ip = getattr(processor, "image_processor", None)
    if ip is not None:
        if cur_max_px > 0 or hist_max_px > 0:
            active_mins = [m for m in (cur_min_px, hist_min_px) if m > 0]
            ip_min = min(active_mins) if active_mins else 0
            ip_max = max(cur_max_px, hist_max_px) if (cur_max_px > 0 and hist_max_px > 0) else uncapped_max
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = ip_min
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = ip_max
            if isinstance(getattr(ip, "size", None), dict):
                if ip_min > 0:
                    ip.size["shortest_edge"] = ip_min
                ip.size["longest_edge"] = ip_max
        else:
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = 0
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = uncapped_max
            if isinstance(getattr(ip, "size", None), dict):
                ip.size["shortest_edge"] = 0
                ip.size["longest_edge"] = uncapped_max

    use_vision_id = (
        any(len(c) > 1 for c in normalized_clips) if add_vision_id is None else bool(add_vision_id)
    )
    texts: List[str] = []
    flat_sized_images: List[Image.Image] = []
    image_inputs_all: List[Any] = []
    clip_frame_counts: List[int] = []

    for clip, instr in zip(normalized_clips, batch_queries):
        clip_frame_counts.append(len(clip))
        content_items: List[Dict[str, Any]] = []
        last_idx = len(clip) - 1
        for f_idx, raw_img in enumerate(clip):
            is_latest = f_idx == last_idx
            frame_max = cur_max_px if is_latest else hist_max_px
            frame_min = cur_min_px if is_latest else hist_min_px
            sized_img = (
                _smart_resize_for_qwen25vl(raw_img, frame_min, frame_max, factor=28)
                if frame_max > 0
                else raw_img
            )
            flat_sized_images.append(sized_img)
            img_entry: Dict[str, Any] = {"type": "image", "image": sized_img}
            if frame_max > 0:
                img_entry["min_pixels"] = frame_min
                img_entry["max_pixels"] = frame_max
            content_items.append(img_entry)
        content_items.append({"type": "text", "text": instr})
        conv = [
            {"role": "system", "content": [{"type": "text", "text": MS_GUI_ACTOR_SYSTEM_PROMPT}]},
            {"role": "user", "content": content_items},
        ]
        template_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
            "chat_template": MS_GUI_ACTOR_CHAT_TEMPLATE,
        }
        if use_vision_id:
            template_kwargs["add_vision_id"] = True
        txt = processor.apply_chat_template(conv, **template_kwargs)
        texts.append(txt + MS_POINTER_ASSISTANT_PREFIX)
        if process_vision_info is not None:
            imgs_i, _ = process_vision_info(conv)
            if imgs_i:
                image_inputs_all.extend(imgs_i)

    out = processor(
        text=texts,
        images=image_inputs_all if image_inputs_all else flat_sized_images,
        padding=True,
        return_tensors="pt",
    )
    out["clip_frame_counts"] = clip_frame_counts
    return out


def select_latest_frame_patches(
    visual_indices_row: torch.Tensor,
    image_grid_thw_frames: torch.Tensor,
    merge_size: int = 2,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Isolate strictly the latest frame's visual token indices and ``(gh, gw)`` grid.

    Fails closed if patch grids are non-divisible by ``merge_size``, if the latest
    frame is temporally merged (``t != 1``), if indices are unsorted, or if the
    total expected token count does not match ``visual_indices_row.numel()``.
    """
    if visual_indices_row.ndim != 1:
        raise ValueError(
            f"visual_indices_row must be 1D, got shape {tuple(visual_indices_row.shape)}"
        )
    if merge_size < 1:
        raise ValueError(f"merge_size must be >= 1, got {merge_size}")
    if visual_indices_row.numel() > 1 and not bool((visual_indices_row[1:] > visual_indices_row[:-1]).all()):
        raise ValueError("visual_indices_row must be strictly increasing")

    grid_t = torch.as_tensor(image_grid_thw_frames)
    if grid_t.ndim == 1:
        grid_t = grid_t.unsqueeze(0)
    if grid_t.ndim != 2 or grid_t.shape[0] < 1 or grid_t.shape[1] != 3:
        raise ValueError(
            f"image_grid_thw_frames must have shape (3,) or (N, 3), got {tuple(grid_t.shape)}"
        )

    total_expected = 0
    last_count = 0
    last_hw = (0, 0)
    last_t = 0
    m = int(merge_size)
    for row_idx in range(int(grid_t.shape[0])):
        t_val = int(grid_t[row_idx, 0].item())
        h_val = int(grid_t[row_idx, 1].item())
        w_val = int(grid_t[row_idx, 2].item())
        if t_val < 1 or h_val < m or w_val < m:
            raise ValueError(f"Invalid image_grid_thw row {(t_val, h_val, w_val)} for merge_size={m}")
        if h_val % m != 0 or w_val % m != 0:
            raise ValueError(
                f"image_grid_thw spatial dims {(h_val, w_val)} must be divisible by merge_size={m}"
            )
        gh = h_val // m
        gw = w_val // m
        count = t_val * gh * gw
        total_expected += count
        last_t = t_val
        last_count = count
        last_hw = (gh, gw)

    if last_t != 1:
        raise ValueError(
            f"Latest frame must not be temporally merged (expected t=1, got t={last_t})"
        )
    if total_expected != int(visual_indices_row.numel()):
        raise ValueError(
            f"Visual token count mismatch: image_grid_thw expects {total_expected}, "
            f"found {int(visual_indices_row.numel())}"
        )

    return visual_indices_row[-last_count:], last_hw


def compress_multiframe_context_kv(
    past_key_values: Any,
    visual_ranges: Sequence[Tuple[int, int]],
    compressor: Optional[GUIKVCompressor] = None,
    *,
    hidden_norms: Optional[Sequence[torch.Tensor]] = None,
    protect_latest_frame: bool = True,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], GUIKVStats]:
    """Compress historical frames in a multi-frame KV cache via ``GUIKVCompressor``.

    When ``protect_latest_frame=True`` (default), the latest frame's visual span
    remains in ``visual_ranges`` as the temporal novelty anchor while retaining
    100% of its KV tokens verbatim, without mutating ``compressor`` or cache inputs.
    """
    if compressor is None:
        active_comp = GUIKVCompressor(latest_frame_keep_ratio=1.0 if protect_latest_frame else 0.85)
    elif protect_latest_frame and compressor.latest_frame_keep_ratio < 1.0:
        active_comp = GUIKVCompressor(
            keep_ratio=compressor.keep_ratio,
            spatial_weight=compressor.spatial_weight,
            temporal_weight=compressor.temporal_weight,
            min_visual_per_frame=compressor.min_visual_per_frame,
            latest_frame_keep_ratio=1.0,
            eps=compressor.eps,
        )
    else:
        active_comp = compressor
    return active_comp.compress(past_key_values, visual_ranges, hidden_norms=hidden_norms)


class MSGUIActorSinglePassVLA(nn.Module):
    """Single-pass (0-generate) GUI-Actor-3B + AVCS ParallelActionHeads VLA.

    Produces pointer probabilities & connected-region coordinates without calling
    `model.generate()` or `lm_head`, and feeds the `<|pointer_pad|>` decoder
    state into `ParallelActionHeads` for all 10 Windows OS primitives.
    """

    def __init__(
        self,
        model_name: str = "microsoft/GUI-Actor-3B-Qwen2.5-VL",
        max_pixels: int = 1003520,
        backbone_dtype: str = "auto",
        query_dim: int = 512,
        backbone_hidden_dim: int = 2048,
        lora_layers: int = 0,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        train_pointer_head: bool = True,
        enable_rolling_kv: bool = False,
        enable_flow_drag: bool = False,
        max_history_steps: int = 16,
        dry_run: bool = False,
        enable_token_pruning: bool = False,
        train_token_pruner: bool = False,
        target_token_budget: int = 400,
        min_token_budget: int = 64,
        type_text_burst_decoder: Optional[Any] = None,
        conditional_drag_inference: bool = False,
        enable_action_context_fusion: bool = False,
        detach_action_from_backbone: bool = False,
        memory_recency_decay: float = 1.0,
        temporal_residual_decay: float = 1.0,
        enable_fp16_guards: Optional[bool] = None,
        enable_static_prefix_cache: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.max_pixels = int(max_pixels)
        self.backbone_dtype = backbone_dtype
        self.query_dim = int(query_dim)
        self.backbone_hidden_dim = int(backbone_hidden_dim)
        self.enable_rolling_kv = bool(enable_rolling_kv)
        self.enable_flow_drag = bool(enable_flow_drag)
        self.enable_action_context_fusion = bool(enable_action_context_fusion)
        self.detach_action_from_backbone = bool(detach_action_from_backbone)
        self.memory_recency_decay = float(memory_recency_decay)
        self.temporal_residual_decay = float(temporal_residual_decay)
        if not 0.0 < self.temporal_residual_decay <= 1.0:
            raise ValueError(
                f"temporal_residual_decay must be in (0, 1], got {temporal_residual_decay}"
            )
        self.enable_fp16_guards = resolve_fp16_guards_enabled(enable_fp16_guards)
        if enable_static_prefix_cache is None:
            raw_pc = os.environ.get("AVCS_STATIC_PREFIX_CACHE", "").strip().lower()
            self.enable_static_prefix_cache = raw_pc in ("1", "true", "on", "yes")
        else:
            self.enable_static_prefix_cache = bool(enable_static_prefix_cache)
        self._static_prefix_ids: Optional[Tuple[int, ...]] = None
        self._static_prefix_kv: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None
        self._static_prefix_uses_dynamic_cache: bool = False
        self.static_prefix_cache_hits: int = 0
        self.static_prefix_cache_misses: int = 0
        self._patch_coords_cache: "OrderedDict[Tuple[int, int, str], torch.Tensor]" = OrderedDict()
        if not 0.0 < self.memory_recency_decay <= 1.0:
            raise ValueError(f"memory_recency_decay must be in (0, 1], got {memory_recency_decay}")
        self.conditional_drag_inference = conditional_drag_inference
        self.max_history_steps = int(max_history_steps)
        self.dry_run = bool(dry_run)
        self.lora_config: Optional[Dict[str, Any]] = None
        self.generate_calls = 0
        self.enable_token_pruning = bool(enable_token_pruning)
        self.train_token_pruner = bool(train_token_pruner)
        self.target_token_budget = max(1, int(target_token_budget))
        self.min_token_budget = max(1, int(min_token_budget))
        self.token_pruner_weights_loaded = False
        self.token_pruner = (
            ShowUITokenPruner(
                in_dim=self.backbone_hidden_dim,
                target_budget=self.target_token_budget,
                min_budget=self.min_token_budget,
                enabled=self.enable_token_pruning,
                trained=self.token_pruner_weights_loaded,
                train_enabled=self.train_token_pruner,
            )
            if (self.enable_token_pruning or self.train_token_pruner)
            else None
        )
        self.type_text_burst = ConditionalTypeTextBurst(type_text_burst_decoder)

        if dry_run:
            self.backbone = nn.Module()
            self.backbone.multi_patch_pointer_head = _DryVisionHead(backbone_hidden_dim, min(256, query_dim))
            self.dry_img_proj = nn.Linear(3, backbone_hidden_dim)
            self.dry_q_emb = nn.Embedding(4096, backbone_hidden_dim)
            if not train_pointer_head:
                for mod_frozen in (self.backbone.multi_patch_pointer_head, self.dry_img_proj, self.dry_q_emb):
                    for p in mod_frozen.parameters():
                        p.requires_grad = False
                self.backbone.multi_patch_pointer_head.eval()
            self.processor = None
        else:
            self.backbone, self.processor = load_ms_gui_actor_backbone(
                model_name=model_name,
                max_pixels=self.max_pixels,
                backbone_dtype=backbone_dtype,
            )
            self.backbone_hidden_dim = int(getattr(self.backbone.config, "hidden_size", backbone_hidden_dim))
            for p in self.backbone.parameters():
                p.requires_grad = False
            if hasattr(self.backbone, "multi_patch_pointer_head"):
                # Keep trainable pointer head in FP32 so AdamW (eps=1e-8 -> 0 in FP16)
                # and variable-length QK^T/softmax never overflow or corrupt weights.
                self.backbone.multi_patch_pointer_head.float()
                if train_pointer_head:
                    for p in self.backbone.multi_patch_pointer_head.parameters():
                        p.requires_grad = True
            has_fp16_backbone = any(
                p.dtype == torch.float16
                for n, p in self.backbone.named_parameters()
                if not n.startswith("multi_patch_pointer_head.")
            )
            if has_fp16_backbone and self.enable_fp16_guards:
                n_guards = install_fp16_overflow_guards(self.backbone, max_abs=32768.0)
                logger.info(
                    "Installed %d FP16 overflow clamp hooks (+/-32768) across frozen GUI-Actor-3B backbone.",
                    n_guards,
                )
                print(
                    f"[GUI-ACTOR-3B] Installed {n_guards} FP16 overflow clamp hooks (+/-32768) "
                    "across frozen Qwen2.5-VL backbone; multi_patch_pointer_head pinned to float32.",
                    flush=True,
                )
            elif has_fp16_backbone:
                logger.warning(
                    "FP16 overflow clamp hooks disabled (enable_fp16_guards=False / AVCS_FP16_GUARDS=0)."
                )
            self.backbone.eval()
            if type_text_burst_decoder is None:
                # Reuse this same local VLA's language model for text payloads.
                # This path is reached only after the action head selects type_text.
                self.type_text_burst = ConditionalTypeTextBurst(self._decode_local_type_text_burst)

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
        if not bool(train_pointer_head):
            for p in self.subpixel_offset_head.parameters():
                p.requires_grad = False
            self.subpixel_offset_head.eval()
        self.rolling_memory: Optional[RollingKVMemory] = None
        self.prev_action_embed: Optional[nn.Embedding] = None
        self.cursor_proj: Optional[nn.Linear] = None
        if self.enable_rolling_kv:
            self.rolling_memory = RollingKVMemory(
                feat_dim=self.query_dim,
                context_dim=self.query_dim,
                max_history_steps=self.max_history_steps,
                recency_decay=self.memory_recency_decay,
            )
            self.prev_action_embed = nn.Embedding(len(ACTION_VOCAB_10) + 1, self.query_dim)
            nn.init.normal_(self.prev_action_embed.weight, std=0.02)
            self.cursor_proj = nn.Linear(2, self.query_dim)
            nn.init.normal_(self.cursor_proj.weight, std=0.02)
            nn.init.zeros_(self.cursor_proj.bias)
        self.drag_expert: Optional[FlowMatchingDragExpert] = (
            FlowMatchingDragExpert(
                cond_dim=self.query_dim,
                hidden_dim=min(256, max(128, self.query_dim // 2)),
                trajectory_points=16,
            )
            if self.enable_flow_drag
            else None
        )

        self.action_context_fusion: Optional[ActionContextFusionHead] = (
            ActionContextFusionHead(
                backbone_hidden_dim=self.backbone_hidden_dim,
                query_dim=self.query_dim,
            )
            if self.enable_action_context_fusion
            else None
        )

        # Temporal residual head: projects last-N RollingKVMemory step summaries
        # (query_dim) into pointer query space (backbone_hidden_dim) BEFORE
        # multi_patch_pointer_head. Zero-init output projection + empty-memory bypass
        # ensures step=0 residual=0 so 73.00% Showdown parity is preserved bit-for-bit
        # both before and after Stage 2 training.
        # Prefix "temporal_residual_head." is outside "backbone." -> saved in Stage 2 adapter_state.
        self.temporal_residual_head: Optional[nn.Sequential] = (
            build_temporal_residual_head(self.query_dim, self.backbone_hidden_dim)
            if self.enable_rolling_kv
            else None
        )
        self.register_load_state_dict_post_hook(lambda mod, _inc: mod.clear_static_prefix_cache())

        if int(lora_layers) > 0 and not dry_run:
            self.enable_lora(
                lora_layers=int(lora_layers),
                r=int(lora_r),
                lora_alpha=float(lora_alpha),
                lora_dropout=float(lora_dropout),
            )

    def _sync_token_pruner_state(self) -> None:
        """Synchronize fail-closed pruner gates with model flags and loaded weights."""
        if self.token_pruner is None:
            return
        self.token_pruner.enabled = self.enable_token_pruning
        self.token_pruner.trained = self.token_pruner_weights_loaded
        self.token_pruner.train_enabled = self.train_token_pruner

    def enable_lora(
        self,
        lora_layers: int = 8,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
    ) -> int:
        if self.dry_run or lora_layers <= 0:
            return 0

        layers = _resolve_decoder_layers(self.backbone)
        if not layers:
            return 0

        for vis in _resolve_visual_modules(self.backbone):
            for p in vis.parameters():
                p.requires_grad = False

        n_total = len(layers)
        start_idx = max(0, n_total - int(lora_layers))
        wrapped = 0
        target_names = ("q_proj", "k_proj", "v_proj", "o_proj")
        for layer_idx in range(start_idx, n_total):
            blk = layers[layer_idx]
            attn = getattr(blk, "self_attn", getattr(blk, "attn", None))
            if attn is None:
                continue
            for proj_name in target_names:
                proj = getattr(attn, proj_name, None)
                if isinstance(proj, nn.Linear):
                    setattr(
                        attn,
                        proj_name,
                        LoRALinear(
                            proj,
                            r=r,
                            lora_alpha=lora_alpha,
                            lora_dropout=lora_dropout,
                            fp16_guards_enabled=self.enable_fp16_guards,
                        ),
                    )
                    wrapped += 1
        self.lora_config = {
            "lora_layers": int(lora_layers),
            "r": int(r),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
        }
        if wrapped > 0 and torch.cuda.is_available():
            import torch.utils.checkpoint as grad_checkpoint

            for offset, lora_block in enumerate(layers[start_idx:]):
                if getattr(lora_block, "_lora_ckpt_wrapped", False):
                    continue
                orig_lora_fwd = lora_block.forward
                is_boundary = offset == 0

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
                        return grad_checkpoint.checkpoint(_orig, *args, use_reentrant=False, **kwargs)
                    return _orig(*args, **kwargs)

                lora_block.forward = _checkpointed_lora_forward  # type: ignore[method-assign]
                setattr(lora_block, "_lora_ckpt_wrapped", True)
        return wrapped

    def merge_lora_weights(self) -> int:
        """Folds all LoRALinear adapters directly into frozen base Linear weights for zero inference overhead."""
        if self.dry_run or self.backbone is None:
            return 0
        layers = _resolve_decoder_layers(self.backbone)
        if not layers:
            return 0
        merged = 0
        target_names = ("q_proj", "k_proj", "v_proj", "o_proj")
        with torch.no_grad():
            for blk in layers:
                attn = getattr(blk, "self_attn", getattr(blk, "attn", None))
                if attn is None:
                    continue
                for proj_name in target_names:
                    proj = getattr(attn, proj_name, None)
                    if isinstance(proj, LoRALinear):
                        base = proj.base_layer
                        delta = torch.matmul(proj.lora_B.weight, proj.lora_A.weight) * float(proj.scaling)
                        base.weight.data.add_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
                        base.requires_grad_(False)
                        setattr(attn, proj_name, base)
                        merged += 1
        if merged > 0:
            self.lora_config = None
            self.clear_static_prefix_cache()
        return merged

    def clear_static_prefix_cache(self) -> None:
        """Invalidate cached static system-prompt KV states."""
        self._static_prefix_ids = None
        self._static_prefix_kv = None
        self._static_prefix_uses_dynamic_cache = False

    @staticmethod
    def _extract_legacy_kv(past_kv: Any) -> Tuple[Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]], bool]:
        """Extract immutable cloned `(k, v)` pairs from transformers v4/v5 DynamicCache or legacy tuple."""
        if past_kv is None:
            return None, False
        is_dynamic = False
        legacy: Any = None
        if hasattr(past_kv, "to_legacy_cache"):
            legacy = past_kv.to_legacy_cache()
            is_dynamic = True
        elif hasattr(past_kv, "layers") and isinstance(getattr(past_kv, "layers"), (list, tuple)):
            # transformers >= 5.x DynamicCache stores per-layer objects with `.keys` / `.values`
            extracted_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for layer in past_kv.layers:
                k = getattr(layer, "keys", None)
                v = getattr(layer, "values", None)
                if not (torch.is_tensor(k) and torch.is_tensor(v)):
                    return None, False
                extracted_layers.append((k, v))
            legacy = extracted_layers
            is_dynamic = True
        elif hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
            kc = getattr(past_kv, "key_cache")
            vc = getattr(past_kv, "value_cache")
            if isinstance(kc, (list, tuple)) and isinstance(vc, (list, tuple)) and len(kc) == len(vc):
                legacy = list(zip(kc, vc))
                is_dynamic = True
            else:
                return None, False
        elif isinstance(past_kv, (tuple, list)):
            legacy = past_kv
        else:
            return None, False
        pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for entry in legacy:
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                return None, False
            k, v = entry[0], entry[1]
            if not (torch.is_tensor(k) and torch.is_tensor(v)):
                return None, False
            pairs.append((k.detach().clone(), v.detach().clone()))
        return (tuple(pairs), is_dynamic) if pairs else (None, False)

    @staticmethod
    def _build_runtime_kv_cache(
        legacy_kv: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
        device: torch.device,
        use_dynamic_cache: bool,
    ) -> Any:
        """Materialize a fresh mutable KV cache copy compatible with transformers v4 & v5."""
        cloned = tuple((k.to(device=device).clone(), v.to(device=device).clone()) for k, v in legacy_kv)
        if use_dynamic_cache:
            try:
                from transformers.cache_utils import DynamicCache

                if hasattr(DynamicCache, "from_legacy_cache"):
                    return DynamicCache.from_legacy_cache(cloned)
                cache = DynamicCache()
                for layer_idx, (k, v) in enumerate(cloned):
                    cache.update(k, v, layer_idx)
                return cache
            except Exception:
                pass
        return cloned

    def train(self, mode: bool = True) -> "MSGUIActorSinglePassVLA":
        if mode:
            self.clear_static_prefix_cache()
        super().train(mode)
        if not self.dry_run and self.backbone is not None:
            self.backbone.eval()
            for mod in self.backbone.modules():
                if isinstance(mod, LoRALinear):
                    lora_trainable = any(p.requires_grad for p in mod.lora_A.parameters()) or any(
                        p.requires_grad for p in mod.lora_B.parameters()
                    )
                    mod.train(mode if lora_trainable else False)
                    mod.base_layer.eval()
            if hasattr(self.backbone, "multi_patch_pointer_head"):
                ptr_trainable = any(p.requires_grad for p in self.backbone.multi_patch_pointer_head.parameters())
                self.backbone.multi_patch_pointer_head.train(mode if ptr_trainable else False)
        elif self.backbone is not None:
            for mod in self.backbone.modules():
                if isinstance(mod, LoRALinear):
                    lora_trainable = any(p.requires_grad for p in mod.lora_A.parameters()) or any(
                        p.requires_grad for p in mod.lora_B.parameters()
                    )
                    mod.train(mode if lora_trainable else False)
                    mod.base_layer.eval()
            if hasattr(self.backbone, "multi_patch_pointer_head"):
                ptr_trainable = any(p.requires_grad for p in self.backbone.multi_patch_pointer_head.parameters())
                self.backbone.multi_patch_pointer_head.train(mode if ptr_trainable else False)
        if hasattr(self, "subpixel_offset_head") and self.subpixel_offset_head is not None:
            sub_trainable = any(p.requires_grad for p in self.subpixel_offset_head.parameters())
            self.subpixel_offset_head.train(mode if sub_trainable else False)
        if getattr(self, "temporal_residual_head", None) is not None:
            trh_trainable = any(p.requires_grad for p in self.temporal_residual_head.parameters())
            self.temporal_residual_head.train(mode if trh_trainable else False)
        return self

    def get_parameter_summary(self) -> Dict[str, int]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": total_params - trainable_params,
        }

    def _compute_temporal_pointer_residual(
        self,
        memory_state: Optional[RollingMemoryState],
        batch_size: int,
        device: torch.device,
        max_recent_steps: int = 4,
        current_query: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Projects last-N RollingKVMemory step summaries (conditioned on current frame/prompt) into pointer query space.

        Returns None when memory_state is None or empty (step=0 / single-frame),
        preserving 73.00% Showdown parity bit-for-bit before and after training.
        """
        trh = getattr(self, "temporal_residual_head", None)
        if not getattr(self, "enable_rolling_kv", False) or trh is None:
            return None
        if memory_state is None or not memory_state.step_summaries:
            return None

        recent = memory_state.step_summaries[-max(1, int(max_recent_steps)) :]
        normed: List[torch.Tensor] = []
        for s in recent:
            t = s.to(device=device, dtype=torch.float32) if isinstance(s, torch.Tensor) else torch.as_tensor(
                s, dtype=torch.float32, device=device
            )
            if t.dim() == 1:
                t = t.unsqueeze(0)
            if t.shape[0] == 1 and batch_size > 1:
                t = t.expand(batch_size, -1)
            elif t.shape[0] != batch_size:
                t = t[:1].expand(batch_size, -1)
            t = t[..., : self.query_dim]
            if t.shape[-1] < self.query_dim:
                t = F.pad(t, (0, self.query_dim - t.shape[-1]))
            normed.append(t)

        stacked = torch.stack(normed, dim=0)
        res_decay = float(getattr(self, "temporal_residual_decay", 1.0))
        if res_decay >= 1.0 or stacked.shape[0] == 1:
            history_vec = stacked.mean(dim=0)
        else:
            t_len = stacked.shape[0]
            exps = torch.arange(t_len - 1, -1, -1, device=device, dtype=torch.float32)
            weights = torch.pow(stacked.new_tensor(res_decay), exps)
            weights = weights / weights.sum().clamp_min(1e-8)
            history_vec = (stacked * weights.view(t_len, 1, 1)).sum(dim=0)
        q_proj = getattr(self, "query_proj", None)
        if current_query is not None and q_proj is not None:
            cur_t = current_query.to(device=device, dtype=torch.float32)
            if cur_t.dim() == 1:
                cur_t = cur_t.unsqueeze(0)
            if cur_t.shape[0] == 1 and batch_size > 1:
                cur_t = cur_t.expand(batch_size, -1)
            elif cur_t.shape[0] != batch_size:
                cur_t = cur_t[:1].expand(batch_size, -1)
            if getattr(self, "detach_action_from_backbone", False):
                # Keep spatial pointer gradients out of the action-head query_proj.
                with torch.no_grad():
                    q_cond = torch.tanh(q_proj(cur_t))
            else:
                q_cond = torch.tanh(q_proj(cur_t))
            history_vec = history_vec + q_cond
        return trh(history_vec)

    def _decode_temporal_and_actions(
        self,
        ptr_stack: torch.Tensor,
        *,
        target_coords: torch.Tensor,
        subpixel_coords: torch.Tensor,
        attn_logits: torch.Tensor,
        attn_probs: torch.Tensor,
        grid_hw: Tuple[int, int],
        patch_coords: torch.Tensor,
        backbone_overflow: bool = False,
        memory_state: Optional[RollingMemoryState] = None,
        prev_actions: Optional[torch.Tensor] = None,
        cursor_pre_xy: Optional[torch.Tensor] = None,
        target_drag: Optional[torch.Tensor] = None,
        drag_mask: Optional[torch.Tensor] = None,
        attended_vis: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Projects pointer state through optional action-context fusion, RollingKV, ParallelActionHeads, and drag expert."""
        device = ptr_stack.device
        fp32_ctx = (
            torch.amp.autocast(device_type=device.type, enabled=False)
            if device.type in ("cuda", "cpu")
            else nullcontext()
        )
        with fp32_ctx:
            action_ptr_in = ptr_stack.detach().float() if self.detach_action_from_backbone else ptr_stack.float()
            fused_q = self.query_proj(action_ptr_in)
            if self.enable_action_context_fusion and self.action_context_fusion is not None and attended_vis is not None:
                b_sz = fused_q.shape[0]
                t_xy = subpixel_coords.detach().float().clamp(0.0, 1.0)
                if cursor_pre_xy is not None:
                    c_xy = cursor_pre_xy.to(device=device, dtype=torch.float32)
                    if c_xy.dim() == 1:
                        c_xy = c_xy.unsqueeze(0).expand(b_sz, -1)
                    c_xy = c_xy.clamp(0.0, 1.0)
                else:
                    c_xy = torch.full((b_sz, 2), 0.5, device=device, dtype=torch.float32)
                delta_xy = t_xy - c_xy
                dist = torch.hypot(delta_xy[:, 0:1], delta_xy[:, 1:2])
                probs_flat = attn_probs.detach().float().reshape(b_sz, -1).clamp_min(0.0)
                k_total = int(probs_flat.shape[-1])
                valid_patch_mask: Optional[torch.Tensor] = None
                if patch_coords is not None and patch_coords.numel() > 0:
                    pc_det = patch_coords.detach().float()
                    if pc_det.dim() == 2 and pc_det.shape[0] == k_total:
                        valid_patch_mask = (
                            torch.isfinite(pc_det).all(dim=-1) & (pc_det >= 0.0).all(dim=-1)
                        ).unsqueeze(0).expand(b_sz, -1)
                    elif pc_det.dim() == 3 and pc_det.shape[0] == b_sz and pc_det.shape[1] == k_total:
                        valid_patch_mask = torch.isfinite(pc_det).all(dim=-1) & (pc_det >= 0.0).all(dim=-1)
                if valid_patch_mask is not None:
                    probs_flat = probs_flat.masked_fill(~valid_patch_mask, 0.0)
                    k_cnt_vec = valid_patch_mask.sum(dim=-1, keepdim=True).clamp_min(2).to(dtype=torch.float32)
                else:
                    k_cnt_vec = probs_flat.new_full((b_sz, 1), float(max(2, k_total)))
                probs_sum = probs_flat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                probs_norm = probs_flat / probs_sum
                peak_p = probs_norm.max(dim=-1, keepdim=True).values
                entropy = -(probs_norm * probs_norm.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True)
                norm_ent = (entropy / torch.log(k_cnt_vec)).clamp(0.0, 1.0)
                geom_vec = torch.cat([t_xy, c_xy, delta_xy, dist, peak_p, norm_ent], dim=-1)
                vis_in = attended_vis.detach().float() if self.detach_action_from_backbone else attended_vis.float()
                fused_q = fused_q + self.action_context_fusion(vis_in, geom_vec)
            if self.enable_rolling_kv and self.rolling_memory is not None:
                if prev_actions is not None and self.prev_action_embed is not None:
                    pa = prev_actions.to(device=device, dtype=torch.long).reshape(-1).clamp(0, len(ACTION_VOCAB_10))
                    fused_q = fused_q + 0.15 * self.prev_action_embed(pa)
                if cursor_pre_xy is not None and self.cursor_proj is not None:
                    cxy = cursor_pre_xy.to(device=device, dtype=torch.float32)
                    if cxy.dim() == 1:
                        cxy = cxy.unsqueeze(0)
                    fused_q = fused_q + 0.15 * self.cursor_proj(cxy)
                if memory_state is not None:
                    fused_q = self.rolling_memory.update_and_fuse(fused_q.unsqueeze(1), fused_q, memory_state)
            act_out = self.action_heads(fused_q)
            drag_traj: Optional[torch.Tensor] = None
            drag_flow_loss: Optional[torch.Tensor] = None
            if self.enable_flow_drag and self.drag_expert is not None:
                start_pos = (
                    cursor_pre_xy.to(device=device, dtype=torch.float32)
                    if cursor_pre_xy is not None
                    else subpixel_coords.detach().float()
                )
                # Offline metrics also score trajectories for missed drags.
                # Only the serving engine can discard those unused candidates.
                if self.training or not getattr(self, "conditional_drag_inference", False) or "drag_start" in act_out.action_name:
                    drag_traj = self.drag_expert.generate_trajectory(cond=fused_q, start_pos=start_pos, num_steps=5)
                if self.training and target_drag is not None:
                    td_f = target_drag.to(device=device, dtype=torch.float32)
                    if drag_mask is not None:
                        dm = drag_mask.to(device=device, dtype=torch.bool).reshape(-1)
                        if dm.any():
                            drag_flow_loss = self.drag_expert.compute_loss(
                                target_trajectory=td_f[dm],
                                cond=fused_q[dm],
                                start_pos=start_pos[dm],
                            ).float()
                        else:
                            # Guardrail (M-007): keep all drag_expert parameters in the DDP graph on non-drag batches.
                            drag_flow_loss = 0.0 * self.drag_expert.compute_loss(
                                target_trajectory=td_f,
                                cond=fused_q,
                                start_pos=start_pos,
                            ).float().sum()
                    else:
                        drag_flow_loss = self.drag_expert.compute_loss(
                            target_trajectory=td_f,
                            cond=fused_q,
                            start_pos=start_pos,
                        ).float()

        decode_strategy = (
            "argmax_plus_offset"
            if (self.training or getattr(self, "subpixel_offset_weights_loaded", False))
            else "ms_region_center"
        )
        out_dict: Dict[str, Any] = {
            "action_logits": act_out.action_logits.float(),
            "target_coords": target_coords.float(),
            "subpixel_coords": subpixel_coords.float(),
            "decode_strategy": decode_strategy,
            "attn_logits": attn_logits.float(),
            "attn_probs": attn_probs.float(),
            "scroll_delta": act_out.scroll_delta.float(),
            "modifier_logits": act_out.modifier_logits.float(),
            "modifier_probs": act_out.modifier_probs.float(),
            "modifier_flags": act_out.modifier_flags,
            "hid_logits": act_out.hid_logits.float(),
            "hid_code": act_out.hid_code,
            "action_index": act_out.action_index,
            "action_names": act_out.action_name,
            "context": fused_q.float(),
            "raw_pointer_hidden": ptr_stack.detach().float() if self.detach_action_from_backbone else ptr_stack.float(),
            "grid_hw": grid_hw,
            "patch_coords": patch_coords,
            "backbone_overflow": bool(backbone_overflow),
            "fp16_guards_active": bool(getattr(self.backbone, "_fp16_guards_installed", False)),
            "generate_calls": 0,
        }
        if attended_vis is not None:
            out_dict["attended_vis"] = (
                attended_vis.detach().float() if self.detach_action_from_backbone else attended_vis.float()
            )
        if drag_traj is not None:
            out_dict["drag_trajectory"] = drag_traj.float()
        if drag_flow_loss is not None:
            out_dict["drag_flow_loss"] = drag_flow_loss
        return out_dict

    def _attach_type_text_burst(
        self,
        out: Dict[str, Any],
        pointer_states: torch.Tensor,
        queries: Sequence[str],
    ) -> Dict[str, Any]:
        """Decode a bounded local text burst only for rows selected as ``type_text``.

        The normal action path remains a single forward pass. The optional local
        decoder is called after action selection and is never touched for other
        actions, so non-typing ticks pay no generation/decoder cost.
        """
        action_names = list(out.get("action_names") or [])
        payloads: List[Optional[str]] = [None] * len(action_names)
        statuses = ["not_requested"] * len(action_names)
        decoder_calls = 0
        for index, action in enumerate(action_names):
            if action != "type_text":
                continue
            # This helper is shared by single-frame and batched forwards. Reject
            # malformed state explicitly instead of indexing a scalar, empty,
            # non-finite, or non-CPU context and handing it to a decoder.
            if (
                not torch.is_tensor(pointer_states)
                or pointer_states.ndim != 2
                or index >= pointer_states.shape[0]
                or pointer_states.shape[1] == 0
            ):
                statuses[index] = "invalid_context"
                continue
            pointer_state = pointer_states[index].detach().float()
            if pointer_state.device.type not in ("cpu", "cuda") or not bool(torch.isfinite(pointer_state).all()):
                statuses[index] = "invalid_context"
                continue
            if pointer_state.device.type != "cpu":
                pointer_state = pointer_state.cpu()
            instruction = queries[index] if index < len(queries) else ""
            if not isinstance(instruction, str) or not instruction.strip():
                statuses[index] = "invalid_instruction"
                continue
            result = self.type_text_burst.decode_if_needed(
                action,
                pointer_state,
                instruction,
            )
            payloads[index] = result.text
            statuses[index] = result.status
            decoder_calls += result.decoder_calls

        # Keep the scalar fields for the single-frame live runtime; plural fields
        # retain every row when the model is called with a batch.
        out["type_text_payload"] = payloads[0] if payloads else None
        out["type_text_status"] = statuses[0] if statuses else "not_requested"
        out["type_text_payloads"] = payloads
        out["type_text_statuses"] = statuses
        out["type_text_decoder_calls"] = decoder_calls
        out["generate_calls"] = self.generate_calls
        return out

    @torch.inference_mode()
    def _decode_local_type_text_burst(self, _pointer_state: torch.Tensor, instruction: str) -> str:
        """Generate a literal-only typing payload using the local CPU language model.

        Free-form text inferred from a screen is deliberately unsupported here:
        this bounded path accepts only a quoted string attached to an explicit
        typing verb in the user instruction, then verifies generation against it.
        """
        expected_text = self._explicit_type_text_literal(instruction)
        if expected_text is None:
            return ""
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None or not hasattr(self.backbone, "generate"):
            raise RuntimeError("local text generation is unavailable")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("type_text requires a non-empty instruction")
        model_device = next(self.backbone.parameters()).device
        if model_device.type not in ("cpu", "cuda"):
            raise RuntimeError("type_text burst generation requires CPU or CUDA device")
        prompt = (
            "Copy the exact quoted literal after TEXT. Output only that literal, "
            "with no quotes or explanation.\nTEXT: "
            f"{expected_text}\nOUTPUT:"
        )
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded.get("input_ids") if isinstance(encoded, dict) else None
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("tokenizer returned invalid input_ids")
        encoded = {key: value.to(model_device) for key, value in encoded.items() if torch.is_tensor(value)}
        self.generate_calls += 1
        generated = self.backbone.generate(
            **encoded,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
        )
        prompt_length = int(encoded["input_ids"].shape[-1])
        if (
            not torch.is_tensor(generated)
            or generated.ndim != 2
            or generated.shape[0] != 1
            or generated.shape[1] <= prompt_length
            or not torch.equal(generated[:, :prompt_length], encoded["input_ids"])
        ):
            raise ValueError("local generator returned an invalid or empty continuation")
        new_tokens = generated[0, prompt_length:]
        decoded_value = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if not isinstance(decoded_value, str):
            raise ValueError("tokenizer returned a non-string payload")
        decoded = decoded_value.strip()
        return decoded if decoded == expected_text else ""

    @staticmethod
    def _explicit_type_text_literal(instruction: str) -> Optional[str]:
        """Return only a short quoted literal explicitly requested for typing."""
        if not isinstance(instruction, str):
            return None
        match = re.search(
            r"\b(?:type|enter|write|input|insert|paste)\s+"
            r"[^\"'\r\n]{0,80}(?:\"(?P<double>[^\"\r\n]*)\"|"
            r"'(?P<single>[^'\r\n]*)')(?=$|[\s.,!?;:)])",
            instruction,
            flags=re.IGNORECASE,
        )
        if match is None:
            return None
        literal = match.group("double") if match.group("double") is not None else match.group("single")
        if not literal or not literal.strip() or len(literal) > 256:
            return None
        return literal

    def _decode_patch_point(
        self,
        attention: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        query: torch.Tensor,
        grid_hw: Tuple[int, int],
        kept_indices: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode one point without moving learned-offset attention to the CPU."""
        gh, gw = grid_hw
        stride = attention.new_tensor((1.0 / gw, 1.0 / gh), dtype=torch.float32)
        if self.training or self.subpixel_offset_weights_loaded:
            offsets = self.subpixel_offset_head(features, query)
            best = attention.reshape(-1).argmax().reshape(1)
            center = coords.index_select(0, best)[0].float()
            offset = offsets.detach().index_select(0, best)[0]
            return (center + offset * stride).clamp(0.0, 1.0), offsets, stride

        if kept_indices is not None:
            dense = attention.new_zeros(gh * gw)
            dense[kept_indices.to(attention.device)] = attention.reshape(-1)
            attention = dense
        point = ms_region_point_from_attn(attention, gw, gh)
        offsets = features.new_zeros((features.shape[0], 2), dtype=torch.float32)
        return attention.new_tensor(point, dtype=torch.float32), offsets, stride

    def _get_patch_coords_grid(self, gh: int, gw: int, device: torch.device) -> torch.Tensor:
        """Return a cached read-only normalized (gh*gw, 2) patch-center grid."""
        cache = getattr(self, "_patch_coords_cache", None)
        key = (int(gh), int(gw), str(device))
        if cache is not None:
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
        xs = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / gw
        ys = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / gh
        my, mx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([mx.flatten(), my.flatten()], dim=-1)
        if cache is not None:
            cache[key] = coords
            while len(cache) > 16:
                cache.popitem(last=False)
        return coords

    def _forward_dry(
        self,
        images: Any,
        queries: Sequence[str],
        memory_state: Optional[RollingMemoryState] = None,
        prev_actions: Optional[torch.Tensor] = None,
        cursor_pre_xy: Optional[torch.Tensor] = None,
        target_drag: Optional[torch.Tensor] = None,
        drag_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        device = next(self.query_proj.parameters()).device
        pil_list = _standardize_pil_batch(images)
        tensors = []
        for im in pil_list:
            resized = im.resize((448, 280), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
            tensors.append(torch.from_numpy(arr))
        img_t = torch.stack(tensors, dim=0).to(device)
        b = img_t.shape[0]
        gh, gw = 10, 16
        pooled = F.adaptive_avg_pool2d(img_t, (gh, gw)).permute(0, 2, 3, 1).reshape(b, gh * gw, 3)
        coords = self._get_patch_coords_grid(gh, gw, device)

        patch_feats = self.dry_img_proj(pooled)
        # Add deterministic spatial basis so linear attention can distinguish patches
        pos = torch.cat([torch.sin(coords[:, :1] * math.pi), torch.cos(coords[:, :1] * math.pi),
                         torch.sin(coords[:, 1:] * math.pi), torch.cos(coords[:, 1:] * math.pi)], dim=-1)
        patch_feats = patch_feats + F.pad(pos, (0, self.backbone_hidden_dim - 4)).unsqueeze(0)

        q_vecs = []
        for q in queries[:b]:
            toks = [1 + (abs(hash(w)) % 4095) for w in (q or "click").lower().split()[:8]] or [1]
            tok_t = torch.tensor(toks, dtype=torch.long, device=device)
            q_vecs.append(self.dry_q_emb(tok_t).mean(dim=0))
        while len(q_vecs) < b:
            q_vecs.append(self.dry_q_emb(torch.tensor([1], device=device)).squeeze(0))
        raw_pointer_hidden = torch.stack(q_vecs, dim=0)
        temporal_delta = self._compute_temporal_pointer_residual(
            memory_state, b, device, current_query=raw_pointer_hidden
        )
        pointer_hidden = (
            raw_pointer_hidden + temporal_delta.to(dtype=raw_pointer_hidden.dtype)
            if temporal_delta is not None
            else raw_pointer_hidden
        )

        pruner_raw_scores: List[torch.Tensor] = []
        pruner_coords_list: List[torch.Tensor] = []
        pruner_keep_masks: List[torch.Tensor] = []
        self._sync_token_pruner_state()
        if self.enable_token_pruning and not self.token_pruner_weights_loaded and not self.training:
            raise RuntimeError("ShowUI sequence pruning is disabled until trained token_pruner weights are loaded")
        active_patch_feats = patch_feats
        active_coords: Optional[List[torch.Tensor]] = None
        active_keep_indices: Optional[List[torch.Tensor]] = None
        if self.token_pruner is not None:
            active_coords = []
            active_keep_indices = []
            for i in range(b):
                pruned = self.token_pruner(
                    patch_feats[i : i + 1],
                    cursor_xy=(cursor_pre_xy[i : i + 1] if cursor_pre_xy is not None else None),
                    target_budget=self.target_token_budget,
                    grid_hw=(gh, gw),
                )
                raw_sc = pruned.raw_scores[0] if pruned.raw_scores is not None else pruned.scores[0]
                pruner_raw_scores.append(raw_sc)
                pruner_coords_list.append(coords)
                pruner_keep_masks.append(pruned.keep_mask[0])
                active_keep_indices.append(pruned.indices[0])
                active_coords.append(pruned.coords[0].float())

        attn_list = []
        sub_list = []
        soft_list = []
        offset_list = []
        stride_list = []
        att_vis_list = []
        for i in range(b):
            feats_i = (
                active_patch_feats[i, active_keep_indices[i]]
                if active_keep_indices is not None
                else active_patch_feats[i]
            )
            coords_i = active_coords[i] if active_coords is not None else coords
            attn_i, _ = self.backbone.multi_patch_pointer_head(feats_i, pointer_hidden[i : i + 1])
            attn_list.append(attn_i.float())
            soft_list.append(torch.matmul(attn_i.float(), coords_i).squeeze(0))
            att_vis_list.append(torch.matmul(attn_i.float(), feats_i.float()).squeeze(0))
            point, offsets, stride = self._decode_patch_point(
                attn_i, coords_i, feats_i, pointer_hidden[i], (gh, gw),
                active_keep_indices[i] if active_keep_indices is not None else None,
            )
            offset_list.append(offsets)
            stride_list.append(stride)
            sub_list.append(point)

        if b == 1 or all(a.shape[-1] == attn_list[0].shape[-1] for a in attn_list):
            attn_probs = torch.stack(attn_list, dim=0)
            out_patch_coords = active_coords[0] if (active_coords is not None and b == 1) else (
                torch.stack(active_coords, dim=0) if active_coords is not None else coords
            )
        else:
            max_k = max(a.shape[-1] for a in attn_list)
            attn_probs = torch.stack([F.pad(a, (0, max_k - a.shape[-1]), value=0.0) for a in attn_list], dim=0)
            src_c = active_coords if active_coords is not None else [coords] * b
            out_patch_coords = torch.stack([F.pad(c, (0, 0, 0, max_k - c.shape[0]), value=-1.0) for c in src_c], dim=0)

        attn_logits = torch.log(attn_probs + 1e-12)
        target_coords = torch.stack(soft_list, dim=0)
        subpixel_coords = torch.stack(sub_list, dim=0)

        out = self._decode_temporal_and_actions(
            raw_pointer_hidden,
            target_coords=target_coords,
            subpixel_coords=subpixel_coords,
            attn_logits=attn_logits,
            attn_probs=attn_probs,
            grid_hw=(gh, gw),
            patch_coords=out_patch_coords,
            backbone_overflow=False,
            memory_state=memory_state,
            prev_actions=prev_actions,
            cursor_pre_xy=cursor_pre_xy,
            target_drag=target_drag,
            drag_mask=drag_mask,
            attended_vis=torch.stack(att_vis_list, dim=0),
        )
        out = self._attach_type_text_burst(out, raw_pointer_hidden, queries)
        max_offsets = max(offsets.shape[0] for offsets in offset_list)
        out["subpixel_offsets"] = torch.stack(
            [F.pad(offsets, (0, 0, 0, max_offsets - offsets.shape[0])) for offsets in offset_list], dim=0
        )
        out["patch_stride"] = torch.stack(stride_list, dim=0)
        out["original_visual_token_count"] = gh * gw
        out["visual_token_count"] = int(attn_probs.shape[-1])
        if pruner_raw_scores:
            out["pruner_raw_scores"] = pruner_raw_scores
            out["pruner_coords"] = pruner_coords_list
            out["pruner_keep_masks"] = pruner_keep_masks
        return out

    def forward(
        self,
        images: Any,
        queries: Optional[Union[str, Sequence[str]]] = None,
        memory_state: Optional[RollingMemoryState] = None,
        prev_actions: Optional[torch.Tensor] = None,
        cursor_pre_xy: Optional[torch.Tensor] = None,
        target_drag: Optional[torch.Tensor] = None,
        drag_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if isinstance(queries, str):
            batch_queries = [queries]
        elif queries is None:
            batch_queries = ["Click the target UI element"]
        else:
            batch_queries = list(queries)

        if self.dry_run:
            return self._forward_dry(
                images,
                batch_queries,
                memory_state=memory_state,
                prev_actions=prev_actions,
                cursor_pre_xy=cursor_pre_xy,
                target_drag=target_drag,
                drag_mask=drag_mask,
            )

        pil_images = _standardize_pil_batch(images)
        b = len(pil_images)
        while len(batch_queries) < b:
            batch_queries.append("Click the target UI element")
        batch_queries = batch_queries[:b]

        device = next(self.query_proj.parameters()).device
        inputs = prepare_qwen25vl_inputs(
            self.processor,
            pil_images,
            batch_queries,
            max_pixels=self.max_pixels,
        )
        # The processor already supplies CPU token IDs and grid dimensions.
        # Compute variable-length indices here, before launching the vision
        # tower. CUDA nonzero() would synchronize the entire forward stream.
        img_tok_id = getattr(self.backbone.config, "image_token_id", 151655)
        ptr_pad_id = getattr(self.backbone.config, "pointer_pad_token_id", 151669)
        input_ids_cpu = inputs["input_ids"]
        grid_sizes = inputs.get("image_grid_thw")
        visual_indices_cpu = [
            torch.nonzero(row == img_tok_id, as_tuple=True)[0]
            for row in input_ids_cpu
        ]
        pointer_indices_cpu = [
            torch.nonzero(row == ptr_pad_id, as_tuple=True)[0][:1]
            for row in input_ids_cpu
        ]
        visual_indices = [idx.to(device, non_blocking=True) for idx in visual_indices_cpu]
        pointer_indices = [idx.to(device, non_blocking=True) for idx in pointer_indices_cpu]
        original_visual_token_count = max(idx.numel() for idx in visual_indices_cpu)
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")
        merge_size = int(getattr(getattr(self.backbone, "visual", None), "spatial_merge_size", 2))

        has_backbone_grad = self.training and any(
            p.requires_grad for n, p in self.backbone.named_parameters() if "multi_patch_pointer_head" not in n
        )

        # Build inputs_embeds & visual scatter without invoking lm_head or generate().
        with torch.enable_grad() if has_backbone_grad else torch.no_grad():
            inputs_embeds = self.backbone.model.embed_tokens(input_ids)
            if pixel_values is not None:
                vis_dtype = getattr(self.backbone.visual, "dtype", inputs_embeds.dtype)
                pixel_values = pixel_values.to(dtype=vis_dtype)
                image_embeds_all = self.backbone.visual(pixel_values, grid_thw=image_grid_thw)
                image_mask = (input_ids == img_tok_id).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                inputs_embeds = inputs_embeds.masked_scatter(
                    image_mask, image_embeds_all.to(inputs_embeds.device, inputs_embeds.dtype)
                )
            position_ids, rope_deltas = self.backbone.get_rope_index(
                input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
            )
            self.backbone.rope_deltas = rope_deltas

        pruned_visual_coords: Optional[List[torch.Tensor]] = None
        keep_indices: List[torch.Tensor] = []
        pruner_raw_scores: List[torch.Tensor] = []
        pruner_coords_full: List[torch.Tensor] = []
        pruner_keep_masks: List[torch.Tensor] = []
        self._sync_token_pruner_state()
        if self.enable_token_pruning and not self.token_pruner_weights_loaded and not self.training:
            raise RuntimeError("ShowUI sequence pruning is disabled until trained token_pruner weights are loaded")
        if self.token_pruner is not None and pixel_values is not None and image_grid_thw is not None:
            pruned_visual_coords = []
            pruner_grad_ctx = torch.enable_grad() if (self.training and self.token_pruner is not None) else torch.no_grad()
            with pruner_grad_ctx:
                for i in range(b):
                    vis_idx = visual_indices[i]
                    thw = grid_sizes[0] if grid_sizes.dim() == 1 else grid_sizes[i]
                    gh = max(1, int(thw[1].item()) // merge_size)
                    gw = max(1, int(thw[2].item()) // merge_size)
                    if vis_idx.numel() != gh * gw:
                        raise RuntimeError(
                            f"ShowUI sequence pruning expected {gh * gw} visual tokens, found {vis_idx.numel()}"
                        )
                    cursor_i = None
                    if cursor_pre_xy is not None:
                        cursor_i = cursor_pre_xy[i : i + 1] if cursor_pre_xy.ndim > 1 else cursor_pre_xy.unsqueeze(0)
                    vis_feats_i = inputs_embeds[i, vis_idx].unsqueeze(0)
                    # Guardrail (M-001): detach frozen backbone embeddings when LoRA is off so
                    # only token_pruner retains an autograd graph without bloating backbone VRAM.
                    if not has_backbone_grad:
                        vis_feats_i = vis_feats_i.detach()
                    pruned = self.token_pruner(
                        vis_feats_i,
                        cursor_xy=cursor_i,
                        target_budget=self.target_token_budget,
                        grid_hw=(gh, gw),
                    )
                    keep_indices.append(pruned.indices[0])
                    pruned_visual_coords.append(pruned.coords[0].float())
                    pruner_raw_scores.append(pruned.raw_scores[0] if pruned.raw_scores is not None else pruned.scores[0])
                    xs_full = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / gw
                    ys_full = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / gh
                    my_f, mx_f = torch.meshgrid(ys_full, xs_full, indexing="ij")
                    pruner_coords_full.append(torch.stack([mx_f.flatten(), my_f.flatten()], dim=-1))
                    pruner_keep_masks.append(pruned.keep_mask[0])
            compressed = compress_visual_sequence(
                input_ids,
                inputs_embeds,
                attention_mask if attention_mask is not None else torch.ones_like(input_ids),
                position_ids,
                image_token_id=img_tok_id,
                keep_indices=keep_indices,
            )
            input_ids = compressed.input_ids
            # Compression changes both the visual span and the pointer offset.
            input_ids_cpu = None
            visual_indices_cpu = None
            pointer_indices_cpu = None
            visual_indices = [torch.nonzero(row == img_tok_id, as_tuple=True)[0] for row in input_ids]
            pointer_indices = [torch.nonzero(row == ptr_pad_id, as_tuple=True)[0][:1] for row in input_ids]
            inputs_embeds = compressed.inputs_embeds
            attention_mask = compressed.attention_mask
            position_ids = compressed.position_ids

        static_prefix_cache_hit = False
        hidden_seq_offset = 0
        with torch.enable_grad() if has_backbone_grad else torch.no_grad():
            can_use_prefix_cache = (
                self.enable_static_prefix_cache
                and not has_backbone_grad
                and b == 1
                and visual_indices[0].numel() > 0
                and pointer_indices[0].numel() > 0
            )
            prefix_len = (
                int(visual_indices_cpu[0][0].item())
                if (can_use_prefix_cache and visual_indices_cpu is not None)
                else (int(visual_indices[0][0].item()) if can_use_prefix_cache else 0)
            )
            pointer_pos_0 = (
                int(pointer_indices_cpu[0][0].item())
                if (can_use_prefix_cache and pointer_indices_cpu is not None)
                else (int(pointer_indices[0][0].item()) if can_use_prefix_cache else -1)
            )
            if can_use_prefix_cache and prefix_len >= 4 and pointer_pos_0 >= prefix_len:
                prefix_src = input_ids_cpu[0, :prefix_len] if input_ids_cpu is not None else input_ids[0, :prefix_len].detach().cpu()
                prefix_key = tuple(int(tok) for tok in prefix_src.tolist())
                seq_len = int(inputs_embeds.shape[1])
                full_mask = attention_mask if attention_mask is not None else torch.ones((1, seq_len), device=device, dtype=torch.long)
                prefix_pos = position_ids[..., :prefix_len] if position_ids is not None else None
                suffix_pos = position_ids[..., prefix_len:] if position_ids is not None else None
                cache_position = torch.arange(prefix_len, seq_len, device=device, dtype=torch.long)

                if self._static_prefix_ids == prefix_key and self._static_prefix_kv is not None:
                    static_prefix_cache_hit = True
                    self.static_prefix_cache_hits += 1
                    runtime_kv = self._build_runtime_kv_cache(
                        self._static_prefix_kv,
                        device=device,
                        use_dynamic_cache=self._static_prefix_uses_dynamic_cache,
                    )
                    base_out = self.backbone.model(
                        input_ids=None,
                        position_ids=suffix_pos,
                        attention_mask=full_mask,
                        inputs_embeds=inputs_embeds[:, prefix_len:, :],
                        past_key_values=runtime_kv,
                        cache_position=cache_position,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                    last_hidden = base_out.last_hidden_state
                    hidden_seq_offset = prefix_len
                else:
                    self.static_prefix_cache_misses += 1
                    prefix_out = self.backbone.model(
                        input_ids=None,
                        position_ids=prefix_pos,
                        attention_mask=full_mask[:, :prefix_len],
                        inputs_embeds=inputs_embeds[:, :prefix_len, :],
                        use_cache=True,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                    raw_prefix_kv = getattr(prefix_out, "past_key_values", None)
                    if raw_prefix_kv is None:
                        raw_prefix_kv = getattr(prefix_out, "cache", None)
                    cached_kv, is_dyn = self._extract_legacy_kv(raw_prefix_kv)
                    if cached_kv is not None:
                        self._static_prefix_ids = prefix_key
                        self._static_prefix_kv = cached_kv
                        self._static_prefix_uses_dynamic_cache = is_dyn
                        runtime_kv = self._build_runtime_kv_cache(
                            cached_kv,
                            device=device,
                            use_dynamic_cache=is_dyn,
                        )
                        base_out = self.backbone.model(
                            input_ids=None,
                            position_ids=suffix_pos,
                            attention_mask=full_mask,
                            inputs_embeds=inputs_embeds[:, prefix_len:, :],
                            past_key_values=runtime_kv,
                            cache_position=cache_position,
                            use_cache=False,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                        last_hidden = base_out.last_hidden_state
                        hidden_seq_offset = prefix_len
                    else:
                        base_out = self.backbone.model(
                            input_ids=None,
                            position_ids=position_ids,
                            attention_mask=attention_mask,
                            inputs_embeds=inputs_embeds,
                            use_cache=False,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                        last_hidden = base_out.last_hidden_state
            else:
                base_out = self.backbone.model(
                    input_ids=None,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    inputs_embeds=inputs_embeds,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                last_hidden = base_out.last_hidden_state

        overflow = not bool(torch.isfinite(inputs_embeds).all() & torch.isfinite(last_hidden).all())
        if overflow:
            inputs_embeds = torch.nan_to_num(inputs_embeds.float(), nan=0.0, posinf=64.0, neginf=-64.0).to(dtype=last_hidden.dtype)
            last_hidden = torch.nan_to_num(last_hidden.float(), nan=0.0, posinf=64.0, neginf=-64.0).to(dtype=last_hidden.dtype)


        attn_list: List[torch.Tensor] = []
        sub_list: List[torch.Tensor] = []
        soft_list: List[torch.Tensor] = []
        offset_list: List[torch.Tensor] = []
        stride_list: List[torch.Tensor] = []
        ptr_vecs: List[torch.Tensor] = []
        coords_list: List[torch.Tensor] = []
        att_vis_list: List[torch.Tensor] = []
        grid_hw_last = (1, 1)
        grid_hw_list: List[Tuple[int, int]] = []

        raw_ptr_batch: List[torch.Tensor] = []
        vis_emb_batch: List[torch.Tensor] = []
        for i in range(b):
            vis_idx = visual_indices[i]
            ptr_idx = pointer_indices[i]
            if ptr_idx.numel() == 0:
                if attention_mask is not None:
                    valid_pos = torch.nonzero(attention_mask[i].bool(), as_tuple=False).flatten()
                    fallback_pos = int(valid_pos[-1].item()) if valid_pos.numel() > 0 else (input_ids.shape[1] - 1)
                else:
                    fallback_pos = input_ids.shape[1] - 1
                ptr_idx = torch.tensor([fallback_pos], device=device)
            vis_emb_i = inputs_embeds[i][vis_idx].float()
            local_ptr_idx = (ptr_idx[:1] - hidden_seq_offset).clamp_min(0)
            raw_ptr_hid_i = last_hidden[i][local_ptr_idx].float()
            # Both tensors are slices of the checked, sanitized parents above.
            vis_emb_batch.append(vis_emb_i)
            raw_ptr_batch.append(raw_ptr_hid_i)

        fp32_ctx = torch.amp.autocast(device_type=device.type, enabled=False) if device.type in ("cuda", "cpu") else nullcontext()
        with fp32_ctx:
            cur_query_stack = torch.cat(raw_ptr_batch, dim=0) if raw_ptr_batch else None
            temporal_delta = self._compute_temporal_pointer_residual(
                memory_state, b, device, current_query=cur_query_stack
            )

        for i in range(b):
            vis_emb_i = vis_emb_batch[i]
            raw_ptr_hid_i = raw_ptr_batch[i]
            # Route raw backbone state to action/rolling-KV heads; apply temporal_delta
            # strictly to the spatial pointer query so Action CE never corrupts pointer attention.
            ptr_vecs.append(raw_ptr_hid_i.squeeze(0))
            ptr_query_i = raw_ptr_hid_i
            if temporal_delta is not None:
                ptr_query_i = ptr_query_i + temporal_delta[i : i + 1].float()

            with fp32_ctx:
                attn_i, _ = self.backbone.multi_patch_pointer_head(vis_emb_i, ptr_query_i)
            attn_f = attn_i.float()
            if not torch.isfinite(attn_f).all():
                overflow = True
                k_safe = max(1, int(attn_f.shape[-1]))
                attn_f = torch.full_like(attn_f, 1.0 / float(k_safe))

            if image_grid_thw is not None:
                thw = grid_sizes[0] if grid_sizes.dim() == 1 else grid_sizes[i]
                gh = max(1, int(thw[1].item()) // merge_size)
                gw = max(1, int(thw[2].item()) // merge_size)
            else:
                gh = max(1, int(math.isqrt(vis_emb_i.shape[0])))
                gw = max(1, vis_emb_i.shape[0] // gh)
            grid_hw_last = (gh, gw)
            grid_hw_list.append((gh, gw))

            if pruned_visual_coords is not None:
                coords_i = pruned_visual_coords[i].to(device=device, dtype=torch.float32)
            else:
                coords_i = self._get_patch_coords_grid(gh, gw, device)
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
            att_vis_list.append(torch.matmul(attn_f, vis_emb_i.float()).squeeze(0))
            point, offsets, stride = self._decode_patch_point(
                attn_f, coords_i, vis_emb_i, ptr_query_i.squeeze(0), (gh, gw),
                keep_indices[i] if pruned_visual_coords is not None else None,
            )
            offset_list.append(offsets)
            stride_list.append(stride)
            sub_list.append(point)

        if b == 1 or all(a.shape[-1] == attn_list[0].shape[-1] for a in attn_list):
            attn_probs = torch.stack(attn_list, dim=0)
            patch_coords = coords_list[0] if b == 1 else torch.stack(coords_list, dim=0)
        else:
            max_k = max(a.shape[-1] for a in attn_list)
            attn_probs = torch.stack([F.pad(a, (0, max_k - a.shape[-1]), value=0.0) for a in attn_list], dim=0)
            patch_coords = torch.stack(
                [F.pad(c, (0, 0, 0, max_k - c.shape[0]), value=-1.0) for c in coords_list], dim=0
            )

        attn_logits = torch.log(attn_probs + 1e-12)
        target_coords = torch.stack(soft_list, dim=0)
        subpixel_coords = torch.stack(sub_list, dim=0)

        ptr_stack = torch.stack(ptr_vecs, dim=0).float()
        out = self._decode_temporal_and_actions(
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
            target_drag=target_drag,
            drag_mask=drag_mask,
            attended_vis=torch.stack(att_vis_list, dim=0),
        )
        out["grid_hw_list"] = grid_hw_list
        out["visual_token_count"] = int(attn_probs.shape[-1])
        max_offsets = max(offsets.shape[0] for offsets in offset_list)
        out["subpixel_offsets"] = torch.stack(
            [F.pad(offsets, (0, 0, 0, max_offsets - offsets.shape[0])) for offsets in offset_list], dim=0
        )
        out["patch_stride"] = torch.stack(stride_list, dim=0)
        out["original_visual_token_count"] = original_visual_token_count
        out["prefill_sequence_length"] = int(attention_mask.shape[-1]) if attention_mask is not None else int(input_ids.shape[-1])
        out["static_prefix_cache_hit"] = bool(static_prefix_cache_hit)
        if pruner_raw_scores:
            out["pruner_raw_scores"] = pruner_raw_scores
            out["pruner_coords"] = pruner_coords_full
            out["pruner_keep_masks"] = pruner_keep_masks
        out = self._attach_type_text_burst(out, ptr_stack, batch_queries)
        return out

    def forward_clip(
        self,
        frame_clips: Sequence[Sequence[Any]],
        queries: Optional[Union[str, Sequence[str]]] = None,
        *,
        history_max_pixels: int = 0,
        kv_compressor: Optional[GUIKVCompressor] = None,
        protect_latest_frame: bool = True,
        memory_state: Optional[RollingMemoryState] = None,
        prev_actions: Optional[torch.Tensor] = None,
        cursor_pre_xy: Optional[torch.Tensor] = None,
        target_drag: Optional[torch.Tensor] = None,
        drag_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run single-pass multi-frame inference anchored strictly to the latest frame.

        Uses distinct ``<|image_pad|>`` slots (never temporal ``<|video_pad|>`` merging)
        so all historical frames provide context to the transformer while
        ``multi_patch_pointer_head`` attends strictly to the latest unmerged frame.
        When ``kv_compressor`` is provided (eval-only, ``batch_size == 1``), performs
        a cached prefill and returns the compressed KV cache alongside ``GUIKVStats``
        with historical frames compressed and the latest frame protected by default.
        """
        if not frame_clips or isinstance(frame_clips, (Image.Image, str, bytes, np.ndarray, torch.Tensor)):
            raise ValueError("frame_clips must be a non-empty sequence of frame clips")

        standardized_clips: List[List[Any]] = []
        for idx, clip in enumerate(frame_clips):
            if isinstance(clip, (Image.Image, str, bytes, np.ndarray, torch.Tensor)) or not clip:
                raise ValueError(f"frame_clips[{idx}] must be a non-empty sequence of frames")
            clip_items = list(clip)
            for f_idx, frame in enumerate(clip_items):
                if not isinstance(frame, (Image.Image, np.ndarray, torch.Tensor)):
                    raise ValueError(
                        f"frame_clips[{idx}][{f_idx}] must be PIL.Image, np.ndarray, or torch.Tensor, "
                        f"got {type(frame).__name__}"
                    )
            standardized_clips.append(clip_items)

        b = len(standardized_clips)
        if isinstance(queries, str):
            batch_queries = [queries] * b
        elif queries is None:
            batch_queries = ["Click the target UI element"] * b
        else:
            batch_queries = list(queries)
            if len(batch_queries) != b:
                raise ValueError(
                    f"queries length ({len(batch_queries)}) must match frame_clips ({b})"
                )

        if kv_compressor is not None:
            if self.training:
                raise ValueError("kv_compressor in forward_clip is eval-only")
            if b != 1:
                raise ValueError(f"kv_compressor in forward_clip requires batch size 1, got {b}")

        clip_frame_counts = [len(c) for c in standardized_clips]
        if self.dry_run:
            out = self._forward_dry(
                [clip[-1] for clip in standardized_clips],
                batch_queries,
                memory_state=memory_state,
                prev_actions=prev_actions,
                cursor_pre_xy=cursor_pre_xy,
                target_drag=target_drag,
                drag_mask=drag_mask,
            )
            out["clip_frame_counts"] = clip_frame_counts
            out["latest_frame_anchored"] = True
            out["kv_stats"] = None
            return out

        pil_clips = [[_pil_from_image_item(frame) for frame in clip] for clip in standardized_clips]
        device = next(self.query_proj.parameters()).device
        inputs = prepare_qwen25vl_video_inputs(
            self.processor,
            pil_clips,
            batch_queries,
            max_pixels=self.max_pixels,
            history_max_pixels=history_max_pixels,
        )
        proc_counts = inputs.pop("clip_frame_counts", clip_frame_counts)

        img_tok_id = getattr(self.backbone.config, "image_token_id", 151655)
        ptr_pad_id = getattr(self.backbone.config, "pointer_pad_token_id", 151669)
        grid_sizes = inputs.get("image_grid_thw")
        if grid_sizes is None:
            raise ValueError("processor did not return image_grid_thw for multi-frame clip")
        if grid_sizes.ndim == 1:
            grid_sizes = grid_sizes.unsqueeze(0)
        expected_grid_rows = sum(proc_counts)
        if int(grid_sizes.shape[0]) != expected_grid_rows:
            raise ValueError(
                f"image_grid_thw row count ({int(grid_sizes.shape[0])}) does not match "
                f"total clip frames ({expected_grid_rows})"
            )

        merge_size = int(getattr(getattr(self.backbone, "visual", None), "spatial_merge_size", 2))
        all_visual_indices: List[torch.Tensor] = []
        latest_visual_indices: List[torch.Tensor] = []
        latest_grid_hws: List[Tuple[int, int]] = []
        visual_ranges_batch: List[List[Tuple[int, int]]] = []
        pointer_indices: List[torch.Tensor] = []

        grid_offset = 0
        for i, count in enumerate(proc_counts):
            row = inputs["input_ids"][i]
            vis_idx_all_cpu = torch.nonzero(row == img_tok_id, as_tuple=True)[0]
            ranges_i = extract_visual_token_ranges(row, img_tok_id)
            sample_grids = grid_sizes[grid_offset : grid_offset + count]
            grid_offset += count
            latest_idx_cpu, latest_hw_i = select_latest_frame_patches(
                vis_idx_all_cpu, sample_grids, merge_size=merge_size
            )
            all_visual_indices.append(vis_idx_all_cpu.to(device, non_blocking=True))
            latest_visual_indices.append(latest_idx_cpu.to(device, non_blocking=True))
            latest_grid_hws.append(latest_hw_i)
            visual_ranges_batch.append(ranges_i)
            pointer_indices.append(
                torch.nonzero(row == ptr_pad_id, as_tuple=True)[0][:1].to(device, non_blocking=True)
            )

        total_clip_visual_token_count = int(max(idx.numel() for idx in all_visual_indices))
        latest_visual_max_count = int(max(idx.numel() for idx in latest_visual_indices))
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        has_backbone_grad = self.training and any(
            p.requires_grad for n, p in self.backbone.named_parameters() if "multi_patch_pointer_head" not in n
        )

        use_cache = kv_compressor is not None
        compressed_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        kv_stats: Optional[GUIKVStats] = None

        with torch.enable_grad() if has_backbone_grad else torch.no_grad():
            inputs_embeds = self.backbone.model.embed_tokens(input_ids)
            if pixel_values is not None:
                vis_dtype = getattr(self.backbone.visual, "dtype", inputs_embeds.dtype)
                pixel_values = pixel_values.to(dtype=vis_dtype)
                image_embeds_all = self.backbone.visual(pixel_values, grid_thw=image_grid_thw)
                image_mask = (input_ids == img_tok_id).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                inputs_embeds = inputs_embeds.masked_scatter(
                    image_mask, image_embeds_all.to(inputs_embeds.device, inputs_embeds.dtype)
                )
            position_ids, rope_deltas = self.backbone.get_rope_index(
                input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
            )
            self.backbone.rope_deltas = rope_deltas
            base_out = self.backbone.model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_hidden_states=False,
                return_dict=True,
            )
            last_hidden = base_out.last_hidden_state

        if use_cache:
            raw_kv = getattr(base_out, "past_key_values", None)
            if raw_kv is None:
                raw_kv = getattr(base_out, "cache", None)
            if raw_kv is None:
                raise RuntimeError("backbone.model did not return past_key_values with use_cache=True")
            compressed_kv, kv_stats = compress_multiframe_context_kv(
                raw_kv,
                visual_ranges_batch[0],
                compressor=kv_compressor,
                protect_latest_frame=protect_latest_frame,
            )

        overflow = not bool(torch.isfinite(inputs_embeds).all() & torch.isfinite(last_hidden).all())
        if overflow:
            inputs_embeds = torch.nan_to_num(inputs_embeds.float(), nan=0.0, posinf=64.0, neginf=-64.0).to(dtype=last_hidden.dtype)
            last_hidden = torch.nan_to_num(last_hidden.float(), nan=0.0, posinf=64.0, neginf=-64.0).to(dtype=last_hidden.dtype)

        raw_ptr_batch: List[torch.Tensor] = []
        vis_emb_batch: List[torch.Tensor] = []
        for i in range(b):
            ptr_idx = pointer_indices[i]
            if ptr_idx.numel() == 0:
                if attention_mask is not None:
                    valid_pos = torch.nonzero(attention_mask[i].bool(), as_tuple=False).flatten()
                    fallback_pos = int(valid_pos[-1].item()) if valid_pos.numel() > 0 else (input_ids.shape[1] - 1)
                else:
                    fallback_pos = input_ids.shape[1] - 1
                ptr_idx = torch.tensor([fallback_pos], device=device)
            vis_emb_batch.append(inputs_embeds[i][latest_visual_indices[i]].float())
            raw_ptr_batch.append(last_hidden[i][ptr_idx[:1]].float())

        fp32_ctx = torch.amp.autocast(device_type=device.type, enabled=False) if device.type in ("cuda", "cpu") else nullcontext()
        with fp32_ctx:
            cur_query_stack = torch.cat(raw_ptr_batch, dim=0) if raw_ptr_batch else None
            temporal_delta = self._compute_temporal_pointer_residual(
                memory_state, b, device, current_query=cur_query_stack
            )

        attn_list: List[torch.Tensor] = []
        sub_list: List[torch.Tensor] = []
        soft_list: List[torch.Tensor] = []
        offset_list: List[torch.Tensor] = []
        stride_list: List[torch.Tensor] = []
        ptr_vecs: List[torch.Tensor] = []
        coords_list: List[torch.Tensor] = []
        att_vis_list: List[torch.Tensor] = []
        grid_hw_last = latest_grid_hws[-1]

        for i in range(b):
            vis_emb_i = vis_emb_batch[i]
            raw_ptr_hid_i = raw_ptr_batch[i]
            ptr_vecs.append(raw_ptr_hid_i.squeeze(0))
            ptr_query_i = raw_ptr_hid_i
            if temporal_delta is not None:
                ptr_query_i = ptr_query_i + temporal_delta[i : i + 1].float()

            with fp32_ctx:
                attn_i, _ = self.backbone.multi_patch_pointer_head(vis_emb_i, ptr_query_i)
            attn_f = attn_i.float()
            if not torch.isfinite(attn_f).all():
                overflow = True
                k_safe = max(1, int(attn_f.shape[-1]))
                attn_f = torch.full_like(attn_f, 1.0 / float(k_safe))

            gh, gw = latest_grid_hws[i]
            coords_i = self._get_patch_coords_grid(gh, gw, device)

            coords_list.append(coords_i)
            attn_list.append(attn_f)
            soft_list.append(torch.matmul(attn_f, coords_i).squeeze(0))
            att_vis_list.append(torch.matmul(attn_f, vis_emb_i.float()).squeeze(0))
            point, offsets, stride = self._decode_patch_point(
                attn_f, coords_i, vis_emb_i, ptr_query_i.squeeze(0), (gh, gw), None
            )
            offset_list.append(offsets)
            stride_list.append(stride)
            sub_list.append(point)

        if b == 1 or all(a.shape[-1] == attn_list[0].shape[-1] for a in attn_list):
            attn_probs = torch.stack(attn_list, dim=0)
            patch_coords = coords_list[0] if b == 1 else torch.stack(coords_list, dim=0)
        else:
            max_k = max(a.shape[-1] for a in attn_list)
            attn_probs = torch.stack([F.pad(a, (0, max_k - a.shape[-1]), value=0.0) for a in attn_list], dim=0)
            patch_coords = torch.stack(
                [F.pad(c, (0, 0, 0, max_k - c.shape[0]), value=-1.0) for c in coords_list], dim=0
            )

        attn_logits = torch.log(attn_probs + 1e-12)
        target_coords = torch.stack(soft_list, dim=0)
        subpixel_coords = torch.stack(sub_list, dim=0)
        ptr_stack = torch.stack(ptr_vecs, dim=0).float()

        out = self._decode_temporal_and_actions(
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
            target_drag=target_drag,
            drag_mask=drag_mask,
            attended_vis=torch.stack(att_vis_list, dim=0),
        )
        max_offsets = max(offsets.shape[0] for offsets in offset_list)
        out["subpixel_offsets"] = torch.stack(
            [F.pad(offsets, (0, 0, 0, max_offsets - offsets.shape[0])) for offsets in offset_list], dim=0
        )
        out["patch_stride"] = torch.stack(stride_list, dim=0)
        out["grid_hw_list"] = list(latest_grid_hws)
        out["visual_token_count"] = int(attn_probs.shape[-1])
        out["original_visual_token_count"] = latest_visual_max_count
        out["total_clip_visual_token_count"] = total_clip_visual_token_count
        out["latest_frame_visual_token_count"] = int(attn_probs.shape[-1])
        out["latest_frame_anchored"] = True
        out["clip_frame_counts"] = proc_counts
        out["visual_ranges"] = visual_ranges_batch
        out["prefill_sequence_length"] = int(attention_mask.shape[-1]) if attention_mask is not None else int(input_ids.shape[-1])
        out["static_prefix_cache_hit"] = False
        out["kv_stats"] = kv_stats
        if compressed_kv is not None:
            out["compressed_past_key_values"] = compressed_kv
        out = self._attach_type_text_burst(out, ptr_stack, batch_queries)
        return out


__all__ = [
    "ActionContextFusionHead",
    "LoRALinear",
    "MSGUIActorSinglePassVLA",
    "build_temporal_residual_head",
    "compress_multiframe_context_kv",
    "extract_visual_token_ranges",
    "install_fp16_overflow_guards",
    "load_ms_gui_actor_backbone",
    "ms_region_point_from_attn",
    "prepare_qwen25vl_inputs",
    "prepare_qwen25vl_video_inputs",
    "preserve_aspect_resize",
    "remove_fp16_overflow_guards",
    "resolve_backbone_dtype",
    "resolve_fp16_guards_enabled",
    "sanitize_fp16_value",
    "select_latest_frame_patches",
]
