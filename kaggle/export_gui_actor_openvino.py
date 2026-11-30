"""Zero-GPU-Quota Kaggle CPU Export Script: GUI-Actor-3B -> OpenVINO Hybrid IR.

Designed to run on Kaggle CPU-only (`Accelerator: None`, `30 GB` RAM, `0 min` GPU quota),
or locally with `--dry-run` on a tiny synthetic Qwen2.5-VL model (`<100 MB` RAM).

Exports:
- `processor/` (`AutoProcessor` + tokenizer/image_processor, ~12 MB)
- `embed_tokens.xml/.bin` (`INT8` compressed when NNCF is available)
- `visual.xml/.bin` (`FP16` compressed OpenVINO IR with dynamic patch/aspect shapes)
- `language_model.xml/.bin` (`INT4_SYM` group_size=128 via NNCF, raw `last_hidden_state`)
- `pointer_head.pt` (`FP32` `VisionHead_MultiPatch` weights, ~34 MB)
- `manifest.json`
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from avcs.runtime.openvino_vla import (  # noqa: E402
    OpenVINOGUIActorSinglePassVLA,
    Qwen25VLLanguageExportWrapper,
    Qwen25VLVisualExportWrapper,
    VisionHeadMultiPatch,
    compute_qwen25vl_text_rope_index,
    compute_qwen25vl_vision_dynamic_inputs,
)


def _ensure_kaggle_cpu_packages() -> None:
    missing: List[str] = []
    for mod, pkg in (
        ("openvino", "openvino>=2025.0"),
        ("nncf", "nncf>=2.14"),
        ("qwen_vl_utils", "qwen-vl-utils"),
    ):
        if importlib.util.find_spec(mod) is None:
            missing.append(pkg)
    if missing:
        print(f"[EXPORT] Installing missing CPU export deps: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(af, bf).item() / denom)


def _try_nncf_compress(ov_model: Any, *, mode_name: str, group_size: int = 128) -> Tuple[Any, str]:
    """Compresses OpenVINO model weights using NNCF when available."""
    mode_norm = (mode_name or "fp16").strip().lower()
    if mode_norm in ("fp32", "fp16", "none"):
        return ov_model, mode_norm
    try:
        import nncf
    except ImportError:
        print(f"[EXPORT] Warning: nncf not installed; keeping {mode_norm} -> fp16 uncompressed weights.", flush=True)
        return ov_model, "fp16"

    mode_map = {
        "int4_sym": nncf.CompressWeightsMode.INT4_SYM,
        "int4_asym": nncf.CompressWeightsMode.INT4_ASYM,
        "int8": nncf.CompressWeightsMode.INT8_SYM,
        "int8_sym": nncf.CompressWeightsMode.INT8_SYM,
        "int8_asym": nncf.CompressWeightsMode.INT8_ASYM,
    }
    nncf_mode = mode_map.get(mode_norm)
    if nncf_mode is None:
        raise ValueError(f"Unsupported NNCF compression mode '{mode_name}'")

    kwargs: Dict[str, Any] = {"mode": nncf_mode}
    if "int4" in mode_norm:
        kwargs["group_size"] = int(group_size)
    compressed = nncf.compress_weights(ov_model, **kwargs)
    return compressed, mode_norm


class _EmbedTokensWrapper(nn.Module):
    def __init__(self, embed_layer: nn.Module) -> None:
        super().__init__()
        self.embed = embed_layer

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(input_ids)


def export_split_openvino_ir(
    *,
    embed_tokens: nn.Module,
    visual: nn.Module,
    language_model: nn.Module,
    pointer_head: nn.Module,
    config: Any,
    output_dir: Union[str, Path],
    processor: Optional[Any] = None,
    lm_mode: str = "int4_sym",
    visual_mode: str = "fp16",
    embed_mode: str = "int8_asym",
    group_size: int = 128,
    example_patch_dim: int = 1176,
    example_grid_hw: Tuple[int, int] = (8, 12),
    synthetic_mode: bool = False,
) -> Path:
    """Exports split OpenVINO IR components + FP32 pointer head into ``output_dir``."""
    import openvino as ov

    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    if processor is not None:
        proc_dir = out_path / "processor"
        processor.save_pretrained(str(proc_dir))
        print(f"[EXPORT] Saved processor -> {proc_dir}", flush=True)

    # Save FP32 VisionHead_MultiPatch state_dict (~34 MB for 3B)
    ptr_cpu = {k: v.detach().cpu().float() for k, v in pointer_head.state_dict().items()}
    torch.save(ptr_cpu, out_path / "pointer_head.pt")
    print(f"[EXPORT] Saved FP32 pointer_head.pt ({len(ptr_cpu)} tensors)", flush=True)

    hidden_size = int(getattr(config, "hidden_size", getattr(getattr(config, "text_config", config), "hidden_size", 2048)))
    vis_cfg = getattr(config, "vision_config", config)
    spatial_merge_size = int(getattr(vis_cfg, "spatial_merge_size", getattr(visual, "spatial_merge_size", 2)))
    window_size = int(getattr(vis_cfg, "window_size", getattr(visual, "window_size", 112)))
    patch_size = int(getattr(vis_cfg, "patch_size", getattr(visual, "patch_size", 14)))
    vis_hidden = int(getattr(vis_cfg, "hidden_size", 1280))
    vis_heads = int(getattr(vis_cfg, "num_heads", 16))
    vis_head_dim = int(getattr(vis_cfg, "head_dim", None) or (vis_hidden // max(1, vis_heads)))
    rope_params = getattr(vis_cfg, "rope_parameters", None)
    rope_theta = float(rope_params.get("rope_theta", 10000.0)) if isinstance(rope_params, dict) else 10000.0
    tokens_per_second = int(getattr(vis_cfg, "tokens_per_second", 2))
    img_tok_id = int(getattr(config, "image_token_id", 151655))
    vid_tok_id = int(getattr(config, "video_token_id", 151656))
    ptr_pad_id = int(getattr(config, "pointer_pad_token_id", 151669))

    # 1. Export embed_tokens
    t0 = time.perf_counter()
    embed_wrap = _EmbedTokensWrapper(embed_tokens.cpu().float().eval())
    ex_ids = torch.randint(0, 64, (1, 16), dtype=torch.long)
    with torch.no_grad():
        ov_embed = ov.convert_model(embed_wrap, example_input=ex_ids)
    ov_embed.inputs[0].set_names({"input_ids"})
    ov_embed, actual_embed_mode = _try_nncf_compress(ov_embed, mode_name=embed_mode, group_size=group_size)
    ov.save_model(ov_embed, str(out_path / "embed_tokens.xml"), compress_to_fp16=(actual_embed_mode == "fp16"))
    del embed_wrap, ov_embed
    if hasattr(embed_tokens, "weight"):
        embed_tokens.weight = nn.Parameter(torch.empty(0), requires_grad=False)
    gc.collect()
    print(f"[EXPORT] Saved embed_tokens.xml ({actual_embed_mode}) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Export visual tower with dynamic aspect / patch sequence wrapper
    t0 = time.perf_counter()
    vis_wrap = Qwen25VLVisualExportWrapper(visual.cpu().float().eval()).eval()
    gh_m, gw_m = example_grid_hw
    gh_raw = gh_m * spatial_merge_size
    gw_raw = gw_m * spatial_merge_size
    n_raw = gh_raw * gw_raw
    ex_grid_thw = torch.tensor([[1, gh_raw, gw_raw]], dtype=torch.long)
    vis_dyn = compute_qwen25vl_vision_dynamic_inputs(
        ex_grid_thw,
        spatial_merge_size=spatial_merge_size,
        window_size=window_size,
        patch_size=patch_size,
        vision_head_dim=vis_head_dim,
        rope_theta=rope_theta,
    )
    ex_pix = torch.randn(n_raw, example_patch_dim, dtype=torch.float32)
    vis_example = (
        ex_pix,
        vis_dyn["cos_perm"],
        vis_dyn["sin_perm"],
        vis_dyn["window_index"],
        vis_dyn["reverse_index"],
        vis_dyn["full_attn_mask"],
        vis_dyn["win_attn_mask"],
    )
    with torch.no_grad():
        ov_vis = ov.convert_model(vis_wrap, example_input=vis_example)
    for idx, name in enumerate(
        ("pixel_values", "cos_perm", "sin_perm", "window_index", "reverse_index", "full_attn_mask", "win_attn_mask")
    ):
        ov_vis.inputs[idx].set_names({name})
    ov_vis, actual_vis_mode = _try_nncf_compress(ov_vis, mode_name=visual_mode, group_size=group_size)
    ov.save_model(ov_vis, str(out_path / "visual.xml"), compress_to_fp16=(actual_vis_mode == "fp16"))
    del vis_wrap, ov_vis
    for _pname, _mod in list(visual.named_modules()):
        for _attr in list(_mod._parameters.keys()):
            _mod._parameters[_attr] = None
    gc.collect()
    print(f"[EXPORT] Saved visual.xml ({actual_vis_mode}) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 3. Export language_model decoder -> raw last_hidden_state
    t0 = time.perf_counter()
    lm_wrap = Qwen25VLLanguageExportWrapper(language_model.cpu().float().eval()).eval()
    ex_emb = torch.randn(1, 24, hidden_size, dtype=torch.float32)
    ex_mask = torch.ones(1, 24, dtype=torch.long)
    ex_pos = torch.arange(24, dtype=torch.long).view(1, 1, 24).expand(3, 1, 24).clone()
    with torch.no_grad():
        ov_lm = ov.convert_model(lm_wrap, example_input=(ex_emb, ex_mask, ex_pos))
    for idx, name in enumerate(("inputs_embeds", "attention_mask", "position_ids")):
        ov_lm.inputs[idx].set_names({name})
    del lm_wrap
    for _pname, _mod in list(language_model.named_modules()):
        for _attr in list(_mod._parameters.keys()):
            _mod._parameters[_attr] = None
    gc.collect()
    ov_lm, actual_lm_mode = _try_nncf_compress(ov_lm, mode_name=lm_mode, group_size=group_size)
    ov.save_model(ov_lm, str(out_path / "language_model.xml"), compress_to_fp16=(actual_lm_mode == "fp16"))
    del ov_lm
    gc.collect()
    print(f"[EXPORT] Saved language_model.xml ({actual_lm_mode}) in {time.perf_counter() - t0:.1f}s", flush=True)

    manifest = {
        "schema_version": 1,
        "hidden_size": hidden_size,
        "vision_hidden_size": vis_hidden,
        "image_token_id": img_tok_id,
        "video_token_id": vid_tok_id,
        "pointer_pad_token_id": ptr_pad_id,
        "spatial_merge_size": spatial_merge_size,
        "window_size": window_size,
        "patch_size": patch_size,
        "vision_head_dim": vis_head_dim,
        "rope_theta": rope_theta,
        "tokens_per_second": tokens_per_second,
        "pointer_projection_dim": int(getattr(pointer_head, "d_model", hidden_size)),
        "pointer_num_heads": 8,
        "quantization": {
            "embed_tokens": actual_embed_mode,
            "visual": actual_vis_mode,
            "language_model": actual_lm_mode,
            "group_size": int(group_size),
        },
        # Current bundle supports pointer-only inference. Text bursts need a
        # local autoregressive export with an lm_head and KV-cache interface.
        "type_text_burst": {
            "available": False,
            "decoder": "local_autoregressive",
            "required_artifacts": ["lm_head.xml", "language_model_kv.xml", "tokenizer files"],
        },
        "processor_mode": "synthetic" if synthetic_mode else "qwen2_5_vl",
        "synthetic_grid_hw": list(example_grid_hw),
        "synthetic_patch_dim": int(example_patch_dim),
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


def _build_tiny_synthetic_qwen_components(
    *,
    hidden_size: int = 64,
    vision_hidden_size: int = 64,
    vocab_size: int = 256,
    image_token_id: int = 200,
    pointer_pad_token_id: int = 201,
) -> Tuple[Any, nn.Module, nn.Module, nn.Module, nn.Module, int]:
    """Builds a tiny (<20 MB) Qwen2.5-VL model + VisionHeadMultiPatch for fast local verification."""
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
        Qwen2_5_VLConfig,
        Qwen2_5_VLTextConfig,
        Qwen2_5_VLVisionConfig,
    )
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLTextModel,
        Qwen2_5_VisionTransformerPretrainedModel,
    )

    patch_dim = 3 * 2 * 14 * 14  # 1176
    text_cfg = Qwen2_5_VLTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
    )
    vis_cfg = Qwen2_5_VLVisionConfig(
        depth=2,
        hidden_size=vision_hidden_size,
        intermediate_size=vision_hidden_size * 2,
        num_heads=4,
        in_channels=3,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
        window_size=28,
        out_hidden_size=hidden_size,
        fullatt_block_indexes=[1],
        tokens_per_second=2,
    )
    full_cfg = Qwen2_5_VLConfig(
        text_config=text_cfg.to_dict(),
        vision_config=vis_cfg.to_dict(),
        image_token_id=image_token_id,
        video_token_id=image_token_id + 2,
    )
    full_cfg.hidden_size = hidden_size
    full_cfg.pointer_pad_token_id = pointer_pad_token_id

    text_model = Qwen2_5_VLTextModel(text_cfg).eval()
    vis_model = Qwen2_5_VisionTransformerPretrainedModel(vis_cfg).eval()
    ptr_head = VisionHeadMultiPatch(d_model=hidden_size, projection_dim=hidden_size, num_attention_heads=4, dropout_rate=0.0).eval()
    return full_cfg, text_model.embed_tokens, vis_model, text_model, ptr_head, patch_dim


def zip_directory(src_dir: Path, zip_path: Path, compress: bool = False) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(zip_path, "w", compression=mode) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_dir))
    return zip_path


def run_dry_export_and_parity(
    output_dir: Path,
    *,
    lm_mode: str = "int8",
    visual_mode: str = "fp16",
    ov_device: str = "CPU",
) -> Dict[str, Any]:
    """Tests full OpenVINO split export + multi-resolution numerical parity on tiny synthetic model."""
    cfg, embed, vis, lm, ptr_head, patch_dim = _build_tiny_synthetic_qwen_components()
    resolutions = [(4, 6), (6, 8)]  # Two distinct aspect/grid resolutions to verify dynamic shapes
    ref_outputs: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, (gh_m, gw_m) in enumerate(resolutions):
            gh_raw = gh_m * 2
            gw_raw = gw_m * 2
            n_vis = gh_m * gw_m
            pix = torch.randn(gh_raw * gw_raw, patch_dim, dtype=torch.float32)
            grid_thw = torch.tensor([[1, gh_raw, gw_raw]], dtype=torch.long)
            seq = [1, 2] + [cfg.image_token_id] * n_vis + [3, 12, 13, 4, cfg.pointer_pad_token_id, 5]
            input_ids = torch.tensor([seq], dtype=torch.long)
            attn_mask = torch.ones_like(input_ids)

            emb = embed(input_ids)
            vis_out = vis(pix, grid_thw=grid_thw)
            vis_feat = vis_out.pooler_output if hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None else vis_out
            img_mask = (input_ids == cfg.image_token_id).unsqueeze(-1).expand_as(emb)
            emb_scat = emb.masked_scatter(img_mask, vis_feat)
            pos_ids = compute_qwen25vl_text_rope_index(
                input_ids,
                image_grid_thw=grid_thw,
                attention_mask=attn_mask,
                image_token_id=cfg.image_token_id,
                video_token_id=cfg.video_token_id,
                spatial_merge_size=2,
                tokens_per_second=2,
            )
            lm_out = lm(
                input_ids=None,
                inputs_embeds=emb_scat,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            vis_tok = emb_scat[0][input_ids[0] == cfg.image_token_id]
            ptr_tok = lm_out[0][input_ids[0] == cfg.pointer_pad_token_id]
            attn_probs, _ = ptr_head(vis_tok, ptr_tok)
            ref_outputs.append(
                {
                    "tag": f"grid_{gh_m}x{gw_m}",
                    "pix": pix,
                    "grid_thw": grid_thw,
                    "input_ids": input_ids,
                    "attn_mask": attn_mask,
                    "vis_feat": vis_feat.detach().clone(),
                    "lm_out": lm_out.detach().clone(),
                    "attn_probs": attn_probs.detach().clone(),
                }
            )

    export_split_openvino_ir(
        embed_tokens=embed,
        visual=vis,
        language_model=lm,
        pointer_head=ptr_head,
        config=cfg,
        output_dir=output_dir,
        lm_mode=lm_mode,
        visual_mode=visual_mode,
        embed_mode="fp16",
        example_patch_dim=patch_dim,
        example_grid_hw=resolutions[0],
        synthetic_mode=True,
    )

    ov_vla = OpenVINOGUIActorSinglePassVLA(ov_ir_dir=output_dir, ov_device=ov_device, enable_rolling_kv=True)
    parity: List[Dict[str, Any]] = []
    with torch.no_grad():
        for ref in ref_outputs:
            emb_np = ov_vla._run_ov(ov_vla._ov_embed, {"input_ids": ref["input_ids"].numpy().astype(np.int64)})
            emb_t = torch.from_numpy(emb_np).float()
            vis_dyn = compute_qwen25vl_vision_dynamic_inputs(
                ref["grid_thw"],
                spatial_merge_size=ov_vla.spatial_merge_size,
                window_size=ov_vla.window_size,
                patch_size=ov_vla.patch_size,
                vision_head_dim=ov_vla.vision_head_dim,
                rope_theta=ov_vla.rope_theta,
            )
            vis_np = ov_vla._run_ov(
                ov_vla._ov_visual,
                {
                    "pixel_values": ref["pix"].numpy().astype(np.float32),
                    "cos_perm": vis_dyn["cos_perm"].numpy(),
                    "sin_perm": vis_dyn["sin_perm"].numpy(),
                    "window_index": vis_dyn["window_index"].numpy().astype(np.int64),
                    "reverse_index": vis_dyn["reverse_index"].numpy().astype(np.int64),
                    "full_attn_mask": vis_dyn["full_attn_mask"].numpy(),
                    "win_attn_mask": vis_dyn["win_attn_mask"].numpy(),
                },
            )
            vis_t = torch.from_numpy(vis_np).float()
            img_mask = (ref["input_ids"] == cfg.image_token_id).unsqueeze(-1).expand_as(emb_t)
            emb_scat = emb_t.masked_scatter(img_mask, vis_t)
            pos_ids = compute_qwen25vl_text_rope_index(
                ref["input_ids"],
                image_grid_thw=ref["grid_thw"],
                attention_mask=ref["attn_mask"],
                image_token_id=cfg.image_token_id,
                video_token_id=cfg.video_token_id,
            )
            lm_np = ov_vla._run_ov(
                ov_vla._ov_lm,
                {
                    "inputs_embeds": emb_scat.numpy().astype(np.float32),
                    "attention_mask": ref["attn_mask"].numpy().astype(np.int64),
                    "position_ids": pos_ids.numpy().astype(np.int64),
                },
            )
            lm_t = torch.from_numpy(lm_np).float()
            attn_ov, _ = ov_vla.backbone.multi_patch_pointer_head(
                emb_scat[0][ref["input_ids"][0] == cfg.image_token_id],
                lm_t[0][ref["input_ids"][0] == cfg.pointer_pad_token_id],
            )
            parity.append(
                {
                    "tag": ref["tag"],
                    "visual_cos_sim": round(_cosine_similarity(ref["vis_feat"], vis_t), 6),
                    "lm_cos_sim": round(_cosine_similarity(ref["lm_out"], lm_t), 6),
                    "top1_match": int(ref["attn_probs"].argmax().item()) == int(attn_ov.argmax().item()),
                    "attn_max_diff": round(float((ref["attn_probs"] - attn_ov).abs().max().item()), 6),
                }
            )

    demo_img = Image.new("RGB", (320, 200), (40, 80, 120))
    demo_out = ov_vla([demo_img], queries=["Click Save"])
    return {
        "dry_run": True,
        "ov_device": ov_vla.ov_device,
        "compiled_devices": ov_vla.compiled_devices,
        "parity": parity,
        "forward_action": demo_out["action_names"][0],
    }


def export_gui_actor_kaggle_cpu(args: argparse.Namespace) -> Dict[str, Any]:
    """Full Kaggle CPU-only export (`0` GPU quota, <=30 GB RAM) for GUI-Actor-3B."""
    from avcs.models.gui_actor_singlepass import (
        MS_GUI_ACTOR_CHAT_TEMPLATE,
        MS_GUI_ACTOR_SYSTEM_PROMPT,
        MS_POINTER_ASSISTANT_PREFIX,
        load_ms_gui_actor_backbone,
    )
    from qwen_vl_utils import process_vision_info

    t_start = time.perf_counter()
    output_dir = Path(args.output_dir)

    print(f"[EXPORT] Loading {args.model_name} on CPU (0 GPU quota)...", flush=True)
    backbone, processor = load_ms_gui_actor_backbone(
        model_name=args.model_name,
        max_pixels=int(args.max_pixels),
        backbone_dtype="float32",
    )
    backbone.eval()

    # 1. Cache PyTorch reference outputs on two resolutions before dropping backbone modules
    refs: List[Dict[str, Any]] = []
    with torch.no_grad():
        for w, h in ((448, 280), (672, 420)):
            img = Image.new("RGB", (w, h), (32, 64, 110))
            conv = [
                {"role": "system", "content": [{"type": "text", "text": MS_GUI_ACTOR_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Click OK"}]},
            ]
            txt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False, chat_template=MS_GUI_ACTOR_CHAT_TEMPLATE)
            vis_imgs, _ = process_vision_info(conv)
            batch = processor(text=[txt + MS_POINTER_ASSISTANT_PREFIX], images=vis_imgs, padding=True, return_tensors="pt")
            input_ids = batch["input_ids"]
            attn_mask = batch["attention_mask"]
            pixel_values = batch["pixel_values"].float()
            grid_thw = batch["image_grid_thw"]

            emb = backbone.model.embed_tokens(input_ids).float()
            img_emb = backbone.visual(pixel_values.to(dtype=backbone.visual.dtype), grid_thw=grid_thw).float()
            img_mask = (input_ids == backbone.config.image_token_id).unsqueeze(-1).expand_as(emb)
            emb_scat = emb.masked_scatter(img_mask, img_emb)
            pos_ids, _ = backbone.get_rope_index(input_ids, image_grid_thw=grid_thw, attention_mask=attn_mask)
            lm_out = backbone.model(
                input_ids=None,
                position_ids=pos_ids,
                attention_mask=attn_mask,
                inputs_embeds=emb_scat,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state.float()
            vis_tok = emb_scat[0][input_ids[0] == backbone.config.image_token_id]
            ptr_tok = lm_out[0][input_ids[0] == backbone.config.pointer_pad_token_id]
            attn_probs, _ = backbone.multi_patch_pointer_head.float()(vis_tok, ptr_tok)
            refs.append(
                {
                    "tag": f"{w}x{h}",
                    "img": img,
                    "vis_emb": img_emb.detach().cpu().clone(),
                    "lm_out": lm_out.detach().cpu().clone(),
                    "attn_probs": attn_probs.detach().cpu().clone(),
                    "pixel_values": pixel_values,
                    "grid_thw": grid_thw,
                    "input_ids": input_ids,
                    "attn_mask": attn_mask,
                }
            )

    cfg = backbone.config
    embed_mod = backbone.model.embed_tokens
    visual_mod = backbone.model.visual if hasattr(backbone.model, "visual") else backbone.visual
    lm_mod = backbone.model.language_model if hasattr(backbone.model, "language_model") else backbone.model
    ptr_mod = backbone.multi_patch_pointer_head

    # Drop backbone wrapper & lm_head immediately so each component frees RAM right after export
    if hasattr(backbone, "lm_head"):
        del backbone.lm_head
    del backbone
    gc.collect()

    export_split_openvino_ir(
        embed_tokens=embed_mod,
        visual=visual_mod,
        language_model=lm_mod,
        pointer_head=ptr_mod,
        config=cfg,
        output_dir=output_dir,
        processor=processor,
        lm_mode=args.lm_mode,
        visual_mode=args.visual_mode,
        embed_mode=args.embed_mode,
        group_size=int(args.group_size),
        example_patch_dim=int(refs[0]["pixel_values"].shape[-1]),
        example_grid_hw=(int(refs[0]["grid_thw"][0][1].item()) // 2, int(refs[0]["grid_thw"][0][2].item()) // 2),
        synthetic_mode=False,
    )

    del embed_mod, visual_mod, lm_mod, ptr_mod
    gc.collect()

    # 2. Verify numerical parity on exported OpenVINO IR across both resolutions
    ov_vla = OpenVINOGUIActorSinglePassVLA(ov_ir_dir=output_dir, ov_device="CPU", max_pixels=int(args.max_pixels))
    parity: List[Dict[str, Any]] = []
    with torch.no_grad():
        for ref in refs:
            emb_np = ov_vla._run_ov(ov_vla._ov_embed, {"input_ids": ref["input_ids"].numpy().astype(np.int64)})
            emb_t = torch.from_numpy(emb_np).float()
            vis_dyn = compute_qwen25vl_vision_dynamic_inputs(
                ref["grid_thw"],
                spatial_merge_size=ov_vla.spatial_merge_size,
                window_size=ov_vla.window_size,
                patch_size=ov_vla.patch_size,
                vision_head_dim=ov_vla.vision_head_dim,
                rope_theta=ov_vla.rope_theta,
            )
            vis_np = ov_vla._run_ov(
                ov_vla._ov_visual,
                {
                    "pixel_values": ref["pixel_values"].numpy().astype(np.float32),
                    "cos_perm": vis_dyn["cos_perm"].numpy(),
                    "sin_perm": vis_dyn["sin_perm"].numpy(),
                    "window_index": vis_dyn["window_index"].numpy().astype(np.int64),
                    "reverse_index": vis_dyn["reverse_index"].numpy().astype(np.int64),
                    "full_attn_mask": vis_dyn["full_attn_mask"].numpy(),
                    "win_attn_mask": vis_dyn["win_attn_mask"].numpy(),
                },
            )
            vis_t = torch.from_numpy(vis_np).float()
            img_mask = (ref["input_ids"] == ov_vla.image_token_id).unsqueeze(-1).expand_as(emb_t)
            emb_scat = emb_t.masked_scatter(img_mask, vis_t)
            pos_ids = compute_qwen25vl_text_rope_index(
                ref["input_ids"],
                image_grid_thw=ref["grid_thw"],
                attention_mask=ref["attn_mask"],
                image_token_id=ov_vla.image_token_id,
                video_token_id=ov_vla.video_token_id,
                spatial_merge_size=ov_vla.spatial_merge_size,
                tokens_per_second=ov_vla.tokens_per_second,
            )
            lm_np = ov_vla._run_ov(
                ov_vla._ov_lm,
                {
                    "inputs_embeds": emb_scat.numpy().astype(np.float32),
                    "attention_mask": ref["attn_mask"].numpy().astype(np.int64),
                    "position_ids": pos_ids.numpy().astype(np.int64),
                },
            )
            lm_t = torch.from_numpy(lm_np).float()
            attn_ov, _ = ov_vla.backbone.multi_patch_pointer_head(
                emb_scat[0][ref["input_ids"][0] == ov_vla.image_token_id],
                lm_t[0][ref["input_ids"][0] == ov_vla.pointer_pad_token_id],
            )
            parity.append(
                {
                    "tag": ref["tag"],
                    "visual_cos_sim": round(_cosine_similarity(ref["vis_emb"], vis_t), 6),
                    "lm_cos_sim": round(_cosine_similarity(ref["lm_out"], lm_t), 6),
                    "pt_top1_patch": int(ref["attn_probs"].argmax().item()),
                    "ov_top1_patch": int(attn_ov.argmax().item()),
                    "top1_match": int(ref["attn_probs"].argmax().item()) == int(attn_ov.argmax().item()),
                }
            )

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    summary = {
        "model_name": args.model_name,
        "output_dir": str(output_dir),
        "ir_size_gb": round(total_bytes / (1024**3), 3),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "parity": parity,
    }
    if args.zip_path:
        zp = zip_directory(output_dir, Path(args.zip_path), compress=bool(args.zip_compress))
        summary["zip_path"] = str(zp)
        summary["zip_size_gb"] = round(zp.stat().st_size / (1024**3), 3)

    (output_dir / "export_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GUI-Actor-3B to OpenVINO INT4/FP16 Hybrid IR (CPU-only)")
    parser.add_argument("--model-name", type=str, default="microsoft/GUI-Actor-3B-Qwen2.5-VL")
    parser.add_argument("--output-dir", type=str, default="runs/ov_gui_actor_3b_int4")
    parser.add_argument("--zip-path", type=str, default="ov_gui_actor_3b_int4.zip")
    parser.add_argument("--zip-compress", action="store_true", help="Use ZIP_DEFLATED instead of fast ZIP_STORED")
    parser.add_argument("--lm-mode", type=str, default="int4_sym", choices=["int4_sym", "int4_asym", "int8", "fp16"])
    parser.add_argument("--visual-mode", type=str, default="fp16", choices=["fp16", "int8", "fp32"])
    parser.add_argument("--embed-mode", type=str, default="int8_asym", choices=["int8_asym", "int8_sym", "fp16"])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-pixels", type=int, default=560 * 896)
    parser.add_argument("--ov-device", type=str, default="CPU", choices=["CPU", "GPU", "NPU", "AUTO"])
    parser.add_argument("--dry-run", action="store_true", help="Test full split export + parity on tiny synthetic model (<100 MB RAM)")
    parser.add_argument("--skip-pip", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        res = run_dry_export_and_parity(
            Path(args.output_dir),
            lm_mode="fp16" if args.lm_mode == "int4_sym" else args.lm_mode,
            visual_mode=args.visual_mode,
            ov_device=args.ov_device,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    if not args.skip_pip:
        _ensure_kaggle_cpu_packages()
    export_gui_actor_kaggle_cpu(args)


if __name__ == "__main__":
    main()
