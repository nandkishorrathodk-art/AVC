"""Tests for Phase C2 multi-frame clip helpers and GUI-KV bridge."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image
import pytest
import torch

from avcs.models.gui_actor_singlepass import (
    MS_GUI_ACTOR_CHAT_TEMPLATE,
    compress_multiframe_context_kv,
    extract_visual_token_ranges,
    prepare_qwen25vl_inputs,
    prepare_qwen25vl_video_inputs,
    select_latest_frame_patches,
)
from avcs.models.gui_kv import GUIKVCompressor


IMG_ID = 151655
PTR_ID = 151669


class _FakeProcessor:
    """Minimal HF-like processor stub recording resized images and chat prompts."""

    def __init__(self) -> None:
        self.image_processor = SimpleNamespace(
            min_pixels=0,
            max_pixels=0,
            size={"shortest_edge": 0, "longest_edge": 0},
        )
        self.last_texts: List[str] = []
        self.last_images: List[Image.Image] = []
        self.last_template_kwargs: List[Dict[str, Any]] = []

    def apply_chat_template(
        self,
        conv: List[Dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        chat_template: str = "",
        add_vision_id: bool = False,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is False
        assert chat_template == MS_GUI_ACTOR_CHAT_TEMPLATE
        self.last_template_kwargs.append({"add_vision_id": add_vision_id})
        parts: List[str] = []
        img_count = 0
        for msg in conv:
            parts.append(f"<|im_start|>{msg['role']}\n")
            for item in msg["content"]:
                if item.get("type") == "image":
                    img_count += 1
                    prefix = f"Picture {img_count}: " if add_vision_id else ""
                    parts.append(f"{prefix}<|vision_start|><|image_pad|><|vision_end|>")
                elif "text" in item:
                    parts.append(str(item["text"]))
            parts.append("<|im_end|>\n")
        return "".join(parts)

    def __call__(
        self,
        *,
        text: List[str],
        images: List[Image.Image],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, Any]:
        assert padding is True and return_tensors == "pt"
        self.last_texts = list(text)
        self.last_images = list(images)
        rows = []
        grids = []
        for idx, img in enumerate(images):
            w, h = img.size
            gh = max(2, (h // 14) // 2 * 2)
            gw = max(2, (w // 14) // 2 * 2)
            grids.append([1, gh, gw])
            if idx == 0:
                rows.extend([10, 11, 12])
            rows.extend([IMG_ID] * ((gh // 2) * (gw // 2)))
            rows.append(20 + idx)
        rows.extend([30, PTR_ID, 31])
        return {
            "input_ids": torch.tensor([rows], dtype=torch.long),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


def test_extract_visual_token_ranges_0_to_4_frames_and_errors() -> None:
    assert extract_visual_token_ranges(torch.tensor([1, 2, 3]), IMG_ID) == []

    one = torch.tensor([1, 2, IMG_ID, IMG_ID, IMG_ID, 4, PTR_ID])
    assert extract_visual_token_ranges(one, IMG_ID) == [(2, 5)]

    four = torch.tensor(
        [
            5,
            IMG_ID,
            IMG_ID,
            6,
            7,
            IMG_ID,
            8,
            IMG_ID,
            IMG_ID,
            IMG_ID,
            9,
            IMG_ID,
            PTR_ID,
        ]
    )
    assert extract_visual_token_ranges(four, IMG_ID) == [(1, 3), (5, 6), (7, 10), (11, 12)]
    assert extract_visual_token_ranges(four.unsqueeze(0), IMG_ID) == [(1, 3), (5, 6), (7, 10), (11, 12)]

    with pytest.raises(ValueError, match="shape"):
        extract_visual_token_ranges(torch.zeros((2, 8), dtype=torch.long), IMG_ID)
    with pytest.raises(ValueError, match="1D"):
        extract_visual_token_ranges(torch.zeros((1, 2, 3), dtype=torch.long), IMG_ID)


def test_prepare_qwen25vl_video_inputs_preserves_full_res_and_multi_image_slots() -> None:
    proc = _FakeProcessor()
    frames = [Image.new("RGB", (640, 480), color=(i * 40, 10, 20)) for i in range(3)]
    max_px = 28 * 28 * 200  # 156,800 px

    out = prepare_qwen25vl_video_inputs(proc, [frames], ["Click Save"], max_pixels=max_px)
    assert out["clip_frame_counts"] == [3]
    txt = proc.last_texts[0]
    assert txt.count("<|image_pad|>") == 3
    assert "<|video_pad|>" not in txt
    assert "Picture 1: " in txt and "Picture 2: " in txt and "Picture 3: " in txt

    # Zero-compromise default: history_max_pixels=0 keeps all frames at max_px.
    areas = [im.size[0] * im.size[1] for im in proc.last_images]
    assert areas[0] == areas[1] == areas[2]
    assert all(a <= max_px and im.size[0] % 28 == 0 and im.size[1] % 28 == 0 for a, im in zip(areas, proc.last_images))

    # Explicit history_max_pixels downsizes ONLY historical frames.
    hist_px = 28 * 28 * 64
    prepare_qwen25vl_video_inputs(
        proc, [frames], ["Click Save"], max_pixels=max_px, history_max_pixels=hist_px
    )
    areas_mixed = [im.size[0] * im.size[1] for im in proc.last_images]
    assert areas_mixed[0] <= hist_px and areas_mixed[1] <= hist_px
    assert areas_mixed[2] == areas[2] and areas_mixed[2] > areas_mixed[0]
    assert proc.image_processor.max_pixels == max_px
    assert proc.image_processor.min_pixels <= min(256 * 28 * 28, hist_px)

    # max_pixels=0 + history_max_pixels=0 restores uncapped max_pixels and preserves 28-aligned frames.
    frames_aligned = [Image.new("RGB", (672, 476), color=(i * 40, 10, 20)) for i in range(3)]
    prepare_qwen25vl_video_inputs(proc, [frames_aligned], ["Click Save"], max_pixels=0, history_max_pixels=0)
    assert proc.image_processor.max_pixels == 16384 * 28 * 28
    assert all(im.size == (672, 476) for im in proc.last_images)

    # max_pixels=0 + history_max_pixels>0 leaves latest frame untouched.
    prepare_qwen25vl_video_inputs(
        proc, [frames_aligned], ["Click Save"], max_pixels=0, history_max_pixels=hist_px
    )
    assert proc.last_images[0].size[0] * proc.last_images[0].size[1] <= hist_px
    assert proc.last_images[2].size == (672, 476)
    assert proc.image_processor.max_pixels == 16384 * 28 * 28

    # Single-frame clip stays bit-for-bit identical in prompt text to prepare_qwen25vl_inputs.
    proc_single_a = _FakeProcessor()
    proc_single_b = _FakeProcessor()
    one_img = Image.new("RGB", (280, 280), color=(0, 0, 0))
    prepare_qwen25vl_inputs(proc_single_a, [one_img], ["Open Menu"], max_pixels=max_px)
    prepare_qwen25vl_video_inputs(proc_single_b, [[one_img]], ["Open Menu"], max_pixels=max_px)
    assert proc_single_b.last_texts == proc_single_a.last_texts
    assert "Picture 1:" not in proc_single_b.last_texts[0]

    # Fail-closed validation checks.
    with pytest.raises(ValueError, match="non-empty"):
        prepare_qwen25vl_video_inputs(proc, [], [])
    with pytest.raises(ValueError, match="match frame_clips"):
        prepare_qwen25vl_video_inputs(proc, [frames], ["q1", "q2"])
    with pytest.raises(ValueError, match="sequence of PIL images"):
        prepare_qwen25vl_video_inputs(proc, [one_img], ["q1"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-empty sequence"):
        prepare_qwen25vl_video_inputs(proc, [[]], ["q1"])


def test_select_latest_frame_patches_isolates_latest_and_fails_closed() -> None:
    # Single frame (1, 16, 20), merge=2 -> 80 patches, (8, 10)
    single_idx = torch.arange(10, 90, dtype=torch.long)
    sel_1, hw_1 = select_latest_frame_patches(single_idx, torch.tensor([1, 16, 20]), merge_size=2)
    assert torch.equal(sel_1, single_idx) and hw_1 == (8, 10)

    # Multi-frame clip with non-contiguous visual spans: 48 + 48 + 140 = 236 tokens
    f0 = torch.arange(5, 53, dtype=torch.long)
    f1 = torch.arange(60, 108, dtype=torch.long)
    f2 = torch.arange(120, 260, dtype=torch.long)
    all_idx = torch.cat([f0, f1, f2], dim=0)
    grids = torch.tensor([[1, 12, 16], [1, 12, 16], [1, 20, 28]], dtype=torch.long)
    latest_idx, latest_hw = select_latest_frame_patches(all_idx, grids, merge_size=2)
    assert latest_hw == (10, 14)
    assert torch.equal(latest_idx, f2)
    assert set(latest_idx.tolist()).isdisjoint(set(f0.tolist()) | set(f1.tolist()))

    # Odd / non-divisible grid fails closed.
    with pytest.raises(ValueError, match="divisible"):
        select_latest_frame_patches(torch.arange(48), torch.tensor([1, 13, 16]), merge_size=2)
    # Temporally merged latest frame (t=2) fails closed.
    with pytest.raises(ValueError, match="temporally merged"):
        select_latest_frame_patches(torch.arange(96), torch.tensor([2, 12, 16]), merge_size=2)
    # Token-count mismatch fails closed.
    with pytest.raises(ValueError, match="mismatch"):
        select_latest_frame_patches(torch.arange(100), grids, merge_size=2)
    # Unsorted indices fail closed.
    with pytest.raises(ValueError, match="strictly increasing"):
        select_latest_frame_patches(torch.tensor([5, 4, 6]), torch.tensor([1, 2, 6]), merge_size=2)
    with pytest.raises(ValueError, match="merge_size"):
        select_latest_frame_patches(torch.arange(4), torch.tensor([1, 4, 4]), merge_size=0)


def test_compress_multiframe_context_kv_protects_prompt_actor_and_latest_frame() -> None:
    torch.manual_seed(7)
    prompt = [1, 2, 3, 4, 5, 6]
    f0 = [IMG_ID] * 40
    sep1 = [50, 51]
    f1 = [IMG_ID] * 40
    sep2 = [60, 61]
    f2 = [IMG_ID] * 40
    actor_suffix = [70, PTR_ID, 71]
    input_ids = torch.tensor(prompt + f0 + sep1 + f1 + sep2 + f2 + actor_suffix, dtype=torch.long)
    ranges = extract_visual_token_ranges(input_ids, IMG_ID)
    assert ranges == [(6, 46), (48, 88), (90, 130)]

    seq_len = int(input_ids.numel())
    k0 = torch.randn(1, 2, seq_len, 16)
    v0 = torch.randn(1, 2, seq_len, 16)
    k0_orig = k0.clone()
    v5_cache = SimpleNamespace(layers=[SimpleNamespace(keys=k0, values=v0)])

    custom_comp = GUIKVCompressor(keep_ratio=0.25, latest_frame_keep_ratio=0.5, min_visual_per_frame=8)
    compressed, stats = compress_multiframe_context_kv(
        v5_cache, ranges, compressor=custom_comp, protect_latest_frame=True
    )
    assert torch.equal(k0, k0_orig)
    assert custom_comp.latest_frame_keep_ratio == 0.5  # caller compressor untouched
    assert stats.protected_tokens == len(prompt) + len(sep1) + len(sep2) + len(actor_suffix)
    assert stats.bytes_saved_pct > 0.0

    k_out = compressed[0][0]
    # Prompt prefix preserved verbatim.
    assert torch.equal(k_out[:, :, :6, :], k0[:, :, :6, :])
    # Latest frame (40 tokens) + actor suffix (3 tokens) = last 43 tokens preserved verbatim.
    assert torch.equal(k_out[:, :, -43:, :], k0[:, :, -43:, :])

    # Single-frame cache with protect_latest_frame=True retains 100% (0% saved).
    single_range = [(6, 46)]
    _, st_single = compress_multiframe_context_kv(
        SimpleNamespace(layers=[SimpleNamespace(keys=k0[:, :, :49, :], values=v0[:, :, :49, :])]),
        single_range,
        compressor=custom_comp,
        protect_latest_frame=True,
    )
    assert st_single.bytes_saved_pct == 0.0

    # Opting out of latest-frame protection honors caller's latest_frame_keep_ratio.
    _, st_unprot = compress_multiframe_context_kv(
        v5_cache, ranges, compressor=custom_comp, protect_latest_frame=False
    )
    assert st_unprot.visual_tokens_after < stats.visual_tokens_after


def test_prepare_qwen25vl_inputs_small_max_pixels_guard() -> None:
    proc = _FakeProcessor()
    img = Image.new("RGB", (640, 480), color=(12, 34, 56))
    small_cap = 28 * 28 * 200  # 156,800 <= 256*28*28
    prepare_qwen25vl_inputs(proc, [img], ["Click OK"], max_pixels=small_cap)
    w, h = proc.last_images[0].size
    assert w * h <= small_cap and w % 28 == 0 and h % 28 == 0
    assert proc.image_processor.min_pixels == small_cap // 2

    large_cap = 752640
    prepare_qwen25vl_inputs(proc, [img], ["Click OK"], max_pixels=large_cap)
    assert proc.image_processor.min_pixels == 256 * 28 * 28


def test_forward_clip_dry_run_and_mocked_multiframe_backbone() -> None:
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA

    # 1. dry_run parity with single-frame forward on the latest frame.
    torch.manual_seed(17)
    vla_dry = MSGUIActorSinglePassVLA(dry_run=True, query_dim=32, backbone_hidden_dim=64)
    vla_dry.eval()
    f0 = Image.new("RGB", (128, 96), color=(10, 10, 10))
    f1 = Image.new("RGB", (128, 96), color=(120, 80, 40))
    f2 = Image.new("RGB", (128, 96), color=(220, 200, 180))
    out_single = vla_dry.forward([f2], queries=["Click Save"])
    out_clip = vla_dry.forward_clip([[f0, f1, f2]], queries=["Click Save"])
    assert out_clip["clip_frame_counts"] == [3]
    assert out_clip["latest_frame_anchored"] is True
    assert out_clip["kv_stats"] is None
    assert torch.allclose(out_clip["action_logits"], out_single["action_logits"], atol=1e-6)
    assert torch.allclose(out_clip["target_coords"], out_single["target_coords"], atol=1e-6)

    # Fail-closed validation checks.
    with pytest.raises(ValueError, match="non-empty"):
        vla_dry.forward_clip([], queries=[])
    with pytest.raises(ValueError, match="non-empty sequence"):
        vla_dry.forward_clip([f2], queries=["Click Save"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must be PIL.Image"):
        vla_dry.forward_clip([["bad"]], queries=["Click Save"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="queries length"):
        vla_dry.forward_clip([[f0, f1]], queries=["q1", "q2"])
    with pytest.raises(ValueError, match="batch size 1"):
        vla_dry.forward_clip([[f0], [f1]], queries=["q1", "q2"], kv_compressor=GUIKVCompressor())

    # 2. Mocked non-dry Qwen2.5-VL path: verifies multi-image scatter, latest-only pointer, and KV compression.
    hdim = 16
    seen: Dict[str, Any] = {}

    class _FakeMultiFrameProcessor(_FakeProcessor):
        def __call__(self, *, text, images, padding=True, return_tensors="pt"):
            res = super().__call__(text=text, images=images, padding=padding, return_tensors=return_tensors)
            total_vis = int((res["input_ids"] == IMG_ID).sum().item())
            res["attention_mask"] = torch.ones_like(res["input_ids"])
            res["pixel_values"] = torch.randn(total_vis, 3)
            return res

    class _FakeVisual(torch.nn.Module):
        spatial_merge_size = 2
        dtype = torch.float32

        def forward(self, pixel_values, grid_thw):
            n_vis = int(((grid_thw[:, 0]) * (grid_thw[:, 1] // 2) * (grid_thw[:, 2] // 2)).sum().item())
            return torch.randn(n_vis, hdim)

    class _FakeInnerModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(200000, hdim)

        def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None, use_cache=False, output_hidden_states=False, return_dict=True):
            seen["use_cache"] = use_cache
            seen["seq_len"] = int(inputs_embeds.shape[1])
            kv = None
            if use_cache:
                t = int(inputs_embeds.shape[1])
                kv = SimpleNamespace(
                    layers=[SimpleNamespace(keys=torch.randn(1, 2, t, 8), values=torch.randn(1, 2, t, 8))]
                )
            return SimpleNamespace(last_hidden_state=torch.randn_like(inputs_embeds), past_key_values=kv)

    class _FakePointerHead(torch.nn.Module):
        def forward(self, vis_emb, ptr_query):
            seen["pointer_k"] = int(vis_emb.shape[0])
            scores = torch.softmax(torch.linspace(-1.0, 1.0, vis_emb.shape[0]).unsqueeze(0), dim=-1)
            return scores, None

    class _FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(image_token_id=IMG_ID, pointer_pad_token_id=PTR_ID)
            self.visual = _FakeVisual()
            self.model = _FakeInnerModel()
            self.multi_patch_pointer_head = _FakePointerHead()
            self.rope_deltas = None

        def get_rope_index(self, input_ids, image_grid_thw=None, attention_mask=None):
            b_sz, t = input_ids.shape
            return torch.arange(t).view(1, b_sz, t).expand(3, b_sz, t), torch.zeros(b_sz, 1)

    vla_real = MSGUIActorSinglePassVLA(dry_run=True, query_dim=32, backbone_hidden_dim=hdim, max_pixels=0)
    vla_real.dry_run = False
    vla_real.processor = _FakeMultiFrameProcessor()
    vla_real.backbone = _FakeBackbone()
    vla_real.eval()

    # 3 distinct frames: history (112x112 -> 4x4=16 tok each), latest (168x112 -> 4x6=24 tok)
    hf0 = Image.new("RGB", (112, 112), color=(10, 20, 30))
    hf1 = Image.new("RGB", (112, 112), color=(40, 50, 60))
    cur = Image.new("RGB", (168, 112), color=(200, 180, 160))
    comp = GUIKVCompressor(keep_ratio=0.25, latest_frame_keep_ratio=0.5, min_visual_per_frame=4)

    out_mf = vla_real.forward_clip([[hf0, hf1, cur]], queries=["Click Submit"], kv_compressor=comp, protect_latest_frame=True)
    assert seen["use_cache"] is True
    assert out_mf["clip_frame_counts"] == [3]
    assert out_mf["total_clip_visual_token_count"] == 16 + 16 + 24
    assert out_mf["latest_frame_visual_token_count"] == 24
    assert seen["pointer_k"] == 24  # strictly latest frame!
    assert out_mf["visual_token_count"] == 24
    assert out_mf["static_prefix_cache_hit"] is False
    assert out_mf["kv_stats"] is not None and out_mf["kv_stats"].bytes_saved_pct > 0.0
    assert out_mf["compressed_past_key_values"][0][0].shape[2] == out_mf["kv_stats"].seq_len_after
    # Latest 24 visual tokens + 4 trailing tokens (sep + ptr suffix) must remain intact vs compressed total.
    assert out_mf["kv_stats"].visual_tokens_after == 4 + 4 + 24

    # eval-only guard for kv_compressor.
    vla_real.train()
    with pytest.raises(ValueError, match="eval-only"):
        vla_real.forward_clip([[hf0, cur]], queries=["Click Submit"], kv_compressor=comp)


def test_fast_vla_engine_clip_context_ring_isolation_and_kv_stats() -> None:
    import numpy as np
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.gui_kv import GUIKVStats
    from avcs.runtime.vla_engine import FastVLAInferenceEngine

    # Fail-closed constructor validation.
    dummy = MSGUIActorSinglePassVLA(dry_run=True, query_dim=32, backbone_hidden_dim=64)
    with pytest.raises(ValueError, match="clip_frames"):
        FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=0)
    with pytest.raises(ValueError, match="clip_history_max_pixels"):
        FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=2, clip_history_max_pixels=-1)
    with pytest.raises(ValueError, match="clip_kv_keep_ratio"):
        FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=2, clip_kv_keep_ratio=0.0)

    # Default clip_frames=1 leaves single-frame response schema untouched.
    eng_single = FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=1)
    fr = np.zeros((64, 64, 3), dtype=np.uint8)
    r_single = eng_single.act(fr, instruction="Click", session_id="s1")
    assert "clip_frame_count" not in r_single

    # Opt-in clip_frames=3 accumulates per session, isolates sessions, and resets on clear_session.
    eng_clip = FastVLAInferenceEngine(model=dummy, precision="fp32", clip_frames=3)
    counts = [eng_clip.act(fr, instruction="Click", session_id="sess_a")["clip_frame_count"] for _ in range(4)]
    assert counts == [1, 2, 3, 3]
    assert eng_clip.act(fr, instruction="Click", session_id="sess_b")["clip_frame_count"] == 1
    assert "clip_frame_count" not in eng_clip.act(fr, instruction="Click", session_id=None)
    assert eng_clip.act(fr, instruction="Click", session_id="sess_a")["clip_kv_stats"] is None
    eng_clip.clear_session("sess_a")
    assert "sess_a" not in eng_clip._session_clip_frames
    assert eng_clip.act(fr, instruction="Click", session_id="sess_a")["clip_frame_count"] == 1

    # Non-dry single-pass stub with KV compression enabled forwards clip + compressor + stats.
    seen: Dict[str, Any] = {}

    class _FakeClipModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.generate_calls = 0
            self.query_proj = torch.nn.Identity()
            self.dry_run = False

        def forward_clip(self, frame_clips, queries=None, history_max_pixels=0, kv_compressor=None, **kw):
            seen["clip_len"] = len(frame_clips[0])
            seen["history_max_pixels"] = history_max_pixels
            seen["has_compressor"] = kv_compressor is not None
            logits = torch.full((1, 10), -5.0)
            logits[:, 8] = 5.0
            return {
                "action_logits": logits,
                "target_coords": torch.tensor([[0.5, 0.5]]),
                "clip_frame_counts": [len(frame_clips[0])],
                "latest_frame_anchored": True,
                "total_clip_visual_token_count": 48,
                "visual_token_count": 16,
                "kv_stats": GUIKVStats(
                    layers=1,
                    seq_len_before=60,
                    seq_len_after=36,
                    protected_tokens=12,
                    visual_tokens_before=48,
                    visual_tokens_after=24,
                    retention_ratio=0.5,
                    kv_bytes_before=2400,
                    kv_bytes_after=1440,
                    bytes_saved_pct=40.0,
                ),
            }

    eng_kv = FastVLAInferenceEngine(
        model=_FakeClipModel(),
        precision="fp32",
        clip_frames=2,
        clip_history_max_pixels=50176,
        enable_clip_kv_compression=True,
        clip_kv_keep_ratio=0.35,
    )
    eng_kv.act(fr, instruction="Click", session_id="stream1")
    out2 = eng_kv.act(fr + 10, instruction="Click", session_id="stream1")
    assert seen == {"clip_len": 2, "history_max_pixels": 50176, "has_compressor": True}
    assert out2["latest_frame_anchored"] is True
    assert out2["total_clip_visual_token_count"] == 48
    assert out2["token_count"] == 16
    assert out2["clip_kv_stats"]["bytes_saved_pct"] == 40.0

