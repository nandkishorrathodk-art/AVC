"""Regression tests for transformers v5 max_pixels smart-resize and DynamicCache prefix extraction."""
from __future__ import annotations

import types

from PIL import Image
import torch

from avcs.models.gui_actor_singlepass import (
    MSGUIActorSinglePassVLA,
    _smart_resize_for_qwen25vl,
)


def test_smart_resize_enforces_max_pixels_and_28_grid():
    img = Image.new("RGB", (1920, 1200), (10, 20, 30))

    r752 = _smart_resize_for_qwen25vl(img, min_pixels=256 * 28 * 28, max_pixels=752640, factor=28)
    w, h = r752.size
    assert w % 28 == 0 and h % 28 == 0
    assert w * h <= 752640
    assert (w // 28) * (h // 28) <= 960
    assert abs((w / h) - (1920 / 1200)) < 0.05

    r501 = _smart_resize_for_qwen25vl(img, min_pixels=256 * 28 * 28, max_pixels=501760, factor=28)
    w2, h2 = r501.size
    assert w2 % 28 == 0 and h2 % 28 == 0
    assert w2 * h2 <= 501760
    assert (w2 // 28) * (h2 // 28) == 640


def test_extract_legacy_kv_supports_transformers_v5_layers_and_key_value_lists():
    k0, v0 = torch.randn(1, 2, 16, 128), torch.randn(1, 2, 16, 128)
    k1, v1 = torch.randn(1, 2, 16, 128), torch.randn(1, 2, 16, 128)

    # transformers v5 style: `.layers` with `.keys`/`.values` (no `to_legacy_cache`)
    v5_cache = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(keys=k0, values=v0),
            types.SimpleNamespace(keys=k1, values=v1),
        ]
    )
    pairs, is_dyn = MSGUIActorSinglePassVLA._extract_legacy_kv(v5_cache)
    assert is_dyn is True
    assert pairs is not None and len(pairs) == 2
    assert torch.equal(pairs[0][0], k0) and torch.equal(pairs[1][1], v1)
    # Cloned immutability check
    k0.zero_()
    assert not torch.equal(pairs[0][0], k0)

    # key_cache / value_cache style
    kv_list_cache = types.SimpleNamespace(key_cache=[k1], value_cache=[v1])
    pairs2, is_dyn2 = MSGUIActorSinglePassVLA._extract_legacy_kv(kv_list_cache)
    assert is_dyn2 is True and pairs2 is not None and len(pairs2) == 1
    assert torch.equal(pairs2[0][0], k1)
