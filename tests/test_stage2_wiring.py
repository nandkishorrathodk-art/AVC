from __future__ import annotations

import pytest
import torch

from avcs.models.stage2_wiring import ConditionalTypeTextBurst, compress_visual_sequence


def test_type_text_burst_is_conditional_and_bounded():
    calls = []

    def decoder(context, instruction):
        calls.append((context.clone(), instruction))
        return "  hello world  "

    burst = ConditionalTypeTextBurst(decoder, max_chars=20)
    context = torch.ones(4)
    skipped = burst.decode_if_needed("click", context, "save")
    assert skipped.text is None
    assert skipped.decoder_calls == 0
    assert calls == []

    typed = burst.decode_if_needed("type_text", context, "enter title")
    assert typed.text == "hello world"
    assert typed.status == "ok"
    assert typed.decoder_calls == 1
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "empty_output"),
        ("x" * 5, "output_too_long"),
        ("hello\x00", "invalid_control_character"),
        (None, "invalid_output_type"),
    ],
)
def test_type_text_burst_rejects_invalid_output(value, expected):
    burst = ConditionalTypeTextBurst(lambda *_: value, max_chars=4)
    result = burst.decode_if_needed("type_text", torch.zeros(2), "type")
    assert result.text is None
    assert result.status == expected


def test_type_text_burst_decoder_failure_fails_closed():
    def decoder(*_):
        raise RuntimeError("local decoder unavailable")

    result = ConditionalTypeTextBurst(decoder).decode_if_needed("type_text", torch.zeros(2), "type")
    assert result.text is None
    assert result.status == "decoder_error"


def test_bridge_routes_local_type_text_payload_to_live_command():
    import numpy as np

    from avcs_sdk.llm_bridge import LLMBridge, LiveCommentary

    class FakeEngine:
        checkpoint_loaded = True

        def act(self, frame, instruction, *, session_id=None):
            return {
                "action": "type_text",
                "type_text_payload": "local title",
                "peak_probability": 0.91,
            }

    bridge = LLMBridge(vla_engine=FakeEngine())
    commentary = LiveCommentary(
        narrative="",
        active_window="",
        is_stable=False,
        has_popup=False,
        needs_llm_attention=True,
        visible_elements=[],
        surprise_score=0.0,
    )
    command = bridge._call_local_vla("enter title", commentary, frame=np.zeros((8, 8, 3), dtype=np.uint8))
    assert command is not None
    assert command.action == "type"
    assert command.text == "local title"
    assert command.source == "local_vla"


def test_direct_rgb_bridge_fails_closed_without_embedded_or_heuristic_fallback():
    import numpy as np

    from avcs_sdk.llm_bridge import LLMBridge

    class BrokenEngine:
        checkpoint_loaded = True

        def act(self, *_args, **_kwargs):
            raise RuntimeError("inference failed")

    bridge = LLMBridge(vla_engine=BrokenEngine())
    bridge._get_embedded_runtime = lambda: pytest.fail("single-brain bridge used embedded fallback")
    command = bridge.act_from_rgb("save the file", np.zeros((8, 8, 3), dtype=np.uint8))
    assert command.action == "wait"
    assert command.source == "local_vla"
    assert command.confidence == 0.0


def test_direct_rgb_bridge_waits_without_trained_checkpoint():
    import numpy as np

    from avcs_sdk.llm_bridge import LLMBridge

    class UntrainedEngine:
        checkpoint_loaded = False

        def act(self, *_args, **_kwargs):
            pytest.fail("untrained VLA must not be invoked")

    bridge = LLMBridge(vla_engine=UntrainedEngine())
    command = bridge.act_from_rgb("save the file", np.zeros((8, 8, 3), dtype=np.uint8))
    assert command.action == "wait"
    assert command.confidence == 0.0


def test_direct_rgb_bridge_does_not_lazily_create_a_model():
    import numpy as np

    from avcs_sdk.llm_bridge import LLMBridge

    bridge = LLMBridge()
    bridge._get_local_vla_engine = lambda: pytest.fail("active RGB path lazily created an unconfigured model")
    bridge._get_embedded_runtime = lambda: pytest.fail("active RGB path constructed the legacy embedded runtime")
    command = bridge.act_from_rgb("save the file", np.zeros((8, 8, 3), dtype=np.uint8))
    assert command.action == "wait"
    assert command.confidence == 0.0
    assert command.source == "local_vla"


def test_active_bridge_ignores_external_endpoint_environment(monkeypatch):
    from avcs_sdk.llm_bridge import LLMBridge

    monkeypatch.setenv("AVCS_VLA_SERVER_URL", "https://example.invalid/v1")
    bridge = LLMBridge(in_process_only=True)
    assert bridge.base_url == "http://127.0.0.1"


def test_compress_visual_sequence_preserves_text_and_original_positions():
    image_id = 99
    input_ids = torch.tensor([[10, image_id, image_id, image_id, image_id, 20, 30]])
    inputs_embeds = torch.arange(7 * 2, dtype=torch.float32).reshape(1, 7, 2)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(7).view(1, 1, 7).expand(3, 1, 7).clone()

    packed = compress_visual_sequence(
        input_ids,
        inputs_embeds,
        attention_mask,
        position_ids,
        image_token_id=image_id,
        keep_indices=[torch.tensor([1, 3])],
    )
    assert packed.input_ids.tolist() == [[10, image_id, image_id, 20, 30]]
    assert packed.original_visual_tokens == [4]
    assert packed.kept_visual_tokens == [2]
    assert torch.equal(packed.inputs_embeds[0, 1], inputs_embeds[0, 2])
    assert torch.equal(packed.inputs_embeds[0, 2], inputs_embeds[0, 4])
    assert packed.position_ids[0, 0].tolist() == [0, 2, 4, 5, 6]
    assert packed.attention_mask.tolist() == [[1, 1, 1, 1, 1]]


def test_compress_visual_sequence_rejects_empty_visual_selection():
    ids = torch.tensor([[1, 99, 99, 2]])
    embeds = torch.zeros(1, 4, 3)
    positions = torch.arange(4).view(1, 1, 4).expand(3, 1, 4)
    with pytest.raises(ValueError, match="retain at least one"):
        compress_visual_sequence(ids, embeds, torch.ones_like(ids), positions, image_token_id=99, keep_indices=[[]])
