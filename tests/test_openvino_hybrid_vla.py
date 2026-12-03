"""Unit and integration tests for OpenVINO Hybrid Single-Pass VLA Runtime (<100 MB RAM)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

_EXPORT_SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "export_gui_actor_openvino.py"
_SPEC = importlib.util.spec_from_file_location("avcs_kaggle_export_openvino", _EXPORT_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_EXP_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXP_MOD)

_build_tiny_synthetic_qwen_components = _EXP_MOD._build_tiny_synthetic_qwen_components
export_split_openvino_ir = _EXP_MOD.export_split_openvino_ir
run_dry_export_and_parity = _EXP_MOD.run_dry_export_and_parity
from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
from avcs.models.vla_cortex import ACTION_VOCAB_10
from avcs.runtime.openvino_vla import OpenVINOGUIActorSinglePassVLA
from avcs.runtime.vla_engine import FastVLAInferenceEngine
from avcs_sdk import run_live_agent


def test_openvino_split_export_and_multires_parity_cpu(tmp_path: Path):
    ir_dir = tmp_path / "ov_dummy_ir"
    res = run_dry_export_and_parity(ir_dir, lm_mode="fp16", visual_mode="fp16", ov_device="CPU")
    assert res["ov_device"] == "CPU"
    assert len(res["parity"]) == 2
    for row in res["parity"]:
        assert row["visual_cos_sim"] >= 0.999
        assert row["lm_cos_sim"] >= 0.999
        assert row["top1_match"] is True
    assert res["forward_action"] in ACTION_VOCAB_10


def test_openvino_fast_engine_step3_5b_checkpoint_and_live_agent_dry_run(tmp_path: Path, monkeypatch, capsys):
    cfg, embed, vis, lm, ptr_head, patch_dim = _build_tiny_synthetic_qwen_components(hidden_size=64, vision_hidden_size=64)
    ir_dir = tmp_path / "ov_ir_step3_5b"
    export_split_openvino_ir(
        embed_tokens=embed,
        visual=vis,
        language_model=lm,
        pointer_head=ptr_head,
        config=cfg,
        output_dir=ir_dir,
        lm_mode="fp16",
        visual_mode="fp16",
        embed_mode="fp16",
        example_patch_dim=patch_dim,
        example_grid_hw=(6, 8),
        synthetic_mode=True,
    )

    # Create a Stage-2-shaped checkpoint (query_dim=64, hidden_size=64, RollingKV + FlowMatchingDrag + payloads)
    ref_heads = MSGUIActorSinglePassVLA(
        dry_run=True,
        query_dim=64,
        backbone_hidden_dim=64,
        enable_rolling_kv=True,
        enable_flow_drag=True,
        max_history_steps=8,
    )
    head_state = {
        k: v
        for k, v in ref_heads.state_dict().items()
        if k.startswith((
            "query_proj.",
            "action_heads.",
            "rolling_memory.",
            "prev_action_embed.",
            "cursor_proj.",
            "drag_expert.",
            "temporal_residual_head.",
        ))
    }
    ckpt_path = tmp_path / "step3_5b_stage2_best.pt"
    torch.save(
        {
            "epoch": 2,
            "model_backend": "gui_actor_3b",
            "model_state_dict": head_state,
            "rolling_kv_enabled": True,
            "scroll_head_trained": True,
            "flow_drag_trained": True,
            "key_payload_trained": True,
        },
        ckpt_path,
    )

    # The existing checkpoint has no trained sequence-level pruner. Reject the
    # opt-in before constructing/compiling the OpenVINO graph.
    with pytest.raises(ValueError, match="no sequence-level token_pruner"):
        FastVLAInferenceEngine.from_checkpoint(
            str(ckpt_path),
            openvino_dir=str(ir_dir),
            ov_device="CPU",
            enable_token_pruning=True,
        )

    eng = FastVLAInferenceEngine.from_checkpoint(
        str(ckpt_path),
        openvino_dir=str(ir_dir),
        ov_device="CPU",
        max_pixels=501760,
        collect_stage_timings=True,
    )
    assert eng.model_backend == "openvino_3b"
    assert eng.coord_strategy == "subpixel"
    assert eng.checkpoint_loaded is True
    assert eng.scroll_head_trained is True
    assert eng.flow_drag_trained is True
    assert eng.key_payload_trained is True
    assert all(p.dtype == torch.float32 for p in eng.model.parameters())

    frame = np.random.randint(20, 230, (360, 640, 3), dtype=np.uint8)
    out1 = eng.act(frame, instruction="Click Start", session_id="ov_sess_1")
    out2 = eng.act(frame, instruction="Click Settings", session_id="ov_sess_1")
    assert out1["generate_calls"] == 0
    assert out1["model_backend"] == "openvino_3b"
    assert out1["ov_device"] == "CPU"
    assert "language_model.xml" in out1["compiled_devices"]
    stage_timings = out1["stage_timings_ms"]
    assert stage_timings["model_forward_total_ms"] >= 0.0
    assert stage_timings["preprocessing_ms"] >= 0.0
    assert stage_timings["embedding_input_transfer_ms"] >= 0.0
    assert stage_timings["embedding_graph_ms"] >= 0.0
    assert stage_timings["embedding_output_transfer_ms"] >= 0.0
    assert stage_timings["visual_input_build_and_transfer_ms"] >= 0.0
    assert stage_timings["visual_graph_ms"] >= 0.0
    assert stage_timings["visual_output_scatter_ms"] >= 0.0
    assert stage_timings["lm_input_build_ms"] >= 0.0
    assert stage_timings["language_model_input_transfer_ms"] >= 0.0
    assert stage_timings["language_model_graph_ms"] >= 0.0
    assert stage_timings["language_model_output_transfer_ms"] >= 0.0
    assert stage_timings["pointer_action_decode_ms"] >= 0.0
    assert 0 <= out1["coordinate"][0] < 640
    assert 0 <= out1["coordinate"][1] < 360
    assert len(eng.session_memories["ov_sess_1"].step_summaries) == 2
    assert out2["action"] in ACTION_VOCAB_10

    # End-to-end avcs_sdk/run_live_agent.py dry-run with OpenVINO hybrid engine
    fixture = tmp_path / "fixture.png"
    Image.fromarray(frame).save(fixture)
    ov_dir = tmp_path / "dry_overlays"
    calls = {"motor": False}
    monkeypatch.setattr(run_live_agent.HandMotor, "click", lambda *a, **kw: calls.__setitem__("motor", True) or True)
    run_live_agent.run_agent(
        goal="Open Start menu",
        max_turns=2,
        dry_run=True,
        checkpoint_path=str(ckpt_path),
        openvino_dir=str(ir_dir),
        ov_device="CPU",
        overlay_dir=str(ov_dir),
        fixture_image=str(fixture),
    )
    assert calls["motor"] is False
    captured = capsys.readouterr().out
    assert "DRY-RUN active" in captured
    assert "backend=openvino_3b" in captured
    assert "ov_device=CPU" in captured
    assert "[Single-Brain VLA] Action=" in captured


def test_openvino_hybrid_invalid_device_and_auto(tmp_path: Path):
    ir_dir = tmp_path / "ov_dummy_auto"
    res = run_dry_export_and_parity(ir_dir, lm_mode="fp16", visual_mode="fp16", ov_device="AUTO")
    assert res["ov_device"] == "AUTO"
    with pytest.raises(ValueError, match="Unsupported OpenVINO device"):
        OpenVINOGUIActorSinglePassVLA(ov_ir_dir=ir_dir, ov_device="TPU_INVALID")
