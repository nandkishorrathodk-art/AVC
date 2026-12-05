"""Unit and integration tests for OpenVINO Hybrid Single-Pass VLA Runtime (<100 MB RAM)."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

pytest.importorskip("transformers", reason="OpenVINO hybrid VLA tests require transformers")

from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
from avcs.models.vla_cortex import ACTION_VOCAB_10
from avcs.runtime.openvino_vla import OpenVINOGUIActorSinglePassVLA
from avcs.runtime.vla_engine import FastVLAInferenceEngine
from avcs_sdk import run_live_agent

_EXPORT_SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "export_gui_actor_openvino.py"
_SPEC = importlib.util.spec_from_file_location("avcs_kaggle_export_openvino", _EXPORT_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_EXP_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXP_MOD)

_build_tiny_synthetic_qwen_components = _EXP_MOD._build_tiny_synthetic_qwen_components
_try_nncf_compress = _EXP_MOD._try_nncf_compress
build_arg_parser = _EXP_MOD.build_arg_parser
evaluate_parity_gate = _EXP_MOD.evaluate_parity_gate
export_gui_actor_kaggle_cpu = _EXP_MOD.export_gui_actor_kaggle_cpu
export_split_openvino_ir = _EXP_MOD.export_split_openvino_ir
export_main = _EXP_MOD.main
run_dry_export_and_parity = _EXP_MOD.run_dry_export_and_parity


def test_openvino_split_export_and_multires_parity_cpu(tmp_path: Path):
    ir_dir = tmp_path / "ov_dummy_ir"
    res = run_dry_export_and_parity(ir_dir, lm_mode="fp16", visual_mode="fp16", ov_device="CPU")
    assert res["ov_device"] == "CPU"
    assert res["parity_passed"] is True
    assert res["parity_failures"] == []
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


def test_parity_gate_detects_degraded_int4_and_edge_cases():
    # Matches the exact regression signature observed in runs/ov_export_output/ov_export_report.json
    regressed_rows = [
        {
            "tag": "448x280",
            "visual_cos_sim": 1.000007,
            "lm_cos_sim": 0.861478,
            "pt_top1_patch": 142,
            "ov_top1_patch": 68,
            "top1_match": False,
        },
        {
            "tag": "672x420",
            "visual_cos_sim": 1.000016,
            "lm_cos_sim": 0.82691,
            "pt_top1_patch": 290,
            "ov_top1_patch": 100,
            "top1_match": False,
        },
    ]
    gate = evaluate_parity_gate(regressed_rows, min_lm_cos_sim=0.95, min_visual_cos_sim=0.99)
    assert gate["parity_passed"] is False
    assert len(gate["parity_failures"]) == 4
    assert any("448x280" in msg and "lm_cos_sim" in msg for msg in gate["parity_failures"])
    assert any("672x420" in msg and "top1_match" in msg for msg in gate["parity_failures"])

    # High cosine similarity still fails if top-1 pointer patch diverges
    top1_only_fail = evaluate_parity_gate(
        [{"tag": "grid_4x6", "visual_cos_sim": 0.9999, "lm_cos_sim": 0.995, "top1_match": False}]
    )
    assert top1_only_fail["parity_passed"] is False
    assert len(top1_only_fail["parity_failures"]) == 1
    assert "top1_match" in top1_only_fail["parity_failures"][0]

    # Visual degradation fails even when LM passes
    vis_fail = evaluate_parity_gate(
        [{"tag": "grid_4x6", "visual_cos_sim": 0.91, "lm_cos_sim": 0.995, "top1_match": True}],
        min_visual_cos_sim=0.99,
    )
    assert vis_fail["parity_passed"] is False
    assert "visual_cos_sim" in vis_fail["parity_failures"][0]

    # Empty rows, NaNs, missing values, non-dict rows, inconsistent patch indices, and booleans fail closed
    assert evaluate_parity_gate([])["parity_passed"] is False
    bad_vals = evaluate_parity_gate(
        [{"tag": "nan_row", "visual_cos_sim": float("nan"), "lm_cos_sim": True, "top1_match": True}]
    )
    assert bad_vals["parity_passed"] is False
    assert len(bad_vals["parity_failures"]) == 2
    bad_row_type = evaluate_parity_gate(["not_a_dict"])  # type: ignore[list-item]
    assert bad_row_type["parity_passed"] is False
    assert "expected dict" in bad_row_type["parity_failures"][0]
    disagreeing_patches = evaluate_parity_gate(
        [
            {
                "tag": "patch_disagrees",
                "visual_cos_sim": 1.0,
                "lm_cos_sim": 1.0,
                "pt_top1_patch": 3,
                "ov_top1_patch": 7,
                "top1_match": True,
            }
        ]
    )
    assert disagreeing_patches["parity_passed"] is False
    assert "top1_match=False" in disagreeing_patches["parity_failures"][0]

    # Clean pass
    ok = evaluate_parity_gate(
        [{"tag": "grid_4x6", "visual_cos_sim": 0.9995, "lm_cos_sim": 0.985, "top1_match": True}]
    )
    assert ok["parity_passed"] is True
    assert ok["parity_failures"] == []

    with pytest.raises(ValueError, match="min_lm_cos_sim"):
        evaluate_parity_gate(
            [{"tag": "a", "visual_cos_sim": 1.0, "lm_cos_sim": 1.0, "top1_match": True}],
            min_lm_cos_sim=1.5,
        )
    with pytest.raises(ValueError, match="min_lm_cos_sim"):
        evaluate_parity_gate(
            [{"tag": "a", "visual_cos_sim": 1.0, "lm_cos_sim": 1.0, "top1_match": True}],
            min_lm_cos_sim=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="min_visual_cos_sim"):
        evaluate_parity_gate(
            [{"tag": "a", "visual_cos_sim": 1.0, "lm_cos_sim": 1.0, "top1_match": True}],
            min_visual_cos_sim=False,  # type: ignore[arg-type]
        )


def test_try_nncf_compress_sensitivity_and_awq_wiring(monkeypatch):
    recorded_calls = []

    class _FakeCompressWeightsMode:
        INT4_SYM = "INT4_SYM"
        INT4_ASYM = "INT4_ASYM"
        INT8_SYM = "INT8_SYM"
        INT8_ASYM = "INT8_ASYM"

    class _FakeSensitivityMetric:
        WEIGHT_QUANTIZATION_ERROR = "WEIGHT_QUANTIZATION_ERROR"
        HESSIAN_INPUT_ACTIVATION = "HESSIAN_INPUT_ACTIVATION"
        MEAN_ACTIVATION_VARIANCE = "MEAN_ACTIVATION_VARIANCE"
        MAX_ACTIVATION_VARIANCE = "MAX_ACTIVATION_VARIANCE"
        MEAN_ACTIVATION_MAGNITUDE = "MEAN_ACTIVATION_MAGNITUDE"

    fake_nncf = ModuleType("nncf")
    fake_nncf.CompressWeightsMode = _FakeCompressWeightsMode  # type: ignore[attr-defined]
    fake_nncf.SensitivityMetric = _FakeSensitivityMetric  # type: ignore[attr-defined]

    def _fake_compress_weights(model, **kwargs):
        recorded_calls.append((model, kwargs))
        return ("compressed", kwargs)

    fake_nncf.compress_weights = _fake_compress_weights  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nncf", fake_nncf)

    # Default int4_sym without optional flags preserves minimal kwargs
    out_default, mode_default = _try_nncf_compress("dummy_ov", mode_name="int4_sym", group_size=128)
    assert mode_default == "int4_sym"
    assert recorded_calls[-1] == ("dummy_ov", {"mode": "INT4_SYM", "group_size": 128})

    # Optional ratio + sensitivity metric + AWQ cleanly forwarded for INT4
    out_mixed, mode_mixed = _try_nncf_compress(
        "dummy_ov_2",
        mode_name="int4_asym",
        group_size=64,
        ratio=0.8,
        sensitivity_metric="weight_quantization_error",
        awq=True,
    )
    assert mode_mixed == "int4_asym"
    assert out_mixed[0] == "compressed"
    assert recorded_calls[-1] == (
        "dummy_ov_2",
        {
            "mode": "INT4_ASYM",
            "group_size": 64,
            "ratio": 0.8,
            "sensitivity_metric": "WEIGHT_QUANTIZATION_ERROR",
            "awq": True,
        },
    )

    # Non-INT4 mode does not forward INT4-only options
    _out_int8, mode_int8 = _try_nncf_compress(
        "dummy_ov_3",
        mode_name="int8",
        ratio=0.8,
        sensitivity_metric="weight_quantization_error",
        awq=True,
    )
    assert mode_int8 == "int8"
    assert recorded_calls[-1] == ("dummy_ov_3", {"mode": "INT8_SYM"})

    # Validation errors on bad values (including boolean traps)
    with pytest.raises(ValueError, match="ratio"):
        _try_nncf_compress("dummy", mode_name="int4_sym", ratio=0.0)
    with pytest.raises(ValueError, match="ratio"):
        _try_nncf_compress("dummy", mode_name="int4_sym", ratio=1.2)
    with pytest.raises(ValueError, match="ratio"):
        _try_nncf_compress("dummy", mode_name="int4_sym", ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size"):
        _try_nncf_compress("dummy", mode_name="int4_sym", group_size=0)
    with pytest.raises(ValueError, match="group_size"):
        _try_nncf_compress("dummy", mode_name="int4_sym", group_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sensitivity_metric"):
        _try_nncf_compress("dummy", mode_name="int4_sym", sensitivity_metric="invalid_metric")
    with pytest.raises(ValueError, match="Unsupported NNCF compression mode"):
        _try_nncf_compress("dummy", mode_name="int2")

    # Fallback when nncf is absent (valid modes fall back; invalid modes still fail closed)
    monkeypatch.setitem(sys.modules, "nncf", None)
    uncompressed, fallback_mode = _try_nncf_compress("dummy_raw", mode_name="int4_sym", ratio=0.8)
    assert uncompressed == "dummy_raw"
    assert fallback_mode == "fp16"
    with pytest.raises(ValueError, match="Unsupported NNCF compression mode"):
        _try_nncf_compress("dummy_raw", mode_name="int2")


def test_dry_run_faithful_mode_selection_and_cli_flags(tmp_path: Path, monkeypatch):
    parser = build_arg_parser()
    parsed = parser.parse_args(
        [
            "--dry-run",
            "--output-dir",
            str(tmp_path / "ir"),
            "--lm-mode",
            "int4_sym",
            "--lm-ratio",
            "0.75",
            "--sensitivity-metric",
            "weight_quantization_error",
            "--awq",
            "--min-lm-cos-sim",
            "0.96",
            "--min-visual-cos-sim",
            "0.995",
            "--allow-parity-mismatch",
        ]
    )
    assert parsed.lm_mode == "int4_sym"
    assert parsed.lm_ratio == 0.75
    assert parsed.lm_sensitivity_metric == "weight_quantization_error"
    assert parsed.lm_awq is True
    assert parsed.min_lm_cos_sim == 0.96
    assert parsed.min_visual_cos_sim == 0.995
    assert parsed.allow_parity_mismatch is True

    captured_kwargs = {}

    def _spy_dry_run(output_dir: Path, **kwargs):
        captured_kwargs["output_dir"] = output_dir
        captured_kwargs.update(kwargs)
        return {"dry_run": True, "parity_passed": True, "parity_failures": [], "parity": []}

    monkeypatch.setattr(_EXP_MOD, "run_dry_export_and_parity", _spy_dry_run)
    export_main(
        [
            "--dry-run",
            "--output-dir",
            str(tmp_path / "ir_spy"),
            "--lm-mode",
            "int4_sym",
            "--lm-ratio",
            "0.8",
            "--lm-sensitivity-metric",
            "weight_quantization_error",
            "--lm-awq",
        ]
    )
    # Must NOT silently rewrite int4_sym to fp16
    assert captured_kwargs["lm_mode"] == "int4_sym"
    assert captured_kwargs["lm_ratio"] == 0.8
    assert captured_kwargs["lm_sensitivity_metric"] == "weight_quantization_error"
    assert captured_kwargs["lm_awq"] is True
    assert captured_kwargs["allow_parity_mismatch"] is False


def test_dry_run_cli_end_to_end_preserves_int4_sym_without_rewriting_to_fp16(tmp_path: Path, monkeypatch, capsys):
    nncf_calls = []

    class _FakeCompressWeightsMode:
        INT4_SYM = "INT4_SYM"
        INT4_ASYM = "INT4_ASYM"
        INT8_SYM = "INT8_SYM"
        INT8_ASYM = "INT8_ASYM"

    class _FakeSensitivityMetric:
        WEIGHT_QUANTIZATION_ERROR = "WEIGHT_QUANTIZATION_ERROR"

    fake_nncf = ModuleType("nncf")
    fake_nncf.CompressWeightsMode = _FakeCompressWeightsMode  # type: ignore[attr-defined]
    fake_nncf.SensitivityMetric = _FakeSensitivityMetric  # type: ignore[attr-defined]

    def _passthrough_compress(ov_model, **kwargs):
        nncf_calls.append(kwargs)
        return ov_model

    fake_nncf.compress_weights = _passthrough_compress  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nncf", fake_nncf)

    out_dir = tmp_path / "ov_dry_cli_int4"
    export_main(
        [
            "--dry-run",
            "--output-dir",
            str(out_dir),
            "--lm-mode",
            "int4_sym",
            "--embed-mode",
            "int8_asym",
            "--lm-ratio",
            "0.8",
            "--lm-sensitivity-metric",
            "weight_quantization_error",
            "--lm-awq",
        ]
    )
    stdout = capsys.readouterr().out
    out_json = json.loads(stdout[stdout.index("{") :])
    report_json = json.loads((out_dir / "export_report.json").read_text(encoding="utf-8"))
    assert out_json == report_json
    assert out_json["parity_passed"] is True
    assert out_json["quantization"]["language_model"] == "int4_sym"
    assert out_json["quantization"]["embed_tokens"] == "int8_asym"
    assert out_json["quantization"]["lm_ratio"] == 0.8
    assert out_json["quantization"]["lm_sensitivity_metric"] == "weight_quantization_error"
    assert out_json["quantization"]["lm_awq"] is True
    assert any(
        c.get("mode") == "INT4_SYM"
        and c.get("ratio") == 0.8
        and c.get("sensitivity_metric") == "WEIGHT_QUANTIZATION_ERROR"
        and c.get("awq") is True
        for c in nncf_calls
    )


def test_dry_run_fail_closed_before_zip_and_allow_override(tmp_path: Path, monkeypatch):
    # Force parity failure via low mocked cosine similarity
    monkeypatch.setattr(_EXP_MOD, "_cosine_similarity", lambda a, b: 0.85)
    ir_fail = tmp_path / "ov_dry_fail"
    zip_fail = tmp_path / "should_not_exist.zip"
    with pytest.raises(RuntimeError, match="parity gate failed"):
        run_dry_export_and_parity(
            ir_fail,
            lm_mode="fp16",
            visual_mode="fp16",
            ov_device="CPU",
            zip_path=zip_fail,
        )
    assert not zip_fail.exists()
    report_fail = json.loads((ir_fail / "export_report.json").read_text(encoding="utf-8"))
    assert report_fail["parity_passed"] is False
    assert any("lm_cos_sim" in msg for msg in report_fail["parity_failures"])

    # With allow_parity_mismatch=True, packaging proceeds and report preserves failure flags
    ir_allow = tmp_path / "ov_dry_allow"
    zip_allow = tmp_path / "allowed_override.zip"
    res = run_dry_export_and_parity(
        ir_allow,
        lm_mode="fp16",
        visual_mode="fp16",
        ov_device="CPU",
        allow_parity_mismatch=True,
        zip_path=zip_allow,
    )
    assert zip_allow.is_file()
    assert res["parity_passed"] is False
    assert res["allow_parity_mismatch"] is True
    assert res["zip_path"] == str(zip_allow)


def test_kaggle_export_fails_closed_before_zip_unless_overridden(tmp_path: Path, monkeypatch):
    import avcs.models.gui_actor_singlepass as ga_mod

    class _FakeTextLM(torch.nn.Module):
        def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None, use_cache=False, return_dict=True):
            return SimpleNamespace(last_hidden_state=torch.ones_like(inputs_embeds))

    class _FakePointerHead(torch.nn.Module):
        def forward(self, vis_tok, ptr_tok):
            return torch.tensor([[0.1, 0.9, 0.0, 0.0]], dtype=torch.float32), None

    class _FakeVisual:
        dtype = torch.float32

        def __call__(self, pixel_values, grid_thw=None):
            return torch.ones((4, 8), dtype=torch.float32)

    class _FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(image_token_id=200, video_token_id=202, pointer_pad_token_id=201)
            self.model = _FakeTextLM()
            self.model.embed_tokens = lambda ids: torch.ones((ids.shape[0], ids.shape[1], 8), dtype=torch.float32)  # type: ignore[attr-defined]
            self.model.visual = torch.nn.Identity()  # type: ignore[attr-defined]
            self.model.language_model = torch.nn.Identity()  # type: ignore[attr-defined]
            self.visual = _FakeVisual()
            self.multi_patch_pointer_head = _FakePointerHead()
            self.lm_head = torch.nn.Identity()

        def get_rope_index(self, input_ids, image_grid_thw=None, attention_mask=None):
            b, s = input_ids.shape
            return torch.arange(s, dtype=torch.long).view(1, 1, s).expand(3, b, s).clone(), None

    class _FakeProcessor:
        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False, chat_template=None):
            return "prompt"

        def __call__(self, text=None, images=None, padding=True, return_tensors="pt"):
            # 4 image tokens (200) + pointer pad token (201)
            ids = torch.tensor([[1, 200, 200, 200, 200, 201]], dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "pixel_values": torch.ones((16, 12), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
            }

    def _fake_load_backbone(**kwargs):
        bb = _FakeBackbone()
        bb.visual = _FakeVisual()  # type: ignore[assignment]
        return bb, _FakeProcessor()

    fake_qwen_vl_utils = ModuleType("qwen_vl_utils")
    fake_qwen_vl_utils.process_vision_info = lambda conv: ([Image.new("RGB", (64, 64))], None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake_qwen_vl_utils)
    monkeypatch.setattr(ga_mod, "load_ms_gui_actor_backbone", _fake_load_backbone)

    captured_export_kwargs = []

    def _fake_export_ir(**kwargs):
        captured_export_kwargs.append(kwargs)
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "quantization": {
                        "language_model": kwargs["lm_mode"],
                        "lm_ratio": kwargs["lm_ratio"],
                        "lm_sensitivity_metric": kwargs["lm_sensitivity_metric"],
                        "lm_awq": kwargs["lm_awq"],
                    }
                }
            ),
            encoding="utf-8",
        )
        return out_dir

    monkeypatch.setattr(_EXP_MOD, "export_split_openvino_ir", _fake_export_ir)

    class _FakeOVVLA:
        def __init__(self, **kwargs):
            self.spatial_merge_size = 2
            self.window_size = 28
            self.patch_size = 14
            self.vision_head_dim = 16
            self.rope_theta = 10000.0
            self.image_token_id = 200
            self.video_token_id = 202
            self.pointer_pad_token_id = 201
            self.tokens_per_second = 2
            self._ov_embed = "embed"
            self._ov_visual = "visual"
            self._ov_lm = "lm"
            self.backbone = SimpleNamespace(
                multi_patch_pointer_head=lambda vis_tok, ptr_tok: (
                    torch.tensor([[0.8, 0.1, 0.05, 0.05]], dtype=torch.float32),
                    None,
                )
            )

        @staticmethod
        def _run_ov(comp, feed):
            if comp == "embed":
                ids = feed["input_ids"]
                return np.ones((ids.shape[0], ids.shape[1], 8), dtype=np.float32)
            if comp == "visual":
                return np.ones((4, 8), dtype=np.float32)
            # Orthogonal/degraded LM output compared to ones_like PyTorch reference
            emb = feed["inputs_embeds"]
            arr = np.zeros_like(emb)
            arr[..., 0] = -1.0
            return arr

    monkeypatch.setattr(_EXP_MOD, "OpenVINOGUIActorSinglePassVLA", _FakeOVVLA)

    out_fail = tmp_path / "kaggle_fail"
    zip_fail = tmp_path / "kaggle_fail.zip"
    args_fail = argparse.Namespace(
        model_name="fake/model",
        output_dir=str(out_fail),
        zip_path=str(zip_fail),
        zip_compress=False,
        lm_mode="int4_sym",
        visual_mode="fp16",
        embed_mode="int8_asym",
        group_size=128,
        lm_ratio=0.8,
        lm_sensitivity_metric="weight_quantization_error",
        lm_awq=True,
        max_pixels=501760,
        min_lm_cos_sim=0.95,
        min_visual_cos_sim=0.99,
        allow_parity_mismatch=False,
    )
    with pytest.raises(RuntimeError, match="refusing to package zip"):
        export_gui_actor_kaggle_cpu(args_fail)
    assert captured_export_kwargs[-1]["lm_ratio"] == 0.8
    assert captured_export_kwargs[-1]["lm_sensitivity_metric"] == "weight_quantization_error"
    assert captured_export_kwargs[-1]["lm_awq"] is True
    assert not zip_fail.exists()
    rep = json.loads((out_fail / "export_report.json").read_text(encoding="utf-8"))
    assert rep["parity_passed"] is False
    assert rep["quantization"]["language_model"] == "int4_sym"
    assert rep["quantization"]["lm_ratio"] == 0.8
    assert rep["quantization"]["lm_awq"] is True
    assert any("lm_cos_sim" in msg for msg in rep["parity_failures"])
    assert any("top1_match" in msg for msg in rep["parity_failures"])

    # Override with allow_parity_mismatch=True creates the zip
    out_allow = tmp_path / "kaggle_allow"
    zip_allow = tmp_path / "kaggle_allow.zip"
    args_allow = argparse.Namespace(**{**vars(args_fail), "output_dir": str(out_allow), "zip_path": str(zip_allow), "allow_parity_mismatch": True})
    summary = export_gui_actor_kaggle_cpu(args_allow)
    assert zip_allow.is_file()
    assert summary["parity_passed"] is False
    assert summary["allow_parity_mismatch"] is True
    assert summary["quantization"]["lm_sensitivity_metric"] == "weight_quantization_error"
    assert summary["zip_path"] == str(zip_allow)


def test_dry_run_cli_fail_closed_and_allow_parity_mismatch_flag(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(_EXP_MOD, "_cosine_similarity", lambda a, b: 0.85)
    out_fail = tmp_path / "cli_fail"
    with pytest.raises(RuntimeError, match="parity gate failed"):
        export_main(
            [
                "--dry-run",
                "--output-dir",
                str(out_fail),
                "--lm-mode",
                "fp16",
                "--visual-mode",
                "fp16",
                "--min-lm-cos-sim",
                "0.95",
                "--min-visual-cos-sim",
                "0.99",
            ]
        )
    rep_fail = json.loads((out_fail / "export_report.json").read_text(encoding="utf-8"))
    assert rep_fail["parity_passed"] is False
    assert rep_fail["allow_parity_mismatch"] is False

    out_allow = tmp_path / "cli_allow"
    export_main(
        [
            "--dry-run",
            "--output-dir",
            str(out_allow),
            "--lm-mode",
            "fp16",
            "--visual-mode",
            "fp16",
            "--min-lm-cos-sim",
            "0.95",
            "--min-visual-cos-sim",
            "0.99",
            "--allow-parity-mismatch",
        ]
    )
    stdout = capsys.readouterr().out
    out_json = json.loads(stdout[stdout.index("{") :])
    assert out_json["parity_passed"] is False
    assert out_json["allow_parity_mismatch"] is True
