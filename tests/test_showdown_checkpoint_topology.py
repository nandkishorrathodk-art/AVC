from __future__ import annotations

import importlib.util
import hashlib
from pathlib import Path

import pytest
import torch


_SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "eval_gui_actor_showdown.py"
_SPEC = importlib.util.spec_from_file_location("avcs_eval_gui_actor_showdown", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_checkpoint_model_kwargs_recreates_stage2_topology() -> None:
    kwargs = _MODULE._checkpoint_model_kwargs(
        {
            "model_backend": "gui_actor_3b",
            "lora_config": {"lora_layers": 8, "r": 16, "lora_alpha": 32.0},
            "pointer_frozen": False,
            "rolling_kv_enabled": True,
            "flow_drag_trained": True,
            "token_pruning_enabled": True,
        }
    )

    assert kwargs == {
        "lora_layers": 8,
        "lora_r": 16,
        "lora_alpha": 32.0,
        "lora_dropout": 0.05,
        "train_pointer_head": True,
        "enable_rolling_kv": True,
        "enable_flow_drag": True,
        "enable_action_context_fusion": False,
        "memory_recency_decay": 1.0,
        "temporal_residual_decay": 1.0,
        "detach_action_from_backbone": True,
        "enable_token_pruning": False,
        "train_token_pruner": False,
    }


def test_checkpoint_model_kwargs_restores_action_context_and_recency() -> None:
    kwargs = _MODULE._checkpoint_model_kwargs(
        {
            "model_backend": "gui_actor_3b",
            "pointer_frozen": False,
            "rolling_kv_enabled": True,
            "action_context_fusion_enabled": True,
            "memory_recency_decay": 0.6,
        }
    )
    assert kwargs["enable_action_context_fusion"] is True
    assert kwargs["memory_recency_decay"] == 0.6


def test_checkpoint_model_kwargs_rejects_wrong_backend() -> None:
    with pytest.raises(ValueError, match="GUI-Actor-3B"):
        _MODULE._checkpoint_model_kwargs({"model_backend": "custom"})


@pytest.mark.parametrize("role, coverage, expected", [
    ("development", True, False),
    ("locked_test", False, False),
    ("locked_test", True, True),
])
def test_only_complete_locked_test_is_gate_eligible(role, coverage, expected) -> None:
    assert _MODULE._gate_eligible(role, coverage) is expected


def test_primary_pointer_metric_is_predeclared_and_does_not_follow_best_score() -> None:
    assert _MODULE._primary_pointer_metric(
        "subpixel_argmax", subpixel=20.0, sharpened=90.0, soft=80.0
    ) == ("subpixel_argmax", 20.0)
    assert _MODULE._primary_pointer_metric(
        "sharpened_centroid", subpixel=90.0, sharpened=20.0, soft=80.0
    ) == ("sharpened_centroid", 20.0)
    with pytest.raises(ValueError, match="Unsupported primary pointer strategy"):
        _MODULE._primary_pointer_metric(
            "best_on_dev", subpixel=20.0, sharpened=90.0, soft=80.0
        )


def test_custom_checkpoint_restore_requires_all_trainable_tensors_and_hashes_file(tmp_path) -> None:
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Parameter(torch.tensor([1.0]))
            self.frozen = torch.nn.Parameter(torch.tensor([2.0]), requires_grad=False)

    model = TinyModel()
    ckpt = tmp_path / "adapter.pt"
    torch.save({"model_state_dict": {"adapter": torch.tensor([3.0])}}, ckpt)
    report = _MODULE._restore_custom_checkpoint(model, ckpt)
    assert report["loaded_tensors"] == 1
    assert report["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert model.adapter.item() == 3.0

    torch.save({"model_state_dict": {"frozen": torch.tensor([4.0])}}, ckpt)
    with pytest.raises(RuntimeError, match="omitted trainable tensors"):
        _MODULE._restore_custom_checkpoint(model, ckpt)


def test_bootstrap_interval_is_deterministic_and_reports_percent() -> None:
    outcomes = [True, False] * 20
    first = _MODULE.bootstrap_interval(outcomes, resamples=1000, seed=23)
    second = _MODULE.bootstrap_interval(outcomes, resamples=1000, seed=23)
    assert first == second
    assert 25.0 <= first[0] <= 50.0
    assert 50.0 <= first[1] <= 75.0
