from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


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
        "train_pointer_head": True,
        "enable_rolling_kv": True,
        "enable_flow_drag": True,
        "enable_token_pruning": False,
        "train_token_pruner": False,
    }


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
