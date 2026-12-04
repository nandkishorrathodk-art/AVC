"""Runtime exports, loaded lazily to keep the single-pass VLA path isolated.

Importing ``avcs.runtime.vla_engine`` must not eagerly import the legacy
``AceRunner``/planner/client stack. Compatibility exports remain available on
first attribute access.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AceAgent": ("avcs.runtime.agent", "AceAgent"),
    "AceClientError": ("avcs.runtime.client", "AceClientError"),
    "CustomLLMClient": ("avcs.runtime.client", "CustomLLMClient"),
    "CognitivePlanner": ("avcs.runtime.planner", "CognitivePlanner"),
    "AcePlanner": ("avcs.runtime.planner", "CognitivePlanner"),
    "AceRunner": ("avcs.runtime.runner", "AceRunner"),
    "AceSession": ("avcs.runtime.session", "AceSession"),
    "StepRecord": ("avcs.runtime.session", "StepRecord"),
    "AnchorVerifiedSkillCache": ("avcs.runtime.skills_vault.cache", "AnchorVerifiedSkillCache"),
    "SkillRecord": ("avcs.runtime.skills_vault.cache", "SkillRecord"),
    "UIStateAnchor": ("avcs.runtime.skills_vault.cache", "UIStateAnchor"),
    "AceStreamer": ("avcs.runtime.streamer", "AceStreamer"),
    "decode_turbo_jpeg": ("avcs.runtime.turbo_jpeg", "decode_turbo_jpeg"),
    "decode_turbo_jpeg_to_numpy": ("avcs.runtime.turbo_jpeg", "decode_turbo_jpeg_to_numpy"),
    "encode_turbo_jpeg": ("avcs.runtime.turbo_jpeg", "encode_turbo_jpeg"),
    "VLAClient": ("avcs.runtime.vla_client", "VLAClient"),
    "FastVLAInferenceEngine": ("avcs.runtime.vla_engine", "FastVLAInferenceEngine"),
    "CUDAGraphCaptureBlueprint": ("avcs.runtime.deployment_spec", "CUDAGraphCaptureBlueprint"),
    "LatencyBudgetBreakdown": ("avcs.runtime.deployment_spec", "LatencyBudgetBreakdown"),
    "QuantizationConfig": ("avcs.runtime.deployment_spec", "QuantizationConfig"),
    "QuantizationPrecision": ("avcs.runtime.deployment_spec", "QuantizationPrecision"),
    "TRTLLMEngineProfile": ("avcs.runtime.deployment_spec", "TRTLLMEngineProfile"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load a compatibility export only when a caller explicitly requests it."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
