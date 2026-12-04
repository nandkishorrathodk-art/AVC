"""Packaged AVCS SDK exports, loaded lazily.

The active CLI imports this package before its submodule. Keep package import
lightweight so the Pure-RGB VLA path does not eagerly load legacy cortex,
fovea, narrator, or provider adapter modules.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "RepositoryAVCSBackend": ("avcs_sdk.adapters", "RepositoryAVCSBackend"),
    "VLAExecutionBackend": ("avcs_sdk.adapters", "VLAExecutionBackend"),
    "AVCSBackend": ("avcs_sdk.backend", "AVCSBackend"),
    "AVCSClient": ("avcs_sdk.client", "AVCSClient"),
    "AVCSException": ("avcs_sdk.errors", "AVCSException"),
    "BackendActionError": ("avcs_sdk.errors", "BackendActionError"),
    "BackendContractError": ("avcs_sdk.errors", "BackendContractError"),
    "ClientNotConnectedError": ("avcs_sdk.errors", "ClientNotConnectedError"),
    "DispatchState": ("avcs_sdk.errors", "DispatchState"),
    "DuplicateActionIdError": ("avcs_sdk.errors", "DuplicateActionIdError"),
    "ObservationNotKnownError": ("avcs_sdk.errors", "ObservationNotKnownError"),
    "StaleTargetError": ("avcs_sdk.errors", "StaleTargetError"),
    "ActionClass": ("avcs_sdk.models", "ActionClass"),
    "ActionKind": ("avcs_sdk.models", "ActionKind"),
    "ActionRequest": ("avcs_sdk.models", "ActionRequest"),
    "ActionResult": ("avcs_sdk.models", "ActionResult"),
    "ActionStatus": ("avcs_sdk.models", "ActionStatus"),
    "BoundingBox": ("avcs_sdk.models", "BoundingBox"),
    "NormalizedPoint": ("avcs_sdk.models", "NormalizedPoint"),
    "Observation": ("avcs_sdk.models", "Observation"),
    "RiskLevel": ("avcs_sdk.models", "RiskLevel"),
    "Target": ("avcs_sdk.models", "Target"),
    "TargetProvenance": ("avcs_sdk.models", "TargetProvenance"),
    "VerificationEvidence": ("avcs_sdk.models", "VerificationEvidence"),
    "EyeStream": ("avcs_sdk.eye_stream", "EyeStream"),
    "EyeObservation": ("avcs_sdk.eye_stream", "EyeObservation"),
    "FoveaReader": ("avcs_sdk.fovea_reader", "FoveaReader"),
    "FovealElement": ("avcs_sdk.fovea_reader", "FovealElement"),
    "LiveNarrator": ("avcs_sdk.narrator", "LiveNarrator"),
    "LiveCommentary": ("avcs_sdk.narrator", "LiveCommentary"),
    "AffordanceKind": ("avcs_sdk.telemetry", "AffordanceKind"),
    "RecommendedAction": ("avcs_sdk.telemetry", "RecommendedAction"),
    "SceneCategory": ("avcs_sdk.telemetry", "SceneCategory"),
    "SensoryTelemetry": ("avcs_sdk.telemetry", "SensoryTelemetry"),
    "StabilityState": ("avcs_sdk.telemetry", "StabilityState"),
    "TelemetryHotspot": ("avcs_sdk.telemetry", "TelemetryHotspot"),
    "HandMotor": ("avcs_sdk.hand_motor", "HandMotor"),
    "RippleResult": ("avcs_sdk.hand_motor", "RippleResult"),
    "LocalVLABridge": ("avcs_sdk.local_vla_bridge", "LocalVLABridge"),
    "VLACommand": ("avcs_sdk.local_vla_bridge", "VLACommand"),
    "describe_screen": ("avcs_sdk.local_vla_bridge", "describe_screen"),
    "run_agent": ("avcs_sdk.run_live_agent", "run_agent"),
    "run_monitor": ("avcs_sdk.run_live_agent", "run_monitor"),
}

__version__ = "0.3.0"
__all__ = list(_EXPORTS) + ["__version__"]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
