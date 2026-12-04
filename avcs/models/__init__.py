"""Model exports, loaded on demand to isolate the active GUI-Actor policy.

Importing ``avcs.models.gui_actor_singlepass`` must not eagerly load the legacy
``LocalVAMClient`` or unrelated model wrappers. Public compatibility exports
remain available through lazy attribute access.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AceClientError": ("avcs.models.local_model", "AceClientError"),
    "EmbeddedVAMRuntime": ("avcs.models.local_model", "EmbeddedVAMRuntime"),
    "LocalVAMClient": ("avcs.models.local_model", "LocalVAMClient"),
    "ACTION_VOCAB_10": ("avcs.models.vla_cortex", "ACTION_VOCAB_10"),
    "AVCSPhase4MultiTaskLoss": ("avcs.models.vla_cortex", "AVCSPhase4MultiTaskLoss"),
    "CUDAGraphRunner": ("avcs.models.vla_cortex", "CUDAGraphRunner"),
    "DAggerFailureType": ("avcs.models.vla_cortex", "DAggerFailureType"),
    "DAggerIntervention": ("avcs.models.vla_cortex", "DAggerIntervention"),
    "DAggerRecoveryPolicy": ("avcs.models.vla_cortex", "DAggerRecoveryPolicy"),
    "FlowMatchingDragExpert": ("avcs.models.vla_cortex", "FlowMatchingDragExpert"),
    "GUIActorPatchPointer": ("avcs.models.vla_cortex", "GUIActorPatchPointer"),
    "GUIPointerOutput": ("avcs.models.vla_cortex", "GUIPointerOutput"),
    "LiteTrain": ("avcs.models.vla_cortex", "LiteTrain"),
    "ParallelActionHeads": ("avcs.models.vla_cortex", "ParallelActionHeads"),
    "ParallelActionOutput": ("avcs.models.vla_cortex", "ParallelActionOutput"),
    "PlaybackEpisode": ("avcs.models.vla_cortex", "PlaybackEpisode"),
    "PlaybackStep": ("avcs.models.vla_cortex", "PlaybackStep"),
    "PrunedTokens": ("avcs.models.vla_cortex", "PrunedTokens"),
    "PureRGBVLAPolicy": ("avcs.models.vla_cortex", "PureRGBVLAPolicy"),
    "PureRGBVLAOutput": ("avcs.models.vla_cortex", "PureRGBVLAOutput"),
    "PureTensorServingModule": ("avcs.models.vla_cortex", "PureTensorServingModule"),
    "RollingKVMemory": ("avcs.models.vla_cortex", "RollingKVMemory"),
    "RollingMemoryState": ("avcs.models.vla_cortex", "RollingMemoryState"),
    "ShowUITokenPruner": ("avcs.models.vla_cortex", "ShowUITokenPruner"),
    "UnifiedMultiTaskLoss": ("avcs.models.vla_cortex", "UnifiedMultiTaskLoss"),
    "VLACortexConfig": ("avcs.models.vla_cortex", "VLACortexConfig"),
    "VLACortexModel": ("avcs.models.vla_cortex", "VLACortexModel"),
    "VLACortexOutput": ("avcs.models.vla_cortex", "VLACortexOutput"),
    "overfit_check": ("avcs.models.vla_cortex", "overfit_check"),
}

__all__ = list(_EXPORTS) + ["LocalVAMEngine"]


def __getattr__(name: str) -> Any:
    if name == "LocalVAMEngine":
        value = __getattr__("LocalVAMClient")
    else:
        target = _EXPORTS.get(name)
        if target is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        module_name, attribute_name = target
        value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
