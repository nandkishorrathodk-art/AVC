# Department: Models (`avcs.models`)

## 1. Responsibilities & Boundaries
- Hosts neural architectures for several distinct project prototypes; these are
  not one interchangeable model family.
- The active desktop VLA is `MSGUIActorSinglePassVLA` with the
  `GUI-Actor-3B-Qwen2.5-VL` backbone, patch pointer, parallel action heads, and
  optional pooled temporal summaries. See `docs/VLA_MODEL_GUIDE.md` for the
  active-path scope and measured checkpoint limits.
- `PureRGBVLAPolicy` / `VLACortexModel`, `ShowUITokenPruner`, DAgger modules,
  and local VAM/grounding classes are separate supporting or experimental
  paths; their metrics must not be attributed to the 3B checkpoint.
- `RollingKVMemory` is a legacy name for bounded pooled visual summaries, not
  transformer KV-cache reuse. The Qwen backbone currently recomputes each frame.
- `FlowMatchingDragExpert` can produce a 16-waypoint candidate in five
  integration steps when enabled; see the model guide for when runtime uses it.

## 2. Allowed Imports
- Standard Library (`math`, `typing`, `dataclasses`, `time`).
- `torch`, `torch.nn`, `torch.nn.functional`.
- `numpy`.
- `avcs.protocol` (for action and coordinate interpretations).

## 3. Forbidden Imports
- STRICT LINUX/KAGGLE SAFE: NEVER eagerly import Windows-only modules (`win32gui`, `ctypes.windll`, `avcs.os_io`).
- NEVER import training pipelines (`avcs.train`) or live runners (`avcs.runtime.runner`).

## 4. Sub-Agent Contract
- Exposes model modules and forward callables with documented checkpoint and
  preprocessing requirements.
- The `<350 ms` P95 target is currently unmet by the production 3B path. Do not
  claim compliance from a lightweight surrogate, compile check, or profiler.
- Training and runtime paths must name the exact model family and checkpoint
  being measured.
