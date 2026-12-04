# Department: Runtime (`avcs.runtime`)

## 1. Responsibilities & Boundaries
- Contains multiple runtime prototypes; the active packaged desktop VLA entry
  is `avcs_sdk.run_live_agent` backed by the local `avcs.runtime.vla_engine`
  path. See `docs/VLA_MODEL_GUIDE.md` and `README.md`.
- Capture, preprocessing, session memory, model invocation, capability checks,
  action dispatch, and any available postcondition verification are distinct
  stages and must be reported separately.
- `AceAgent`, `AceRunner`, `CognitivePlanner`, `CustomLLMClient`, and
  `LocalVAMClient` are legacy/alternative paths, not a second brain in the
  active VLA loop. Cloud LLM egress is not an active-VLA fallback.
- Dispatch completion alone does not prove the requested screen state was
  reached; report an outcome as verified only when an independent postcondition
  check supports it.

## 2. Allowed Imports
- Standard Library (`os`, `sys`, `time`, `re`, `logging`, `pathlib`, `typing`, `json`, `dataclasses`).
- `avcs.protocol` (for action schemas and coordinate transformations).
- `avcs.os_io` (for desktop observation and hardware actuation on Windows).
- `avcs.models` (for reflex model evaluation and local VAM fallback).
- `avcs.data` (for trajectory logging and episode recording).
- `PIL.Image`.

## 3. Forbidden Imports
- Training loops or dataset optimizers (`avcs.train`).
- Direct low-level Win32 ctypes calls (these belong exclusively in `avcs.os_io`).

## 4. Sub-Agent Contract
- Keeps the local VLA control path single-policy and keeps capability
  enforcement outside model predictions.
- Exposes the entry points implemented by each runtime; do not assume the
  legacy `AceRunner`/`AceAgent` APIs describe the packaged VLA.
- Coordinates OS interaction through adapters and distinguishes dispatch from
  verified task completion.
