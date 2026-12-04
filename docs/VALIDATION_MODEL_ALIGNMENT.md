# Validation Packages and the Active VLA

This repository contains several validation packages from different project
milestones. They are not separate production models. The active GUI policy is
the local `MSGUIActorSinglePassVLA` path documented in the root README.

## Active model

- Policy: `avcs.models.gui_actor_singlepass.MSGUIActorSinglePassVLA`.
- Runtime: `avcs.runtime.vla_engine.FastVLAInferenceEngine` and the packaged
  `avcs_sdk` live-agent path.
- Capture: `avcs_sdk.rgb_capture.PureRGBFrameCapture`, which returns fresh RGB
  pixels and fails closed if desktop capture is unavailable. It does not import
  or run `StreamingVisualCortexV2`.
- Evaluation sources: `avcs/eval/`, `kaggle/eval_gui_actor_showdown.py`, and
  the gate reports under `docs/`.
- Runtime inference must remain local and pure RGB. No cloud model, external
  planner, DOM, accessibility tree, or OCR is part of the active control path.
- The model currently uses the GUI-Actor/Qwen2.5-VL-3B pretrained backbone.
  “Local inference” does not mean the backbone was pretrained from scratch by
  this repository.
- `load_ms_gui_actor_backbone` is now local-only: it does not clone GUI-Actor
  and passes `local_files_only=True` to Hugging Face config, processor, and
  model loading. Stage the source under `runs/_ref_gui_actor`, install its
  `gui_actor` package, or set `AVCS_GUI_ACTOR_SOURCE_PATH`; stage the model in
  the Hugging Face cache or set `AVCS_GUI_ACTOR_MODEL_PATH` to a local model
  directory. Missing assets now fail with an error instead of fetching them.
- The `avcs-vla` and `avcs-ace` console commands now target
  `avcs_sdk.run_live_agent:main`, the active single-policy runtime. The older
  `avcs.runtime.runner` remains a compatibility runner and is not the active
  roadmap entry point.
- `avcs.runtime` exports are lazy now, so importing
  `avcs.runtime.vla_engine` does not eagerly import the legacy `AceRunner`,
  planner, and client stack. Those exports still load if explicitly requested.
- `avcs_sdk` and `avcs.models` package exports are lazy. The active live-agent
  module defers `EyeStream`, `FoveaReader`, narrator, and cognitive-planner
  imports to their legacy diagnostic/monitor paths. `LocalVLABridge` no longer
  imports narrator classes at runtime for type annotations.

## Adjacent validation packages

| Package | What it is | Relationship to active VLA | Current limitation |
|---|---|---|---|
| `avcs_suite_a/` | Deterministic local Windows fixture UI and independent state/target scorer | Architecture-neutral benchmark that could evaluate the active VLA | `runner.py` requires a project adapter; no built-in active-VLA task adapter is wired |
| `avcs_pilot/` | Milestone 6 controlled-pilot contracts, scenarios, and evaluator | Historical harness only | `RepositoryPilotAdapter` deliberately fails closed; it is not an active-VLA executor |
| `avcs_m7_validation/` | Milestone 7/8 fixtures, evidence auditor, and certification runners | Historical harness only | Phase C/D scripts identify `UnifiedCortex2M`, pin its old parameter count, and/or require external plugin factories; those results do not measure the active VLA |

## Other model-like and integration code

These paths are present in the repository but are not the active GUI policy.
The active runtime path inspected here is `avcs_sdk/run_live_agent.py` calling
`LocalVLABridge.act_from_rgb`, which delegates to the checkpoint-backed local
`FastVLAInferenceEngine`; the active method disables fallback when invoking the
engine.

| Paths | Classification | Roadmap relevance |
|---|---|---|
| `adapters/openai_operator.py`, `adapters/claude_computer_use.py`, `adapters/langchain_tool.py`, `avcs/drivers/openai_driver.py`, `avcs/drivers/anthropic.py` | External-provider / agent ecosystem integrations | Not part of the sovereign local VLA inference path; keep quarantined from live execution |
| `adapters/playwright_eye.py` | Browser-page screenshot integration; semantic browser actions currently fail closed | Not a Windows desktop control dependency; do not use it as evidence for pixel-only desktop gates |
| `avcs/vlm/florence_engine.py` | Separate Florence-2 local vision/OCR engine | Out of scope for the locked zero-OCR active VLA path |
| `avc/` and `packages/avc/` | Separate Artificial Visual Cortex model/package | Not the GUI-Actor VLA; its checkpoint or metrics must not be presented as active-VLA evidence |
| `forge/` | Separate CPU-oriented language/vision/control prototype | Not the active GUI policy; some shared/legacy imports exist, so do not delete the package without dependency analysis |
| `avcs/system1/`, `avcs/streaming_v1/`, `avcs/cortex/`, `avcs/goal_grounder.py`, `avcs/temporal_cortex.py` | Earlier perception/grounding model paths | Historical or auxiliary; their reported metrics do not establish current VLA gates |
| `avcs/drivers/ollama.py` | Local Ollama integration | Still an external runtime process/dependency; it is not the active VLA backend |
| `avcs_sdk/eye_stream.py`, `avcs_sdk/local_vla_bridge.py` legacy methods, and `run_live_agent.py --check/--monitor` paths | Compatibility/diagnostic surface | The live RGB action loop uses `PureRGBFrameCapture` and `act_from_rgb`; diagnostic/monitor modes must not be counted as active-policy evaluation |
| `avcs/runtime/runner.py` and `avcs/runtime/vla_server.py` | Older ACE runner and alternate Qwen server path | Not the active CLI/model path; server no longer auto-loads its legacy Qwen model by default and loads files locally only if explicitly enabled, but retains alternative inference implementations and must not be used to claim active-VLA results |

The active model still uses the pretrained GUI-Actor/Qwen2.5-VL-3B backbone and
loads its code/runtime dependencies (`torch`, `transformers`, `peft`, and
`accelerate` as configured). The no-service-dependency invariant means no
external inference service or planner during the active inference loop; it
does not mean the model was trained from random initialization or has no
Python/library dependencies. The loader is offline-only now, but full ownership
of pretrained foundation weights would require a separately trained replacement
backbone and is not achieved by this cleanup.

`avcs/models/vla_cortex.py` imports some structures from
`avcs/streaming_v2/model.py`. Therefore `avcs/streaming_v2/` is not classified as
wholly unrelated or safe to remove based on directory name alone.

The local fixture oracle is intentionally separate from the model. It reads
private fixture state after execution and scores the outcome; it is not an
inference provider or an external service. Do not pass oracle state, expected
values, target labels, or hidden fixture metadata into the VLA.

## Use and reporting rules

1. Use current VLA evaluator reports for claims about the active GUI model.
2. Treat M6/M7/M8 reports and checkpoints as historical unless a report
   explicitly records the active VLA checkpoint hash and backend.
3. Do not call Suite A end-to-end validation until a built-in adapter invokes
   the active VLA, captures only RGB, uses the local safety kernel, and records
   independent fixture-oracle outcomes.
4. Do not remove the independent oracle to make the validation “single model”;
   the model must not certify its own success.
5. No validation package may silently fall back to a cloud/provider model or
   synthesize a successful result when the active checkpoint is missing.

## Integration gap

The active runtime exposes one observation-conditioned action through
`FastVLAInferenceEngine.act`. The fixture and pilot runners expect a task-level
executor that can manage a workflow and return structured telemetry. A
checkpoint-backed, local task executor joining those interfaces has not been
verified in this checkout. Until that adapter exists, the three packages above
must not be presented as completed active-VLA task validation.
