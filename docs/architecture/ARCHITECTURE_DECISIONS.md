# Architecture Decisions

## Locked north star

Build one sovereign, single-pass Pure-RGB streaming VLA for desktop control,
following a live-stream-to-cloud-agent interaction pattern: a Windows client
streams RGB frames to an AVCS-controlled cloud GPU and applies authorized
actions locally. The owner's north star overrides the optional System 1 / System
2 split in the tracked [project roadmap](../roadmaps/ACE_PURE_RGB_VLA_ROADMAP.md):
no split brains, DOM, accessibility tree, OCR, or third-party hosted model/API
dependency. Keep legacy components isolated until their active-path dependencies
are verified; do not remove them as part of this decision.

Validation packages are supporting infrastructure, not additional model
brains. Their relationship to the active VLA and their current integration
gaps are tracked in [`VALIDATION_MODEL_ALIGNMENT.md`](../VALIDATION_MODEL_ALIGNMENT.md).

"Single-pass" describes the normal per-observation policy call, not a claim that
the full desktop loop currently meets real-time latency. The `<350 ms` target is
unmet by measured production 3B runs. The repository still contains local
inference code, but the deployment target is cloud inference. The AVCS cloud
service requires model weights and a trained checkpoint that are not bundled in
this repository. See
[`docs/VLA_MODEL_GUIDE.md`](../VLA_MODEL_GUIDE.md) for model, memory,
generation, and checkpoint scope.

## Unified Frontier Target (Audio + Video + Thinking + Action in One Model)

The project's end-state architectural goal is **one unified multimodal model**
(matching the Frontier loop: `Client` -> `Network` -> `Single Unified Model` ->
`CapabilityKernel` -> `Desktop`), avoiding a fragmented pipeline of separate
ASR/TTS voice bots and standalone planners:

- **Current active baseline (Gates A1–A3):** `MSGUIActorSinglePassVLA` uses
  `GUI-Actor-3B-Qwen2.5-VL` (`~3.75B` base + `~38.36M` AVCS LoRA/action heads).
  It takes one desktop frame plus text instruction (`0` native audio and `0` CoT
  thinking tokens) to validate Windows 11 actuation, `<5 ms` synchronization, and
  private-GPU serving first.
- **Target Frontier Vision milestone (Gate A4+):** Evaluate a unified
  **Audio + Video + Thinking + Action** Omni backbone so
  live desktop frames, native audio, fast reasoning, and 10-primitive actions run
  inside one continuous loop targeting **`<350 ms` E2E** in customer or
  private infrastructure. Measure the client, network and model on the same
  live run when assigning latency budgets.
- **Data & control continuity:** Carry forward the synced Windows trajectories,
  streaming protocol and fail-closed `CapabilityKernel`. The action and drag
  head designs can be tested with a new backbone. Their trained weights may
  require feature adapters or retraining because hidden dimensions and
  representations can differ.
- **Model selection:** Keep GUI-Actor active through corrected V14 evaluation
  and a real Windows streaming baseline. MiniCPM-o 4.5 is a candidate for a
  self-hosted voice interruption test. Select a replacement only after it is
  tested on the same Windows tasks and latency contract.
  [OpenBMB model card](https://huggingface.co/openbmb/MiniCPM-o-4_5)
