# AVCS Pure-RGB VLA: model guide

This document describes the active desktop-control model in the repository.
It distinguishes the pretrained backbone, the action policy, optional
generation paths, safety checks, and measured checkpoint behavior. It does not
combine results from the separate legacy `avcs/` perception models or the
lightweight `PureRGBVLAPolicy` profiler with the production 3B model.

## Model identity

The active policy is [`MSGUIActorSinglePassVLA`](../avcs/models/gui_actor_singlepass.py),
using Microsoft's `GUI-Actor-3B-Qwen2.5-VL` model. Its Qwen2.5-VL backbone was
pretrained as a generative vision-language model. AVCS adds or fine-tunes a
GUI-Actor patch pointer, parallel action heads, and optional stateful/control
modules. This is not a model trained from scratch.

The intended deployment is local inference over RGB desktop frames plus the
user's task instruction. Once the base weights and AVCS checkpoint are installed
locally, the active VLA path needs no cloud LLM or remote planner. A fresh setup
still needs the model artifacts and software dependencies; “local inference”
does not mean the weights are bundled in this Git repository.

## One control step

For an ordinary step, the model processes the current frame and instruction in
one backbone forward call. It reads visual pixels and the instruction text; it
does not read DOM, accessibility trees, OCR output, window titles, or visual
Set-of-Marks overlays.

| Component | What it predicts or stores | Current behavior |
|---|---|---|
| Qwen2.5-VL-3B backbone | Instruction- and image-conditioned hidden states | Recomputed for each frame; the normal policy path does not call autoregressive `generate()` or the language-model head. |
| GUI-Actor pointer | A probability distribution over visual image patches | Selects a spatial region from RGB features and the instruction-conditioned pointer state. |
| Patch-local offset head | Optional within-patch coordinate adjustment | Its use depends on training/checkpoint state; it is not evidence of accurate localization by itself. |
| `ParallelActionHeads` | One of 10 action classes plus modifier, HID, and scroll predictions | Classes: `left_click`, `right_click`, `double_click`, `mouse_move`, `drag_start`, `scroll`, `hotkey`, `type_text`, `wait`, and `stop`. |
| `FlowMatchingDragExpert` | A continuous drag trajectory | If enabled by the checkpoint, five Euler integration steps produce a 16-waypoint candidate on each forward call. The runtime uses the candidate only when the predicted action is `drag_start`. This is a small generative control head, not free-form language generation. |
| `RollingKVMemory` | Recent pooled visual summary vectors | Optional, bounded to 16 steps by default. Despite its legacy name, it is not a transformer KV cache. |

The ordinary action/pointer policy is primarily discriminative: it classifies
an action and scores screen patches. `generate_calls=0` on that normal path is
not a claim that every optional feature is non-generative.

## What “generative” means here

There are three different things that should not be conflated:

1. **Pretrained backbone:** Qwen is an autoregressive generative VLM by design.
   The AVCS click/action path calls its transformer to obtain hidden states but
   bypasses text-token generation.
2. **Drag path:** If `enable_flow_drag=True`, `FlowMatchingDragExpert`
   iteratively generates a bounded 16-waypoint candidate during each forward
   call. The runtime exposes/uses it for actuation only when the action head
   predicts `drag_start`; generating the candidate itself is not action-gated
   in the current model code.
3. **Typing path:** The built-in PyTorch `type_text` burst may call local
   autoregressive generation after `type_text` is selected. It only accepts an
   explicitly quoted literal attached to a typing instruction and accepts the
   output only when it exactly matches that literal. It runs on CPU in the
   current implementation, does not inspect the RGB frame to infer text, and is
   unavailable in the current OpenVINO export because that bundle omits
   `lm_head` and an incremental decoding graph. Non-typing steps make no burst
   decoder call.

Therefore this policy is not an open-ended conversational assistant. It does
not return a rationale, write arbitrary text inferred from screen contents, or
claim to solve novel multi-minute tasks by internal chain-of-thought. It can
learn an instruction-conditioned next GUI action; longer workflows require
repeated observe/act cycles and successful learned behavior across those steps.

## Context and temporal memory

The locally cached GUI-Actor base config declares
`max_position_embeddings=128000`. That is the backbone's nominal positional
limit, not the amount of prior desktop history AVCS retains or a guarantee that
a 128k-token request is practical at the configured image resolution.

The active forward path passes the current task instruction and current image.
When rolling memory is enabled, `RollingMemoryState` retains at most 16 pooled
visual summaries. `RollingKVMemory` averages those summaries and fuses the
result with the current query. The Qwen call uses `use_cache=False`, so the
backbone is recomputed for each observation; there is no reuse of
`past_key_values`. The stored `action_history` field is compatibility state and
is not read by the current summary module. See
[`gui_actor_singlepass.py`](../avcs/models/gui_actor_singlepass.py) and
[`vla_cortex.py`](../avcs/models/vla_cortex.py).

At the configured `max_pixels=501760`, the latency audit observed a median of
640 visual tokens. Lower pixel budgets reduce visual work but can reduce
grounding accuracy; the measurements are recorded in
[`VLA_LATENCY_GATE.md`](VLA_LATENCY_GATE.md). Token pruning is disabled by
default and the production engine refuses to enable it without trained pruner
weights.

## Training and measured checkpoint status

The latest documented Stage 2 Windows run used a pretrained 3.79B-parameter
model, top-8 LoRA with rank 16, an unfrozen GUI-Actor pointer, and trainable
action heads. About 38.36M parameters were trainable; the pretrained base
weights remained frozen. The run used 1,644 training samples and 93 validation
samples from 40 Windows demo directories, with seven whole episodes held out.
Training lasted three epochs and ShowUI token pruning remained off. Full details
and checkpoint identity are in [`STEP4_RUN_AUDIT.md`](STEP4_RUN_AUDIT.md).

That checkpoint is **not launch-ready**. Its independent held-out Windows
evaluation reported 13.50% action accuracy, 24.50% sharp-box accuracy, and
25.83% subpixel-box accuracy. On Showdown-Clicks Dev it scored 110/557 (19.75%)
strict; on ScreenSpot-Pro it scored 4/250 (1.6%) strict. These are different
benchmarks/slices and must not be averaged. The production 3B path also misses
the `<350 ms` target by a wide margin; the latency audit reports roughly
13.35 seconds warm P50 on Intel GPU for its measured full-resolution setup.
See the gate reports for measurement scope and checkpoint-specific details.

These numbers do not show human-level or broad app-general behavior. They show
that the current policy has useful architecture components but still needs
better multi-step data, stronger action/grounding accuracy, verified recovery,
and substantially faster serving before autonomous desktop use.

## Safety and outcome verification

The network proposes actions; deterministic capability enforcement is a
separate software boundary. A mouse/keyboard action must have an explicit grant
and pass the configured query, coordinate, and confidence checks. The model is
not trained to enforce its own permissions, and confidence alone does not prove
that an action is safe or correct.

Driver dispatch is also not task completion. The VLA SDK now reports an
unverified dispatch as `AMBIGUOUS` unless a fresh observation and evaluated
postcondition establish the intended screen result. A later observation and
task-specific verifier are needed to claim success.

## Source of truth

- [`README.md`](../README.md): concise project and gate overview.
- [`PHASE1_EVAL_STATUS.md`](PHASE1_EVAL_STATUS.md): benchmark results and Gate 1 limitations.
- [`PHASE2_DATA_QUALITY.md`](PHASE2_DATA_QUALITY.md): recorder, synchronization, and Golden data status.
- [`VLA_LATENCY_GATE.md`](VLA_LATENCY_GATE.md): production versus surrogate latency measurements.
- [`STAGE2_WIRING.md`](STAGE2_WIRING.md): typing and token-pruning behavior.
- [`STEP4_RUN_AUDIT.md`](STEP4_RUN_AUDIT.md): training configuration, checkpoint provenance, and held-out results.
