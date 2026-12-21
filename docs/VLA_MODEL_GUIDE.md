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

The intended deployment follows a live-stream cloud-agent pattern: a Windows
client sends RGB desktop frames and the task instruction to an AVCS-controlled
cloud GPU service, then applies authorized actions locally. The model is
self-hosted by AVCS rather than called through a third-party hosted-model API.
The repository still contains local inference code; it is not the target
deployment, and end-to-end cloud streaming still needs verification. Model
artifacts and software dependencies are not bundled in this Git repository.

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

## Continuous desktop video: current state and target

AVCS's authenticated `/ws/act` endpoint accepts binary JPEG frame messages over
a persistent WebSocket and keeps only the newest unconsumed frame while
inference is busy. The normal packaged `run_live_agent` path and
`VLAClient.act()` remain synchronous one-frame/one-action calls. The CLI now
uses continuous streaming by default when `--base-url` selects a private VLA
server; `--screenshot-loop` opts back into synchronous turns. The
`--continuous-video` path runs capture, frame sending, and result receiving on
separate threads. It associates each result with its source frame sequence,
uses bounded queues, coalesces unsent captures, and drops predictions older
than the configured freshness limit (500 ms by default). This implementation
has not yet been exercised in an end-to-end run or accepted by a streaming
performance gate. Its shutdown telemetry includes captured/sent/coalesced
frame counts, matched and unmatched predictions, stale-result counts, and
capture-to-decision frame-age P50/P95.

The live path streams a sequence of timestamped RGB frames from desktop capture
while inference and actuation run, coalescing stale frames under load. Each
prediction is tied to its exact source frame sequence, and the runtime rejects
results that are too old before the `CapabilityKernel` can authorize an action.
Capture remains Pure-RGB: no DOM, accessibility tree, OCR, window-title
scraping, or visible overlays enter the policy input. The action gate, kill
switch, and fresh post-action verification remain in the loop.

```mermaid
flowchart LR
    D["Windows desktop"] -->|continuous RGB frames<br/>sequence + capture time| C["PureRGBFrameCapture (MSS)<br/>bounded latest-frame buffer"]
    C -->|authenticated binary frame stream| W["Persistent WebSocket"]
    W -->|newest available frame| M["Single-frame VLA policy"]
    M -->|action + source sequence| G["Freshness check<br/>CapabilityKernel"]
    G -->|authorized action| D
    D -->|fresh post-action frame| C
```

The current capture timestamp is the local monotonic time immediately after
the MSS capture returns; it is not a WGC presentation timestamp and does not
meet the separate Gate 2 synchronization requirement. WGC-backed timestamps
and recorder integration remain follow-up work.

This is continuous **frame streaming**, not native video-token input or
interleaved audio/video reasoning. The active model still runs one visual frame
per forward pass; native audio understanding is not implemented. The current
T4 Stage-2 Showdown model latency is about 1.55 seconds per inference, longer
than the stream's default 500 ms action freshness limit. The new path therefore
continues to capture and stream frames but will drop those stale actions until
serving latency improves or a stricter matched safety/latency gate justifies a
different freshness limit. Report the capture rate, dropped/coalesced frames,
frame-age-at-action, end-to-end P50/P95, and task success together before
claiming this path provides a low-latency interactive experience.

To use the remote stream on Windows, run
`python -m avcs_sdk.run_live_agent --goal "..." --base-url <private-vla-url>`.
Use `--screenshot-loop` to force the previous synchronous capture/action loop.
Live hardware control still requires `--live` and explicit `--grant` values;
dry-run remains the default.

- **Long-term unified target (`Frontier Vision`, unimplemented in 3B baseline):**
  The roadmap target for Gate A4+ transitions from the current vision+text-only
  `GUI-Actor-3B-Qwen2.5-VL` base to a single unified Omni backbone that handles
  live desktop frames, native audio, compressed reasoning, and action heads in
  one model (`<350 ms` E2E budget) without separate ASR/TTS planner hops. Current
  `<5 ms` `LeRobot v3` Windows 11 recordings and action heads remain directly
  reusable across that backbone transition.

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

**Latest retrieved artifact (2026-12-20):** The completed real-Windows Kaggle
output ZIP contains an Epoch 6 `best.pt` with SHA-256
`0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e`. Its
Showdown-100 Dev report is `68/100` strict and `75/100 @15px` (not confirmatory;
model-call P95 `1,935.90 ms`). Its held-out Windows report is `40.50%` action
accuracy and fails (`31.74%` macro recall; `57.76%` sharp bbox; `61.21%`
subpixel bbox, 200 samples over 16 episodes). The earlier Epoch 5 values
documented below refer to a different checkpoint and are historical.

The latest **completed real-Windows** Stage 2 run used the pretrained 3.79B
GUI-Actor backbone and the private `avcs-win11-100-verified` corpus. It trained
on 95 strict-sync real Windows 11 episodes (5,847 steps), with no synthetic
fallback. Epoch 5 `best.pt` scored 68/100 strict (68.00%) and 77/100 within
15 px on a **Showdown-100 development slice** at `1,003,520 px` on Tesla T4
(mean model-call latency 1,776.30 ms). This slice is not confirmatory and a
full 557-row evaluation is still pending. On 13 held-out real Windows episodes,
the report failed with 33.50% action accuracy, 49.12% sharp-box accuracy and
49.12% subpixel-box accuracy; rare classes including right click, double click,
drag, and scroll were weak or missed. The checkpoint is **not launch-ready**.
Exact report and checkpoint SHA-256 are in
[`PHASE1_EVAL_STATUS.md`](PHASE1_EVAL_STATUS.md).

The earlier 3-epoch Stage 2 checkpoint from 40 Windows demo directories is a
separate model/run: 1,644 training samples, 93 validation samples, seven held
out episodes, top-8 LoRA with rank 16, unfrozen pointer and trainable action
heads, with ShowUI pruning off. Its independent held-out Windows report was
13.50% action accuracy, 24.50% sharp-box accuracy and 25.83% subpixel-box
accuracy; it scored 110/557 (19.75%) strict on Showdown-Clicks Dev and 4/250
(1.6%) strict on ScreenSpot-Pro. Do not merge those numbers with the later
95-episode checkpoint. Full details are in
[`STEP4_RUN_AUDIT.md`](STEP4_RUN_AUDIT.md).

The current follow-up Kaggle kernel
`nandkishorrathod/avcs-step-4-windows-stage-2-real-corpus-v9` v11 failed before
the first optimizer step: rank 1 timed out waiting for a dataset cache sentinel
under the read-only `/kaggle/input` source mount. That cache fix worked in v13:
rank 1 loaded the 1,200-sample cache and both ranks completed image
fingerprinting and model loading. v13 then failed before optimizer step 1
because `save_dir` still pointed under the read-only source mount. The local
runner now redirects mutable artifacts to `/kaggle/working/avcs_step4_output`;
the corrected bundle and retry are pending. v12 was cancelled before output.
v10 failed before training because its source bundle omitted
`DATA_PROVENANCE.yaml`. The model's current status is therefore the completed
95-episode checkpoint above, not a claimed v11 result. The strict Golden corpus
is `95/500` episodes; Gate 1
and full Gate 3 remain open. The 3B production path still misses `<350 ms` on
local Intel GPU. A separate RTX 4090 result meets the latency bar only for
untouched base weights, not this fine-tuned checkpoint. See the gate reports
for exact hardware and measurement scopes.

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
