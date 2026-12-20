# GOAL_AVC.md — Unified Real-Time Desktop Agent Target

> **Mission:** Build a single unified multimodal desktop agent (**Skydive-class experience**) designed **Windows 11-first** for private/self-hosted GPU infrastructure — processing live desktop video, native audio, compressed thinking, and desktop actions **inside one unified model**, gated by a deterministic fail-closed `CapabilityKernel`.

---

## 1. North-Star Architecture (One Unified Model — Not Split Brains)

We are explicitly **not** aiming for a fragmented pipeline of separate Speech-to-Text -> Planner LLM -> Vision Grounder -> Text-to-Speech hops. Every hop adds serialization lag and context loss.

The locked end-state architecture matches the tightly coupled 3-leg real-time loop:

```text
+--------------------+     Full-Duplex WS/WebRTC     +------------------------------------------+
|  Windows Client    | ----------------------------> |        Single Unified Frontier Model       |
|  - Desktop frames  |       (~20-30 ms RTT)         |  Interleaves inside ONE forward stream:  |
|  - Mic audio       | <---------------------------- |  [Video Frame + Native Audio + Thinking    |
|  - HID execute     |   Actions + Voice + Overlays  |   + 10-Primitive Action + Pointer Heads]   |
|  (~15-25 ms)       |                               |            (<= 210-250 ms)               |
+--------------------+                               +------------------------------------------+
         |                                                                 |
         +---- Fail-Closed CapabilityKernel (grant + confidence + Esc) ----+
```

### Target Capabilities Required for Skydive Parity
1. **Single Interleaved Multimodal Loop (`At Once`):** Live desktop frame stream + raw native audio input + internal fast reasoning + immediate cursor/keyboard actuation + visual screen overlays/annotations inside one continuous model.
2. **Interactive Speed Budget (`< 350 ms` End-to-End):**
   - Client capture & HID dispatch: `<= 25 ms`
   - Full-duplex streaming transport: `<= 30 ms`
   - Unified model forward step: `<= 210-250 ms` (`FP8` + `flash-attn` + stateful KV cache)
   - Instant human takeover: interrupt mid-action via voice, mouse movement, or abort shortcut.
3. **Pixel-Only & Sovereign Edge (Where We Differentiate):**
   - Visual-only desktop observation (zero DOM, zero accessibility tree, zero external OCR hooks).
   - **Windows 11 primary native support** (where cloud macOS agents do not operate natively).
   - **Private-VPC / On-Prem GPU deployment** with deterministic `CapabilityKernel` action authorization (`0` external cloud LLM exfiltration).

---

## 2. Honest Baseline Today vs. Target (Zero Overclaiming)

| Component | Verified Current State (`option-a-p0-fixes`) | Unified Target (`GOAL_AVC`) |
|---|---|---|
| **Backbone** | `GUI-Actor-3B-Qwen2.5-VL` (`3.75B` open base + `38.36M` LoRA/action heads) | Unified Audio + Video + Thinking + Action Omni backbone |
| **Input / Reasoning** | Single desktop frame + text instruction (`0` native audio, `0` CoT thinking) | Continuous live video + native audio + interleaved fast thinking |
| **Windows 11 Control** | Retrieved completed Kaggle output `avcs-win11-100-stage2-train`, Epoch 6 `best.pt`, checkpoint SHA-256 `0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e`: held-out `16` episodes / `200` evaluated samples, `action_acc=40.50%`, `macro_recall=31.74%`, sharp/subpixel bbox `57.76% / 61.21%`; rare classes remain mostly `0%`. **`95 / 500`** clean `<5 ms` episodes collected (`5,847` steps, `10/10` actions). | Reliable execution across daily Windows apps + error recovery |
| **Grounding (`Showdown`)** | Untouched base `63.55%` strict (`557`, RTX 4090); `v8` `55.66%` strict / `64.81% @15px` (`557`, L4, [`benchmarks/results/l4_v8_557.json`](benchmarks/results/l4_v8_557.json)); **Retrieved Epoch 6 `best.pt`**: **`68.00%` strict / `75.00% @15px` on `Showdown-100` dev** (`1,003,520 px`, T4 mean `1,858.60 ms`, P95 `1,935.90 ms`; full-557 dev eval pending) | `>= 65-73%+` grounding + strong OSWorld / Windows task completion |
| **Serving Latency** | RTX 4090 loopback: `342.15 ms` WS P95 (`1,003,520 px`); AWS L4 eager `bf16`: `880.26 ms` P95; laptop CPU: OOM / iGPU `~13.3 s` | **`< 350 ms` E2E** on private serving GPU (`<= 210-250 ms` server P95) |

---

## Current verified status (2026-12-20)

- **Active phase:** Phase 1, real Windows 11 execution and Stage 2 validation.
  The strict Golden corpus is `95 / 500`; `405` qualifying episodes remain.
- **Latest retrieved completed real-Windows checkpoint:** Epoch 6 `best.pt`,
  SHA-256 `0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e`.
  It scored `68.00%` strict / `75.00% @15px` on the `Showdown-100`
  development slice (100/100 rows; not confirmatory; model-call P95
  `1,935.90 ms`). The held-out Windows report evaluated 200 samples across 16
  episodes: action accuracy `40.50%`, macro recall `31.74%`, sharp bbox
  `57.76%`, subpixel bbox `61.21%`; Gate 3 failed. It is not launch-ready;
  full-557 Showdown,
  ScreenSpot-Pro recovery, and live OSWorld evaluation are not passed.
- **Current retry:** Kaggle kernel
  `nandkishorrathod/avcs-step-4-windows-stage-2-real-corpus-v9` v10 failed
  before training because the source bundle lacked `DATA_PROVENANCE.yaml`.
  v11 failed before the first optimizer step. Rank 1 timed out waiting for a
  cache sentinel under the read-only source mount after rank 0 attempted cache
  creation there. v13 verified the cache fix, completed image fingerprints,
  and loaded the model, then failed before optimizer step 1 because
  `save_dir` still pointed under read-only `/kaggle/input/.../runs`. A local
  runner fix directs checkpoints, evaluation JSON, overlays, teacher data, and
  ZIP inputs to `/kaggle/working/avcs_step4_output`; it is being tested before
  packaging the next retry.
- **Gate 3:** `<350 ms` was measured for untouched base weights on RTX 4090;
  this does not establish latency for a fine-tuned Stage 2 checkpoint. The
  fine-tuned v8 L4 P95 was `880.26 ms`; the v11 model latency is unknown.
- **Gate 4 provenance:** the retrieved Epoch 6 checkpoint records zero
  synthetic samples, but its 1,600 HF grounding samples are summarized as
  `unknown_local`, and held-out image fingerprint checking was not performed.
  The paired training log names ShowUI (`1,204`) and OS-Atlas (`396`). A source
  attribution fix is in the pushed trainer; it does not change this old
  checkpoint or failed v11 run.
- **Phase 2 and Phase 3:** corpus scaling, outcome-verified DAgger/GRPO, and
  the unified audio/video backbone transition remain future work. The current
  3B policy has no native audio input or open-ended reasoning path.

---

## 3. Concrete Stage-Gated Roadmap (Zero Wasted Effort)

> Every Windows 11 trajectory recorded today (`LeRobot v3` MP4 + `<5 ms`-synced Parquet actions) is **backbone-agnostic**. Recording clean Windows 11 data now directly trains both today's `3B` policy and tomorrow's unified Omni backbone without re-recording.

### Phase 1 — Real Windows 11 Execution (In Progress — `95 / 500` Verified)
- **`95` real `<5 ms`-synced Windows 11 episodes** (`5,847` steps, `10/10` actions, 2 UIPI wait-only Task Manager clips excluded) uploaded privately to `nandkishorrathod/avcs-win11-100-verified` and trained on free Kaggle T4 (`avcs-win11-100-stage2-train`, `COMPLETE`).
- The retrieved Epoch 6 `best.pt` scored **`68.00%` strict / `75.00% @15px`** on Showdown-100 Dev and **failed** held-out Windows evaluation (`40.50%` action accuracy, `31.74%` macro recall, `57.76%` sharp bbox, `61.21%` subpixel bbox; 200 samples across 16 episodes). `right_click`, `double_click`, `drag_start`, `scroll`, and `stop` remain weak or missed.
- **Immediate gap:** Scale rare actions (`right_click`, `double_click`, `drag_start`, `scroll`, `stop`) + mix commercial-safe **`AgentNet`** trajectories, run full-557 dev eval, and verify live actuation on real Windows 11 apps (`Notepad`, `File Explorer`, `Browser`, `Calculator`).

### Phase 2 — Scale Verified Windows Corpus & Serving Speed (Gate 2 + Latency)
- Scale verified `<5 ms`-synced / `<2%`-CPU Windows 11 demos from `95 -> 500` (`405` qualifying episodes remain; include `10-15%` human recovery clips where misclicks/wrong windows are corrected).
- Run **Stage 3 outcome-verified RL (`GRPO`) + `DAgger`** on live failure traces so multi-step loops do not stall.
- Enable `flash-attn`, `torch.compile`, rolling visual KV cache, and TensorRT-LLM `FP8` on serving GPU (`RTX 4090` / `L40S` / `H100`) to hold server P95 `<= 210-250 ms`.

### Phase 3 — Unified Single-Model Omni Transition (Skydive-Class Experience)
- Upgrade only the base VLM backbone to a single **Audio + Video + Thinking + Action** Omni foundation model, attaching our proven `ParallelActionHeads`, `FlowMatchingDragExpert`, pointer heads, visual overlay outputs, and `CapabilityKernel`.
- Stream continuous desktop video + native user voice directly over `/ws/act` / WebRTC into that **one unified model** so voice understanding, reasoning, visual annotation, and desktop actuation execute together under **`< 350 ms` E2E**.

---

## 4. Non-Negotiable Engineering Rules

1. **No Fake Shortcuts (`No OCR / DOM / External Cloud API`):** Policy perception stays strictly pixel-only from live desktop frames.
2. **Evidence Before Scaling:** The first 95 strict Golden episodes and a real-Windows checkpoint exist, but the checkpoint has not passed held-out multi-step accuracy. Continue evaluation and collect the remaining 405 strict episodes; pass the 500-episode Gate 2 before scaling toward `1,000-5,000+` episodes.
3. **Fail-Closed Control (`CapabilityKernel`):** Unverified, low-confidence, or ungranted actions must always fail safe to `WAIT`/`STOP`.
4. **Canonical Status Docs:** Keep measured metrics and active limitations tracked in [`docs/PHASE1_EVAL_STATUS.md`](docs/PHASE1_EVAL_STATUS.md), [`docs/PHASE2_DATA_QUALITY.md`](docs/PHASE2_DATA_QUALITY.md), [`docs/VLA_MODEL_GUIDE.md`](docs/VLA_MODEL_GUIDE.md), and [`docs/roadmaps/ACE_PURE_RGB_VLA_ROADMAP.md`](docs/roadmaps/ACE_PURE_RGB_VLA_ROADMAP.md).
