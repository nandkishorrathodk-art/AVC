# AVCS 3B Research & Optimization Log

This document records **verified engineering facts, local code upgrades, literature comparisons, and next experiments** for the active single-pass Windows desktop VLA (`MSGUIActorSinglePassVLA`: `microsoft/GUI-Actor-3B-Qwen2.5-VL` + `ParallelActionHeads`).

> **Scope & Honesty Rule:** Do not claim general reasoning parity with frontier cloud models, native audio, `<350 ms` latency on T4/CPU, or autonomous multi-step task completion until verified on held-out locked benchmarks and live Windows tasks. All numbers below are either directly measured in this repository or explicitly attributed to published papers.

---

## 1. Current Verified State (`₹0` Budget: Free Kaggle 2× T4 + Local Laptop)

### Datasets
- `runs/golden_corpus_verified` (untouched baseline): `109` episodes, `6,710` steps, max P95 sync `4.9649 ms`.
- `runs/golden_corpus_119`: `119` episodes, `6,985` steps, `0` QA failures, max P95 sync `4.9649 ms` (`100%` `1920×1200 @ 1.5×` DPI, `0%` subgoals).
  - Action counts: `mouse_move: 4560`, `wait: 904`, `left_click: 447`, `type_text: 405`, `hotkey: 379`, `scroll: 185`, `drag_start: 36`, `double_click: 28`, `right_click: 25`, `stop: 16`.
  - Kaggle dataset: `nandkishorrathod/avcs-win11-golden-119` (`ready`).

### Observed Run Progression (Apples-to-Apples Notes)
- **Earlier 109-ep baseline** (`1,042` held-out steps): `action_acc=38.29%`, `macro=24.16%`, `left_click=4/52`, `mouse_move=321/827`, `wait=52/92`, `right_click/double_click/drag_start/stop = 0%`, Showdown-100 `68%` strict / `73% @15px` (`1,703.59 ms` P50). Collapsed heavily toward `wait`.
- **Dedup 109-ep run** (`move_cap=3`, `sqrt`, `w_action=2.5`, 3 epochs): `action_acc=16.31%`, `macro=24.64%`, `left_click=23/52`, `mouse_move=85/827` (`364` predicted as `left_click`), Showdown-100 `65%` strict / `73% @15px` (`1,912.03 ms` P50). Flipped collapse from `wait` → `left_click`.
- **Move-cap + inverse-weight 119-ep run** (`move_cap=8`, `inverse max=15`, `w_action=4.0`, 4 epochs, `821` held-out steps): `action_acc=37.39%`, `mouse_move=214/576 (37.1%)`, `left_click=18/36 (50.0%)`, **all 4 rare classes still `0%`**, `Val Subpixel` dropped `47.5% → 40.0%`, Showdown-100 `63%` strict / `72% @15px` (`1,657.01 ms` P50). **Takeaway:** raw `15×` inverse CE weighting degrades pointer grounding without lifting scarce classes.

### Latest Completed Kaggle Run (Action-Geometry + Detached Action Head)
- Kernel: `nandkishorrathod/avcs-win11-action-geometry-train` (`2× T4`, private, **`COMPLETE`**, `4h 44m`).
- Source dataset: `nandkishorrathod/avcs-action-geometry-source` (`1.80 MB`, digest `2f7b41b5824cf2f7374e64f6ba7fef2adb7431ded2dfb760be013170ac4caa42`).
- Replay cache: `showlab/ShowUI-desktop: 600` + `OS-Atlas macos: 600` = `1,200` samples across `208` unique screenshots (`cache_desktop_clean_v2_aspect_1200_max12.pt`).
- Split: `Train = 3,873` / `Held-out = 433` across `17` pinned Windows episodes (`include_action_suffix=False`, `0` QA failures, `63` duplicate WAITs removed, `exact_sha256=0`, `dhash_exact=25`, `dhash_near_val=76`).
- Trainable inventory: `40,339,154` params (`1.0631%` — heads `5,125,842` @ `lr=3e-4`, LoRA/pointer `35,213,312` @ `lr=1e-5`); `448` FP16 clamp hooks active; `NaN_skips=0`; `Peak VRAM=8.37 GiB`; `3.36 s/step`.
- **Best checkpoint:** Epoch 4 (`145` tensors, `sha256=851d1440cf030607dd5bf0a825df914b3d2a3688783852a08f0c91b5ffd5fef5`, `guard_score=28.23%`).
- **Measured results vs previous 119-ep run (same `17` pinned episodes, `821` steps):**
  - `action_acc`: `37.39%` → **`49.09%` (`403/821`, `+11.70 pts`)**
  - `macro_recall`: `23.62%` → **`28.97%` (`+5.35 pts`)**
  - `left_click`: `18/36 (50.0%)` → **`24/36 (66.7%)`** · `mouse_move`: `214/576 (37.1%)` → **`307/576 (53.3%)`**
  - `right_click`: `0/3` → **`1/3 (33.3%)`** (first non-zero, tiny `n=3`) · `scroll`: `1/9` (`scroll_l1=0.2255`) · `hotkey`: `1/22` (`hid=50.0%`, `mod=54.55%`) · `type_text`: `12/15 (80.0%)` · `wait`: `57/140 (40.7%)`
  - Still `0%`: `double_click (0/5)`, `drag_start (0/9)`, `stop (0/6)` (`drag_wp_l1=0.1584`, `ep_l1=0.2236`)
  - Windows bbox (`sharp / subpixel`): `29.25% / 29.25%` → **`29.57% / 30.68%`**
  - `Val Subpixel` (200 held-out): `40.0%` → **`60.0%` Ep4 (peaked `62.0%` Ep3; `Val Strict 57.0%`, `Val Patch 49.0%`)**
  - **`drag_start` pointer fix CONFIRMED** (via zero-GPU Kaggle CPU diag `avcs-gate3-cpu-diag`): `P50` error plunged **`499.2–499.8 px → 11.5 px` subpixel (`6/9 <= 15px` vs `0/11` previously)**; sharp `P50=18.3 px` (`3/9 <= 15px`, 1+ outlier `max=1211.2 px`).
  - **Subpixel offset head lift (held-out Windows):** `left_click <=15px` jumped **`8/36` (sharp `P50=19.0 px`) → `24/36` (subpixel `P50=10.3 px`)**. `double_click` `P50=18.6 px` (`2/5 <=15px`), `right_click` `P50=22.5 px` (`1/3 <=15px`), `mouse_move` `P50=97.6 px` (`14/576 <=15px`).
  - **Full `821`-step confusion matrix highlights:** `right_click` is no longer dead (`9` predicted total: `1` TP, `4` wait, `2` move, `1` left_click, `1` drag_start); `double_click` (`3` left_click, `2` wait); `drag_start` (`5` wait, `2` left_click, `1` scroll, `1` right_click); `stop` (`0` predicted — only `10` training rows); `type_text` (`12` TP, `3` hotkey); `hotkey` (`12` wait, `4` move, `2` scroll, `2` type_text, `1` left_click, `1` TP); `mouse_move` false-`left_click` rate fell to `82/576` (`14.2%`).
  - `Showdown-100` subpixel strict: `63.00%` → **`69.00%` `[59.37%, 77.22%]`** (`77.00% @15px`; sharp `64.00%` / `79.00% @15px`; T4 latency `1,681.72 ms` P50, `1,709.94 ms` P90). **Not confirmatory** until full `557`-sample Showdown completes!

---

## 2. Exact Model, Context Window & KV-Cache Math
Active backbone: **`GUI-Actor-3B-Qwen2.5-VL`** (dense `3.754B`, `36` layers, `hidden=2048`, `kv_heads=2`, `head_dim=128`).
- **Weights:** FP16/BF16 `6.99 GiB` · INT8/FP8 `3.50 GiB` · INT4 `1.75 GiB`.
- **Actual context per frame:** `~960` visual tokens (`752,640 px` @ `28×28`) + `~100` prompt tokens ≈ **`~1,060` tokens** (not hundreds of thousands of tokens).
- **KV cache/token:** FP16 `36.0 KiB/tok` (`37.3 MiB` @ `1,060`, `72.0 MiB` @ `2,048`, `144.0 MiB` @ `4,096`); FP8 `18.0 KiB/tok`.
- **Temporal memory:** `RollingKVMemory` is a fixed `16`-step sliding feature memory.
- **Visual-token attention FLOPs** (`752,640 px = 1.00×`): `1,003,520 px = 1.69×`, `501,760 px = 0.49×`, `313,600 px = 0.22×`, `200,704 px = 0.11×`.

---

## 3. Root-Cause Bugs Fixed & Local Optimizations Implemented

1. **`drag_start` pointer-target mismatch (~460–500 px error):**
   - `avcs/data/native_recorder.py` stores the `left_up` release endpoint in `target_xy` for `drag_start` (`action_kind == 4`), while `drag_trajectory_xy[0]` / `cursor_pre_xy` is the start handle.
   - Added shared `resolve_pointer_target_xy()` in `avcs/data/lerobot_v3.py` and wired into both `kaggle/train_vla_gui_actor.py` and `avcs/train/overfit_check.py`. Full `drag_trajectory_xy` continues supervising the drag expert.
2. **Touchpad `scroll_delta` `dx` noise:**
   - Added `denoise_scroll_delta(..., axis_ratio=0.35)` in `avcs/data/lerobot_v3.py` (cleans `123/185` vertical-dominant scroll rows in `golden_corpus_119` while preserving `60` diagonal + `2` horizontal-dominant rows).
3. **Removable/gated FP16 overflow clamp hooks:**
   - Added `resolve_fp16_guards_enabled()` (`AVCS_FP16_GUARDS=0`), tracked hook handles, and `remove_fp16_overflow_guards()` in `avcs/models/gui_actor_singlepass.py` + `--disable-fp16-guards` in `kaggle/eval_gui_actor_showdown.py`. Defaults stay ON for T4 FP16 safety.
4. **Static system-prompt KV prefix cache (opt-in):**
   - Added `enable_static_prefix_cache` (`AVCS_STATIC_PREFIX_CACHE=1`) to `MSGUIActorSinglePassVLA` for single-stream `eval()` (`b == 1`). Caches immutable cloned `(k, v)` pairs for tokens before `<|image_pad|>`, preserves 3D mRoPE `position_ids` + `cache_position`, and clears cleanly on `merge_lora_weights()` and `train(True)`.
5. **A/B Latency & Parity Benchmark Script:**
   - Added `benchmarks/bench_vla_resolution_guards.py` sweeping `max_pixels` (`752640,501760`), FP16 guards (`on,off`), and prefix KV cache (`off,on`).
6. **Full-Screen-Preserving Smart Token Pruner (`avcs/models/vla_cortex.py`):**
   - **Locked invariant:** Full screen stays visible (**no crop-and-zoom**).
   - Added 3 opt-in flags (all default OFF) to `ShowUITokenPruner`:
     - `inter_frame_diff_weight` + `prev_features` (`GUI-Drop` style transition bonus)
     - `window_size > 1` (`STP-GUI` style non-overlapping `W×W` window scoring)
     - `neighbor_compensation` + `compensation_weight` (`GUI-Drop` style nearest-neighbor feature pooling for dropped tokens, differentiable)
7. **Verifiable Rule-Based Reward Loss (`VerifiableGUIRewardLoss` in `avcs/models/vla_cortex.py`):**
   - `UI-R1` / `DigiRL` inspired opt-in group-relative advantage loss (bounded binary/shaped action + bbox rewards, optional class bonus, KL regularization to reference logits). Designed to avoid raw `15×` inverse CE gradient explosion.

---

## 4. External Comparisons & MoE Hardware Reality

| System | Paradigm | Speed / Scale | Honest Comparison vs AVCS |
| --- | --- | --- | --- |
| **Ace** (General Agents / Sherjil Ozair) | Behavior-trained directly on human screen + mouse + keyboard logs | Reported "fraction of a second"; ~80% internal click benchmark; proprietary | Closest philosophically to AVCS; gap is data scale, end-to-end proof, and serving hardware |
| **Skydive + GPT-6.1 Terra** (OpenAI) | Continuous live desktop video + raw audio streaming in ChatGPT desktop | Reported 17×–26× faster than legacy harnesses; OSWorld 2.1 ~11m → ~2m; closed cloud cluster | Different league for general reasoning, native audio, and unseen multi-app planning |
| **AVCS** (this repo) | Single-pass `GUI-Actor-3B-Qwen2.5-VL` + `ParallelActionHeads`, `0` decode tokens on normal path, fail-closed kernel (`peak_probability >= 0.75`) | Measured `1,657 ms` P50 on free T4; `63–68%` strict / `72–75% @15px` Showdown-100; `₹0` spend | Open/owned stack; live multi-step Windows completion and rare classes `>0%` still unproven |

### Why We Do Not Switch to a 30B MoE Backbone on Free Kaggle T4 (`16 GiB`/GPU)
On MoE, **speed follows active parameters, but VRAM follows total parameters**:
- `Qwen3-VL-30B-A3B` (`~31B` total, `3B` active): FP16 `~62–68 GB`, INT4 `~16–19 GB` (`24 GB+` with KV/vision) → **does not fit** 16 GB T4.
- `DeepSeek-VL2-Small` (`~16B` total, `2.8B` active): BF16 `~32–35 GB`, INT4 `~11–14 GB` (tight inference only).
- `DeepSeek-VL2-Tiny` (`~3.37B` total, `1.0B` active): fits T4, but loses Microsoft's pretrained `multi_patch_pointer_head`.

---

## 5. Literature Behind Our Compact-3B Strategy
- **Coordinate-free pointer grounding:** `GUI-Actor-3B` reports `42.2%` on ScreenSpot-Pro vs `UI-TARS-72B` (`38.1%`).
- **Rule-based RL / verifiable rewards:** `UI-R1-E-3B` (`~89.2%`) and `InfiGUI-R1-3B` (`~87.5%`) outperform `Qwen2.5-VL-72B` (`~87.1%`) on ScreenSpot; `DigiRL` lifted a `1.3B` VLM from `17.7% → 67.2%` on AitW.
- **Full-screen visual pruning:** `ShowUI` (`-33%` tokens, `1.4×` speedup), `STP-GUI` (`W=4` windows, `21%` retention keeps `77.7%` success, `-57%` prefill FLOPs), `GUI-Drop` (training-free inter-frame similarity + neighbor compensation, `40%` retention matches/beats baseline, `-41.7%` prefill FLOPs).
- **Streaming architecture:** `Dispider` (disentangled perception/decision/reaction KV), `Flash-VStream` (dual synopsis + detail memory).
- **Data scaling / self-correction:** `OS-Genesis` (reverse task synthesis), `OpenCUA` (failure-driven self-improvement `+3.9 pts` on OSWorld-Verified).

---

## 6. Next Experiments (Strict Single-Variable Discipline)
1. **Finish & audit queued Kaggle action-geometry run** (`avcs-win11-action-geometry-train`) on the pinned 17 held-out episodes; verify whether `drag_start` error drops sharply and whether `right_click`/`double_click`/`drag_start`/`stop` move above `0%` without hurting Showdown-100.
2. **Run full `557`-sample Showdown** on the best checkpoint (not just `100` dev samples) — hard bar: **beat `63.55%` untouched `GUI-Actor-3B` baseline**.
3. **Run `benchmarks/bench_vla_resolution_guards.py` on T4/GPU** with merged trained weights to measure exact latency, VRAM, NaN/overflow count, and coordinate parity for `752,640` vs `501,760 px`, guards ON vs OFF, and prefix KV cache OFF vs ON.
4. **Wire `VerifiableGUIRewardLoss` as a controlled post-SFT stage** (or small auxiliary RL weight) once the current run establishes a clean baseline.
5. **Close the data gap:** record targeted `right_click`, `double_click`, `drag_start`, `stop`, underrepresented hotkeys (`ctrl+a`/`v`/`w`/`s`), and at least one additional resolution/DPI (`1080p` / `1.25×`).

---

## 7. Long-Horizon Proposed Architecture (Adaptive Temporal VLA — NOT Yet Implemented)

> **Architecture Freeze Rule:** Do not add new architectural modules to the active training path until the grounding regression (`55.66%` older full-557 vs `63.55%` baseline) and `0%` rare-action classes are resolved.

Proposed feedback cycle: **`Perceive → Predict → Act → Verify → Adapt → Remember`**

| Proposed Pillar | Current `AVCS-v1` Foundation | Missing / Long-Horizon Target |
| --- | --- | --- |
| **Continuous temporal vision** | Full-screen `ShowUITokenPruner` (`prev_features` diff, `W×W` windows, neighbor compensation) + static prompt KV prefix cache | Cross-frame visual KV reuse (recompute only changed patches) |
| **Adaptive dual-speed intelligence** | Single-pass `0`-decode action/pointer path; literal-only `type_text` burst | Learned router choosing fast reflex vs deep reasoning |
| **Predictive world model** | None active on the 3B VLA | **Latent-feature delta predictor** (cheap expected UI-change check; not pixel video generation) |
| **Parallel action chunking** | `FlowMatchingDragExpert` (`16`-point drag trajectory chunk) | Multi-step discrete action chunks with screen-change interrupt |
| **Persistent episodic memory** | `RollingKVMemory` (`16`-step sliding feature memory + recency decay) | Dual-tier synopsis + active-region memory & cross-session recall |
| **Self-correcting execution** | Fail-closed `WAIT`/`STOP` fallback + `VerifiableGUIRewardLoss` prototype | Learned recovery policy trained on failure → recovery trajectories |
| **Capability-native security** | Fail-closed Capability Kernel (`peak_probability >= 0.75`, explicit grants) | Predictive pre-execution risk verification |

### Reality-Check Notes on Long-Horizon Targets (Research Targets, Not Achieved)
- **`<100 ms` P95 fast path:** Measured RTX 4090 BF16 SDPA baseline on untouched weights is `155.16 ms` (`501,760 px`), `239.50 ms` (`752,640 px`), and `337.55 ms` (`1,003,520 px`). Sub-100 ms requires fewer visual tokens without grounding loss and/or FP8/TensorRT-class serving.
- **`95%+` grounding & action accuracy:** Long-horizon target; immediate gates are `>63.55%` on full `557` Showdown, rare classes `>0%`, and completed multi-step live Windows 11 tasks.
- **30 FPS perception target:** Requires asynchronous perception (lightweight diff/observation loop) decoupled from neural action inference — not 30 full 3B forward passes per second.
- **Modality scope:** Active `GUI-Actor-3B-Qwen2.5-VL` backbone covers **Vision + Language + Action heads only** (legacy voice prototypes live separately in `avcs/voice/`). Native Audio is deferred to Phase 7.

---

## 8. Mission Charter, Phase 1–8 Gates & Engineering Principles

> **Mission:** Develop a unified, real-time intelligence model capable of perceiving, understanding, reasoning, predicting, learning, and acting within arbitrary digital environments, with efficient computation and independently enforced security.

*(Long-horizon research direction — not a claim of achieved parity or superintelligence. Every architectural decision is evaluated against three criteria: **greater intelligence**, **lower computational cost**, and **stronger autonomous generalization**.)*

### Phase 1–8 Roadmap
| Phase | Focus | Status |
| --- | --- | --- |
| **Phase 1 — Neural foundation** | Fix grounding degradation, action accuracy, and baseline model stability | **IN PROGRESS** (49.09% Win action acc, 69% Showdown-100; full-557 eval + rare classes pending) |
| **Phase 2 — Real-time perception** | Temporal vision, incremental visual encoding, efficient inference | Prototypes gated off (`ShowUITokenPruner`, prefix KV cache) |
| **Phase 3 — Predictive intelligence** | Environmental dynamics & latent future-state prediction | Locked behind Phase 1 |
| **Phase 4 — Native reasoning** | Adaptive computation, hierarchical planning, uncertainty estimation | Locked behind Phase 1 |
| **Phase 5 — Persistent intelligence** | Working, episodic, and semantic memory + reusable skills | Locked behind Phase 1 (`RollingKVMemory` baseline only) |
| **Phase 6 — Autonomous learning** | Interactive RL, self-correction, controlled skill acquisition | `VerifiableGUIRewardLoss` unit-tested prototype; locked behind Phase 1 |
| **Phase 7 — Unified AVC model** | Joint perception, language, native audio, reasoning, memory, action | Locked behind Phase 1–6 |
| **Phase 8 — Frontier evaluation** | Independent head-to-head evaluations vs leading computer-use models | Locked behind Phase 1–7 |

### Phase 1 Exit Gates (Required Before Opening Phase 2+)
1. Beat **`63.55%`** untouched `GUI-Actor-3B` on **full `557`-sample Showdown** (not only the `100`-sample dev slice).
2. Lift `right_click`, `double_click`, `drag_start`, and `stop` above **`0%`** and substantially reduce `drag_start` localization error.
3. Complete **real multi-step Windows 11 tasks** end-to-end under the fail-closed Capability Kernel.
4. Re-measure serving latency using **merged fine-tuned weights** (not only untouched base weights).

### Non-Negotiable Engineering Principles
- No dependency on external proprietary LLM APIs for core intelligence.
- No unnecessary full-frame reprocessing.
- No hardcoded workflows as a substitute for learned intelligence.
- No uncontrolled self-modification or unrestricted system permissions.
- No benchmark manipulation or data leakage.
- No architectural complexity without measurable improvements.
- No claims of superiority without reproducible evidence.
