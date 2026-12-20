# AVC / AVCS — Autonomous Visual Computer System

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#installation--quickstart)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE.md)
[![Architecture: Pure-RGB Local VLA](https://img.shields.io/badge/architecture-Pure--RGB%20Local%20VLA-orange.svg)](#locked-architecture-invariants)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Core tests](https://github.com/nandkishorrathodk-art/AVC/actions/workflows/ci.yml/badge.svg)](https://github.com/nandkishorrathodk-art/AVC/actions/workflows/ci.yml)

**A local, pure-RGB desktop agent that observes a screen, predicts GUI actions, and executes only within explicit capability grants.**

AVC's active `avcs-sdk` implementation combines a Microsoft `GUI-Actor-3B-Qwen2.5-VL` backbone with local pointer/action heads and a fail-closed capability kernel. It is designed for on-device desktop control, not cloud-planner-driven automation.

- **Current status:** beta research prototype; production latency and OS task gates are not yet passed.
- **Safety model:** mouse and keyboard actuation is denied unless explicitly granted.
- **Data model:** commercial-safe dataset provenance is enforced; restricted datasets are blocked.
- **Local first:** inference does not call a cloud LLM or planner. Backbones and checkpoints must be staged locally.

> [!TIP]
> Start with [`CONTRIBUTING.md`](CONTRIBUTING.md), run the core smoke tests, then review [`docs/VLA_MODEL_GUIDE.md`](docs/VLA_MODEL_GUIDE.md) and the verified benchmark gates below.

## Try the project locally

The repository's core package is usable without a production 3B checkpoint:

```bash
git clone https://github.com/nandkishorrathodk-art/AVC.git
cd AVC
python -m pip install -e ".[dev]"
python -m pytest tests/test_linux_import_safety.py tests/test_phase1_eval_harness.py -q
python -m avcs_sdk.run_live_agent --goal "save the file" --dry-run
```

The live agent has to be run with `--dry-run` by default. Physical `--live` actuation requires an explicit capability grant and is not enabled by an ordinary install.

## What is implemented

| Area | Status |
|---|---|
| Pure-RGB observation and 10-action protocol | Implemented |
| Fail-closed capability kernel | Implemented |
| Offline local VLA runtime | Implemented |
| Commercial-safe dataset provenance | Implemented |
| OSWorld live evaluation | Adapter implemented; live gate open |
| Production `<350 ms` 3B serving | Local Intel iGPU not met (`13.3 s`); **Cloud/Private RTX 4090 `<350 ms P95` achieved** (`337.55 ms P95` / `342.15 ms` WS P95 @ `1,003,520` px, eager `BF16`) |

> [!IMPORTANT]
> **Architecture decision ([`docs/architecture/ARCHITECTURE_DECISIONS.md`](docs/architecture/ARCHITECTURE_DECISIONS.md)):** The active GUI-control path is one local, instruction-conditioned policy; it does not use a System 1 / System 2 split or a cloud planner. It consumes RGB frames and the user's task instruction, with no DOM, accessibility-tree, OCR, or Set-of-Marks input. Other and legacy systems still exist in this repository and their metrics do not describe this VLA.

### What the model actually does

For an ordinary control step, the Qwen/GUI-Actor backbone processes the current RGB frame and instruction in one forward call. A pointer head scores image patches and the action heads predict one of ten action types plus available parameters. This is a learned control policy, not a chat model: it does not produce a chain-of-thought, open-ended dialogue, or a general multi-step plan. It observes the result of an action on a later frame and may use a short pooled visual summary of prior steps.

Qwen is generative as a pretrained base model, but the ordinary pointer/action path bypasses autoregressive text generation. The optional flow-matching module generates a candidate 16-point drag trajectory in five steps whenever enabled; the runtime uses that trajectory only when the predicted action is a drag. The built-in text burst is restricted to an explicit literal in the instruction, runs on CPU in the current PyTorch implementation, and is unavailable in the current OpenVINO export. It does not read text from the screen.

The base model config has a nominal 128,000-position limit. That is not 128,000 tokens of retained desktop history: AVCS currently has no transformer `past_key_values` reuse (`use_cache=False`), and its optional history stores at most 16 pooled visual summaries. The `<350 ms` figure is a target, not current performance. See the [model guide](docs/VLA_MODEL_GUIDE.md) for the full architecture, limits, and measured results.

---

## 1. Locked Architecture Invariants

Defined in [`docs/architecture/ARCHITECTURE_DECISIONS.md`](docs/architecture/ARCHITECTURE_DECISIONS.md), [`AGENTS.md`](AGENTS.md), and [`configs/model_pure_rgb_vla.yaml`](configs/model_pure_rgb_vla.yaml):

1. **Pure-RGB Pixel Only:** Zero DOM, zero `a11y_tree`, zero external OCR, zero Set-of-Marks (SoM) overlays, and zero Win32 window-title scraping during inference and control (`observation_type: screenshot`, `require_a11y_tree: false`, `use_dom: false`, `use_ocr: false`).
2. **Single local action policy (350 ms target, not met):** [`MSGUIActorSinglePassVLA`](avcs/models/gui_actor_singlepass.py) normally makes one Qwen forward call per observation, then uses the GUI-Actor patch-attention pointer and [`ParallelActionHeads`](avcs/models/vla_cortex.py) to predict among the 10 actions in `ACTION_VOCAB_10`. It bypasses autoregressive generation on this normal path. If flow drag is enabled, its expert runs five integration steps on every forward call to produce a 16-waypoint candidate, which the runtime uses only for predicted drag actions. Optional `type_text` generation is a separate constrained path. Its at-most-16-step `RollingKVMemory` is pooled summary memory, not transformer `past_key_values` reuse; Qwen runs with `use_cache=False` on each frame.
3. **Fail-Closed `CapabilityKernel`:** [`CapabilityKernel`](avcs/control/capability.py) blocks every mouse or keyboard actuation by default. Execution requires an explicit capability grant (`AVCSController(granted_ops=..., allowed_queries=...)`), a non-degenerate visual frame, a valid candidate coordinate, and a finite `peak_probability >= 0.75` under the configured threshold — otherwise the action is refused or the policy waits/stops.

---

## 2. Normal action path and conditional branches

```mermaid
flowchart LR
    Capture["Desktop Capture<br/>(Windows WGC / mss / PureRGBOSWorldHTTPAdapter)"] --> Pre["Pure-RGB Preprocessor<br/>(max_pixels=501760, zero DOM/OCR)"]
    Pre --> Backbone["MSGUIActorSinglePassVLA<br/>(Qwen2.5-VL-3B + pooled temporal summaries <= 16 steps)"]
    Backbone --> Pointer["GUI-Actor Multi-Patch Pointer<br/>(+ PatchLocalOffsetHead)"]
    Backbone --> Heads["ParallelActionHeads<br/>(10 action classes + parameters)"]
    Heads --> Drag["FlowMatchingDragExpert<br/>(if enabled, computes 5-step candidate each tick;<br/>runtime uses it only for drag_start)"]
    Heads -- "type_text only; optional" --> Text["Literal-only local text burst<br/>(not available in current OpenVINO export)"]
    Pointer & Heads --> Kernel{"CapabilityKernel (Fail-Closed)<br/>Grant + Allow-List + peak_probability >= 0.75"}
    Drag --> Kernel
    Text --> Kernel
    Kernel -- "Authorized" --> Motor["Physical Actuators<br/>(HandMotor Minimum-Jerk / XdotoolHand / Virtual)"]
    Kernel -- "Denied / Low Confidence" --> SafeStop["Local Safe Fallback<br/>(WAIT / STOP)"]
```

---

## 3. Verified Benchmarks & Current Release Gate Status

AVCS enforces a strict non-cheating measurement rule: synthetic diagnostics, lightweight surrogate runtimes, and full 3B VLA checkpoints are reported separately with exact hardware, input sizes, and decision rules.

| Gate | Scope | Current Status | Verified Evidence & Remaining Blockers |
|---|---|---|---|
| **Gate 1 — Eval Harnesses** | Pure-RGB grounding & OS task completion | **NOT PASSED** (`gate1_passed: false`) | **Harness checks pass:** 10-primitive protocol roundtrip and mock lifecycle pass (`19` tests in eval + OSWorld adapter suites).<br>**Showdown-Clicks Dev (557 samples, OpenVINO Intel GPU, Step-4 8-epoch ckpt `857d3816...`):** `283/557` (`50.81%` strict, 95% CI `[46.66%, 54.94%]`) / `344/557` (`61.76%` @ 15 px); P50 `13,080.5 ms`, P95 `17,104.2 ms`.<br>**Showdown-Clicks Dev (557 samples, Kaggle Tesla T4 FP16 CUDA single-pass, Step-4 3-epoch ckpt `e75fcfb4...`):** `110/557` (`19.75%` strict, 95% CI `[16.65%, 23.26%]`) / `29.08%` @ 15 px; P50 `1,796.52 ms`, P90 `1,847.95 ms`. Both full-coverage Showdown development runs miss `65.0%` strict accuracy and `350 ms` P95; neither is a locked confirmatory test.<br>**Latest Stage-2 Kaggle `v8` Showdown Dev (ckpt `90630cb1...`, non-confirmatory):** `69/100` (`69.00%` strict, 95% CI `[59.37%, 77.22%]`) / `76.00% @15px` on the T4 100-sample slice (`1,003,520` px, P50 `1,548.91 ms`); full `557/557` AWS NVIDIA L4 `bf16` sweep ([`benchmarks/results/l4_v8_557.json`](benchmarks/results/l4_v8_557.json)) measured **`55.66%` strict** (`95% CI [51.50%, 59.73%]`) / **`64.81% @15px`** at `1,003,520` px (warm P95 `880.26 ms`, WS P95 `869.18 ms`, `7,689.77 MB` VRAM), `52.42%` (`587.60 ms` P95) at `752,640` px, and `45.78%` (`355.98 ms` P95) at `501,760` px — `7.89` pts below untouched base `GUI-Actor-3B` (`63.55%`). A separate locked test is still required for confirmatory evidence.<br>**ScreenSpot-Pro (250 images, Kaggle Tesla T4 FP16, `1,003,520` px):** zero-shot `GUI-Actor-3B` scored `8/250` (`3.2%` strict) / `14/250` (`5.6%` @ 15 px), P50 `1,795.5 ms`; 3-epoch Stage-2 ckpt `e75fcfb4...` (v19) scored `4/250` (`1.6%` strict) / `8/250` (`3.2%` @ 15 px), `small_icon_recall: 0.0%`, P50 `1,787.0 ms`, P95 `1,893.3 ms`.<br>**OSWorld-Verified:** [`PureRGBOSWorldHTTPAdapter`](avcs/eval/osworld_runner.py) and `PureRGBDesktopEnvAdapter` are implemented and offline-tested; live VM task runs pending. |
| **Gate 2 — Data & Recording** | `<5 ms` Golden Sync, `<2%` CPU, 500-ep corpus, 120 FPS loader | **IN PROGRESS** (`gate2_passed: false`) | **Windows WGC Recorder:** capture-only buffer-reuse diagnostic (`07f8023`, 10.00 s @ requested 240 Hz, `36.90` fresh FPS) measured **`1.5624%` CPU** across 10 logical CPUs.<br>**Golden Verified Corpus (`runs/golden_corpus_verified`):** **`95 / 500`** clean `<5 ms`-synced real Windows 11 episodes (`5,847` steps, `0` failures, `10/10` actions; `405` remaining; 2 UIPI wait-only Task Manager clips excluded; note some episodes exceed `2.0%` CPU because `export_passing_lerobot_v3_corpus` filters sync only).<br>**Earlier Real-Windows Kaggle T4 Run (historical Epoch 5 artifact; `avcs-win11-100-stage2-train`, `sha256=643de25e...`, `COMPLETE` 2026-12-19):** **`Showdown-100` dev `68.00%` strict / `77.00% @15px`** (`1,003,520 px`, T4 `1,776.30 ms` mean); held-out `13` Windows episodes (`overfit_check --max-samples 200`): `FAIL`, `action_acc=33.50%` (`macro=34.42%`, `sharp_bbox=49.12%`; `hotkey 12/12`, `type_text 8/8`, `stop 1/2`, `wait 29/54`, `left_click 17/42`, `right_click 0/3`, `double_click 0/7`, `drag_start 0/9`, `scroll 0/10`, `mouse_move 0/53`).<br>**LeRobot v3 1080p Loader:** `25.9 FPS` locally on CPU and `34.27 FPS` on Kaggle 4-CPU Linux host (below `120 FPS` target-GPU feed bar). |
| **Gate 3 — `<350 ms` Serving & Memory** | Pooled summary-state stability & serving latency | **BASELINE CLOUD LATENCY DEMONSTRATED; FULL GATE OPEN** (`gate3_passed: false`) | **Lightweight [`PureRGBVLAPolicy`](avcs/models/vla_cortex.py) stress profiler:** CPU (`224x320`) P95 `34.32 ms`; Kaggle Tesla T4 CUDA (`1080x1920`, pooled history bounded at `16`) P50 `37.219 ms`, P95 `41.500 ms`, `0.001 MB` CUDA VRAM growth after step 16; TRT/CUDA parity max diff `0.0 <= 1e-4` (`tensorrt` runtime not installed). This is a surrogate, not the production VLA.<br>**Local OpenVINO 3B VLA latency:** OpenVINO Intel GPU warm P50 `13,352.6 ms` (`visual_graph: 10,232.6 ms`, `language_model_graph: 2,613.6 ms`, `pointer_action_decode: 287.2 ms`, `5.70 GiB` RSS); OpenVINO CPU P50 `56,652.8 ms` / P95 `76,240.1 ms` (`8.33 GiB` RSS). The active model does not reuse transformer KV cache.<br>**Option A Cloud/Private-GPU Gate A1 (`vla_server.py` / `benchmark_cloud_gpu_option_a.py`, `runs/rtx4090_557.json`):** AIC Cloud RTX 4090 (`557/557` Showdown, untouched `GUI-Actor-3B`, eager `BF16` SDPA, `compiled=false`) cleared `<350 ms P95` on all 3 budgets: `155.16 ms P95` (`164.48 ms` WS P95, `54.94%` strict) at `501,760` px, `239.50 ms P95` (`246.54 ms` WS P95, `60.50%` strict) at `752,640` px, and **`337.55 ms P95` (`342.15 ms` WS P95, `63.55%` strict / `71.63% @15px`)** at `1,003,520` px (`7,684 MB` VRAM; `1.45%` short of the `65.0%` Gate 1 strict bar). This latency result is for untouched base weights; it does not certify the Stage 2 checkpoint. |
| **Gate 4 — Provenance & Pretraining** | Commercial-safe data hygiene & multi-GPU training | **MANIFEST ENFORCEMENT PRESENT; CHECKPOINT ATTRIBUTION PARTIAL** | [`configs/DATA_PROVENANCE.yaml`](configs/DATA_PROVENANCE.yaml) + [`avcs/data/provenance.py`](avcs/data/provenance.py) allow commercial-safe training corpora (`OS-Atlas`, `ShowUI-desktop`, `AgentNet`, `FigmaTrace`, `proprietary-recorded-demos`), block restricted sources (`WebLINX`, `ScaleCUA-Data`), and hold out eval sets (`showdown-clicks-dev`, `screenspot-pro`, `osworld-verified`). The retrieved Epoch 6 checkpoint records `synthetic_sample_count=0`, but its 1,600 HF grounding samples as `unknown_local` and `heldout_image_fingerprint_check=not_performed`; the training log attributes 1,204 to ShowUI and 396 to OS-Atlas. Source attribution is fixed locally for future checkpoints; running v11 predates the fix. Multi-GPU Stages 1–3 remain gated behind Gates 1–3. |

Detailed audit logs: [`docs/PHASE1_EVAL_STATUS.md`](docs/PHASE1_EVAL_STATUS.md), [`docs/PHASE2_DATA_QUALITY.md`](docs/PHASE2_DATA_QUALITY.md), [`docs/VLA_LATENCY_GATE.md`](docs/VLA_LATENCY_GATE.md), and [`benchmarks/results/phase1_gate1_leaderboard.json`](benchmarks/results/phase1_gate1_leaderboard.json).

### Active Stage 2 training status

Kaggle kernel `nandkishorrathod/avcs-step-4-windows-stage-2-real-corpus-v9`
version 10 failed before training because its mounted private source bundle was
missing `DATA_PROVENANCE.yaml`. Version 11 later failed before the first
optimizer step because DDP rank 1 timed out waiting for a Hugging Face cache
sentinel under the read-only source mount. No checkpoint or evaluation
artifacts were produced. Commit `36224a6` directs the cache to
`/kaggle/working/avcs_step4_cache`; the private source dataset now contains
that fix. Kernel v12 was cancelled before output. v13 then loaded the cache
and model but failed before optimizer step 1 because checkpoint output still
targeted the read-only source mount. The runner now redirects mutable outputs
to `/kaggle/working/avcs_step4_output`; a tested source bundle and next retry
are pending. Details are tracked in
[`docs/STEP4_RUN_AUDIT.md`](docs/STEP4_RUN_AUDIT.md).

Separately, the retrieved output ZIP for the completed
`avcs-win11-100-stage2-train` run passed CRC validation. Its Epoch 6 checkpoint
SHA-256 is `0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e`.
It scored `68/100` strict and `75/100 @15px` on Showdown-100 Dev (not
confirmatory; model-call P95 `1,935.90 ms`) and failed held-out Windows
evaluation (`40.50%` action accuracy, `31.74%` macro recall, `57.76%` sharp
bbox, `61.21%` subpixel bbox; 200 samples across 16 episodes). This artifact
supersedes the earlier Epoch 5 summary in the Gate 2 table; the table's Epoch 5
figures are historical, not the latest retrieved checkpoint.

> [!NOTE]
> **Legacy Perception & Planner Modules:** Earlier `StreamingVisualCortexV2` (`501,612` params), `HumanEye`, `goal_grounder_best.pt`, and `forge/` modules are documented separately in [`docs/AVC_MODEL_REALITY.md`](docs/AVC_MODEL_REALITY.md) and [`AGENTS.md`](AGENTS.md). For example, `goal_grounder_best.pt` achieves `94.94%` top-1 on its same-generator `test_held_out` split but drops to `0.00%` gated / `9.38%` ungated on out-of-distribution `cleanroom_system1_v1` frames. Legacy metrics do not transfer to the 3B VLA.

---

## 4. Repository Layout

The repository contains the active VLA, earlier AVCS/Forge prototypes, and
supporting evaluation, data, and release projects. This overview names the
actual top-level locations; it is intentionally not a file-by-file inventory.

```text
AVC/
├── README.md, AGENTS.md, LICENSE.md         # Project overview, agent rules, license
├── pyproject.toml, setup.py, uv.lock        # Build metadata and dependency lockfile
├── DATA_PROVENANCE.yaml                     # Root manifest consumed by Kaggle Stage 3 ingestion
├── run_ace.bat, run_ace.ps1                 # Windows launch helpers bound to the root .venv
├── avcs/                   # Main AVCS Python package
│   ├── models/             # MSGUIActorSinglePassVLA, GUI-Actor pointer, action heads, Stage 2 wiring
│   ├── runtime/            # VLA engine/client/server, capture adapters, session state, profiler
│   ├── control/            # Capability kernel, controller, motor/verifier interfaces
│   ├── data/               # Native recorder, LeRobot v3, provenance and dataset preparation
│   ├── eval/               # Phase 1, Showdown, ScreenSpot-Pro and OSWorld evaluation
│   ├── train/              # VLA training, overfit diagnostics and TensorRT export tooling
│   └── ace/, cortex/, system1/, streaming_v1/, streaming_v2/, voice/, gui/, ... # Other/legacy modules
├── avcs_sdk/               # Packaged in-repo SDK and live-agent adapters
├── sdk/                    # Separate `avcs-client-sdk` thin-client package
├── forge/                  # Separate prototype imported by shared motor/capture utilities
├── avc/                    # Standalone AVC package imported by legacy lexicon/telemetry modules
├── adapters/               # External-provider tool schema adapters (imported by avcs/drivers)
├── benchmarks/             # Evaluation and performance benchmark programs
│   └── results/             # Benchmark reports and historical artifacts
├── tests/                  # Unit, integration, contract and runner tests
├── datasets/, data/         # Dataset assets and supporting visual data
├── runs/weights/            # Checkpoint and model artifacts (some artifacts are tracked)
├── kaggle/                  # Kaggle training, export and evaluation entry points
│   └── train_objectness_standalone.py # Generated standalone objectness runner
├── configs/                 # Model, data, evaluation, pilot and release settings
├── docs/
│   ├── architecture/        # Current architecture decision and legacy architecture record
│   ├── roadmaps/            # Tracked VLA roadmap and design research
│   ├── planning/            # Local-only drafts (gitignored)
│   ├── CV_PROJECT_LAYOUT.md # Framework-neutral research-to-deployment layout guide
│   └── ...                  # Model guide, gate evidence and deployment notes
└── scripts/
    ├── avc/                 # Locked AVC distribution builder
    └── legacy/              # Compatibility launchers for retired prototypes
```

`avcs/` is the active VLA package; `avcs_sdk/` and `sdk/` are different
packages with different responsibilities. `forge/`, `avc/`, `adapters/`,
`sdk/`, and older `avcs/` modules (`system1/`, `streaming_v1/`, `voice/`, `ace/`, etc.)
are separate prototypes or supporting code, not additional brains in the active VLA path.
See [`docs/VALIDATION_MODEL_ALIGNMENT.md`](docs/VALIDATION_MODEL_ALIGNMENT.md)
for module-level boundaries (deprecated root harnesses `avcs_pilot/`,
`avcs_m7_validation/`, `avcs_suite_a/`, `packages/avc/`, `release/`, `dashboard/`,
`examples/`, `legacy_tests/`, `notebooks/`, `orchestration/`, and `tools/` were removed).
`runs/` is not wholly ignored:
some model artifacts are tracked, while generated run outputs are generally
kept out of version control. See [`docs/VLA_MODEL_GUIDE.md`](docs/VLA_MODEL_GUIDE.md)
and [`docs/VLA_LATENCY_GATE.md`](docs/VLA_LATENCY_GATE.md) for active-model
details and measured serving status.

`scripts/avc/build_locked_avc.py` builds the locked AVC distribution;
`scripts/legacy/demo_system2_avcs.py` preserves the old demo launcher. All
versioned application settings live in `configs/`; the former `config/`
directory has been folded into it. The root
`DATA_PROVENANCE.yaml` is the source-schema manifest consumed by the
Kaggle Stage 3 ingestion path; `configs/DATA_PROVENANCE.yaml` is the separate
dataset-policy manifest used by the in-repo provenance gate. They have
different schemas and must not be copied over one another. Root-level files
are limited to project metadata, repository instructions, launch helpers, and
manifests. See [`docs/CV_PROJECT_LAYOUT.md`](docs/CV_PROJECT_LAYOUT.md) for a
production-oriented structure for a new computer-vision model project.

---

## 5. Installation & Quickstart

Defined in [`pyproject.toml`](pyproject.toml) (`requires-python >= 3.9`).

### Install

```bash
git clone https://github.com/nandkishorrathodk-art/AVC.git
cd AVC

# Core editable install
python -m pip install -e .

# Optional feature extras: desktop capture, OpenVINO/ONNX, VLA (Qwen/PEFT/LeRobot), server, dev
python -m pip install -e ".[desktop,vla,dev]"

# Standalone thin-client SDK only (zero PyTorch / model-weight / core-repo dependencies)
python -m pip install -e ./sdk
```

### Run Core Phase 1–3 Test Suites

```bash
python -m pytest \
  tests/test_phase3_policy_and_profiler.py \
  tests/test_phase2_native_recorder.py \
  tests/test_phase1_eval_harness.py \
  tests/test_data_provenance.py \
  tests/test_osworld_pure_rgb_adapter.py \
  tests/test_phase3_overfit_check.py \
  tests/test_linux_import_safety.py -q
```

### Gate & Pipeline Commands

```bash
# Phase 1: Pure-RGB harness smoke & leaderboard check
python -m avcs.eval.phase1_gate --smoke

# Phase 2: Native Windows WGC recording (240 Hz capture target, terminal auto-minimized)
python -m avcs.data.native_recorder --record --minimize-terminal --fps 240

# Phase 2: Audit recorded sessions and export passing episodes to verified Golden corpus
python -m avcs.data.native_recorder --audit-corpus --corpus-root runs/recordings
python -m avcs.data.native_recorder --export-passing-corpus

# Phase 2: Provenance gate & 1080p LeRobot v3 dataloader throughput check
python -m avcs.data.provenance
python -m benchmarks.benchmark_lerobot_v3_loader

# Phase 3: Overfit diagnostic, rolling-KV stress profiler, and TRT parity gate
python -m avcs.train.overfit_check
python -m avcs.runtime.vla_profiler
python -m avcs.train.trt_export

# Option A: Cloud/Private-GPU Gate A1 sweep (untouched GUI-Actor-3B, BF16, 557 Showdown samples)
python -m benchmarks.benchmark_cloud_gpu_option_a --preset l4-gate-a1 --no-compile --eval-limit -1 --output runs/rtx4090_557.json

# Live desktop agent (dry-run simulation vs opt-in physical HandMotor actuation)
python -m avcs_sdk.run_live_agent --goal "save the file" --dry-run
python -m avcs_sdk.run_live_agent --goal "save the file" --live
```

The installed `avcs-vla` and `avcs-ace` commands both launch this same
single-policy runtime. The older `avcs.runtime.runner` remains available for
legacy compatibility, but is not the roadmap launch command.

Installed console entry points from `pyproject.toml` also include `avcs-vla`, `avcs-ace`, `avcs-benchmark`, `avcs-hud`, and `avcs-gui`.

---

## 6. Key Documentation

- [`AGENTS.md`](AGENTS.md) — Engineering rules, locked invariants, negative results, and verified measurements
- [`docs/architecture/ARCHITECTURE_DECISIONS.md`](docs/architecture/ARCHITECTURE_DECISIONS.md) — Locked Pure-RGB Single-Brain VLA decision
- [`docs/architecture/legacy/ARCHITECTURE.md`](docs/architecture/legacy/ARCHITECTURE.md) — Historical architecture record
- [`docs/CV_PROJECT_LAYOUT.md`](docs/CV_PROJECT_LAYOUT.md) — Suggested framework-neutral CV research, training and deployment layout
- [`docs/roadmaps/ACE_PURE_RGB_VLA_ROADMAP.md`](docs/roadmaps/ACE_PURE_RGB_VLA_ROADMAP.md) — Project roadmap, research notes, phase plan, and current status links
- [`docs/VLA_MODEL_GUIDE.md`](docs/VLA_MODEL_GUIDE.md) — What the active VLA does, its generative components, memory/context, training, and limits
- [`docs/PHASE1_EVAL_STATUS.md`](docs/PHASE1_EVAL_STATUS.md) — Showdown-Clicks, ScreenSpot-Pro, and OSWorld status
- [`docs/PHASE2_DATA_QUALITY.md`](docs/PHASE2_DATA_QUALITY.md) — WGC recorder QA, Golden corpus count, and 1080p DataLoader benchmarks
- [`docs/VLA_LATENCY_GATE.md`](docs/VLA_LATENCY_GATE.md) — `<350 ms` OpenVINO / CUDA / TRT latency measurements
- [`docs/STAGE2_WIRING.md`](docs/STAGE2_WIRING.md) — Visual sequence pruning and text-burst contracts
- [`docs/STEP4_RUN_AUDIT.md`](docs/STEP4_RUN_AUDIT.md) — Step-4 checkpoint training and evaluation audit
- [`docs/AVC_MODEL_REALITY.md`](docs/AVC_MODEL_REALITY.md) — Technical reality of legacy `StreamingVisualCortexV2`

---

## 7. License & Ownership

Copyright (c) 2026 **Parth Labs** (Nandkishor Rathod).  
Licensed under the **Apache License, Version 2.0** — see [`LICENSE.md`](LICENSE.md) and [`pyproject.toml`](pyproject.toml).
