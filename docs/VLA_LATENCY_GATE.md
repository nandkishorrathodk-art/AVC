# VLA latency acceptance gate

For model architecture, ordinary versus conditional generation, and memory
semantics, see [`VLA_MODEL_GUIDE.md`](VLA_MODEL_GUIDE.md). This document is the
source for latency measurements and their exact scope.

Latency is a first-class roadmap requirement alongside task accuracy. A model
that clicks correctly but reacts too slowly does not pass the real-time desktop
agent gate.

## Target

- End-to-end policy loop: **P95 below 350 ms** for a captured RGB frame through
  model inference and action decision, excluding physical UI settling time.
- Report warm steady-state P50 and P95, plus cold-start/compile latency
  separately. Include device, precision, input resolution/pixel budget, action
  path, batch size, and whether timing includes capture, preprocessing, decoding,
  and safety checks.
- Pair every latency result with action accuracy and pointer hit rate on the
  same checkpoint and evaluation slice. A speed optimization passes only if it
  preserves the declared accuracy floor.
- Keep peak process RSS and minimum available system RAM in the report.

## Current measured evidence

The packaged continuous client can save a local JSON record with
`--stream-report <output.json>`. It records run duration, capture source,
requested rates, stale and skipped counts, decoded-result frame age, and
capture-to-motor-completion timing where available. The frame-age percentile
is sampled before local authorization. Record independently verified task
completion alongside the JSON. A reported STOP marks a model proposal.

An authenticated localhost replay completed 12 virtual clicks and a terminal
STOP in each of four trials. At 1280×800, with 30 requested captures/s,
8 requested sends/s, 150 ms simulated inference and 40 ms simulated motor time,
task duration was 4.25 s with independent frame processing and 2.86–2.88 s
with action synchronization. Inference calls started fell from 25–26 to 13
per task. Capture-to-virtual-click P95 ranged from 339–354 ms and 227–240 ms
respectively. This synthetic benchmark uses neither a checkpoint nor Windows
actuation. See `runs/stream_actions.json` for all four trials.

On the Windows client, the MSS worker captured 1920×1200 in 68.5 ms P50
and 93.7 ms P95 with NumPy channel conversion, compared with 54.5 ms P50
and 77.2 ms P95 with OpenCV's BGRA-to-RGB conversion (21 alternating samples
per arm after warmup). Both conversions produced identical pixels for the
same inputs. This is capture-only timing. See `runs/stream_capture_windows.json`.

The OpenVINO forward path now has opt-in per-stage instrumentation. Enable it
with `FastVLAInferenceEngine.from_checkpoint(...,
collect_stage_timings=True)`; the action result contains `stage_timings_ms` for
RGB normalization, preprocessing, embedding input transfer/graph/output,
visual input construction/transfer/graph/output scatter, LM input construction,
LM input transfer/graph/output transfer, pointer/action decode, and full model
forward. It is disabled by default so normal inference
does not collect stage timestamps. The engine adds `engine_postprocess_ms` as
the nonnegative remainder between total `latency_ms` and model-forward timing.
The Showdown report records each sample's timing, visual-token count, pixel
budget, and compiled devices. This is instrumentation only; it does not change
inference policy or imply a latency improvement. Pair the stage report with
end-to-end `latency_ms`, device, and accuracy for the same samples.

The Showdown evaluator exposes the same opt-in path for a repeatable local
slice, for example:

```powershell
python benchmarks/eval_qwen_showdown.py `
  --csv-path data/showdown-clicks-dev/data.csv `
  --cache-dir data/showdown-clicks-dev `
  --checkpoint runs/step4_results_latest/extracted/runs/checkpoints_step4_windows/gui_actor_step6_2_best.pt `
  --openvino-dir runs/ov_export_output --ov-device GPU `
  --collect-stage-timings --limit 10 `
  --output runs/showdown_stage_timing_10.json
```

The Kaggle Showdown evaluator's `latency_telemetry` is explicitly scoped to
the model inference call after image fetch/decode/resize. It now reports P50,
P90, and P95 for that scope and includes a deterministic percentile-bootstrap
95% interval for each binary pointer-hit strategy. These are useful diagnostics
but cannot certify the roadmap's captured-frame-to-action P95 gate; use the
full-loop measurements below for that acceptance criterion.

Use a dedicated run with no other model/test workload when publishing latency;
the current full accuracy run overlapped with CPU-side checks and its observed
latency is consequently provisional.

These measurements are not directly interchangeable because they use different
checkpoints, input budgets, and benchmark slices:

- OpenVINO export, 10 distinct warm real frames on the laptop Intel GPU:
  P50 **13,333 ms**, P95 **15,500 ms**, peak RSS **5.48 GiB**. The same audit
  used max_pixels=501,760, had a 17,869 ms cold first action, and left only
  1.10 GiB available RAM on the 15.54 GiB laptop. It evaluated 20 Showdown
  frames at the same 1280x800 resolution: hit **50%**, within 15 px **70%**,
  inference P50 **12,657 ms**; mean peak probability was 0.792 and exceeded
  0.75 on 13/20 frames. Thirty recorded Windows demo frames scored **0/30 exact
  point hits** and **1/30 within 15 px** despite mean peak probability 0.851
  (0.75 or higher on 21/30); that replay is diagnostic, not held-out
  generalization. These numbers came from the older
  `gui_actor_step6_2_best.pt` checkpoint (SHA-256 recorded in
  `runs/ov_export_output/warm_gpu_real_frame_audit.json`), before sequential
  class-weight and mouse-move-cap training. See
  `runs/ov_export_output/warm_gpu_real_frame_audit.md` for protocol and
  limitations.
- A separate reduced visual-token budget comparison reported P50
  **2,457 ms** and P95 **2,677 ms** at its 112-token setting. This is the best
  reported laptop setting in that comparison, but remains about 7x above the
  350 ms P95 target; its reduced budget must be stated when quoting it. See
  `runs/ov_export_output/pointer_pixel_budget_comparison.json`.
- Step 4 Showdown report: P50 **1,776 ms**, P90 **1,832 ms** for 100 samples.
  This is another checkpoint/evaluation path and does not establish laptop
  end-to-end real-time performance. See `docs/STEP4_RUN_AUDIT.md`.
- Full checkpoint-backed Showdown evaluation (557 samples, Step 4 8-epoch
  checkpoint SHA-256 `857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66`):
  **50.81% strict (283/557)**, **61.76% within 15 px (344/557)**, latency P50
  **13,080.5 ms**, P95 **17,104.2 ms**, mean **17,404.3 ms**, P99 **31,363.8 ms**.
  The report identifies `engine_device=cpu` (the PyTorch host), while all three
  OpenVINO graphs report `compiled_devices=GPU`; the graph timing probe confirms
  the very slow graph calls dominate latency. Report:
  `runs/phase1_showdown_step4_checkpoint_557_20261203.json`.
- Ten-sample stage timing and process-tree RSS audit on the same checkpoint and
  OpenVINO bundle (first sample excluded as the warm-up; 9 steady-state
  samples): end-to-end P50 **13,352.6 ms** on the full 10-sample report; warm
  model-forward P50 **13,322.3 ms**. Per-stage warm P50: RGB normalization
  **2.1 ms**, preprocessing **50.3 ms**, embedding graph **8.2 ms**, visual input
  build/transfer **39.4 ms**, visual graph **10,232.6 ms**, LM graph **2,613.6
  ms**, pointer/action decode **287.2 ms**, engine postprocess **7.3 ms**.
  Median visual-token count was **640** at `max_pixels=501,760`. Peak process
  tree RSS was **5.70 GiB**. Minimum available system RAM was not sampled, so
  this is process RSS only, not a peak-system-memory measurement. The 10-sample slice scored
  70% strict / 80% within 15 px, too small to replace the 557-sample accuracy
  result. Reports: `runs/phase1_showdown_stage_timing_10_20261203.json` and
  `runs/phase1_showdown_step4_checkpoint_557_20261203.json`.
- CPU comparison on the **same ten examples**, checkpoint, pixel budget, and
  OpenVINO IR (CPU compiled all three graphs to CPU): accuracy stayed 7/10
  strict / 8/10 within 15 px. End-to-end P50/P95/mean were **56,652.8 /
  76,240.1 / 58,558.6 ms**; warm model-forward P50 was **56,433.1 ms**. CPU
  visual graph P50 was **39,862.2 ms**, language graph **16,249.7 ms**, and
  pointer/action decode **251.3 ms**. Peak process-tree RSS was **8.33 GiB**.
  Relative to the GPU run's 10-sample P50 13,352.6 ms / P95 14,709.7 ms / peak
  RSS 5.70 GiB, the CPU run was **4.24x slower at P50**, **5.18x slower at P95**,
  and used **2.63 GiB more process RSS**. The 10-sample accuracy remains a
  small diagnostic, not the full-set score. CPU report:
  `runs/phase1_showdown_stage_timing_cpu_10_20261203.json`.

These timings miss the roadmap's P95 <350 ms target by roughly 49x. The visual
encoder dominates at about 10.2 s/frame, followed by the language graph at
about 2.6 s. Token pruning remains disabled and the available checkpoint's
accuracy is not sufficient for autonomous actuation. Do not present the 10-frame
accuracy or speed as a Gate 1 pass.

The local OpenVINO ZIP was revalidated on 2026-12-02: 3,241,517,004 bytes,
12 archive entries, `ZipFile.testzip()` returned no CRC failure, and all 11
file members byte-matched the extracted bundle by SHA-256. ZIP SHA-256:
`5af107b63fe9f2fc051b051edf46039839631eb53b4a5585191436c5d0784395`.
This verifies the export artifact only; it does not make the older checkpoint
safe for actuation or close the accuracy/latency gates.

## Comparing against another agent

A claim that this model matches ACE latency requires a like-for-like run:
same machine and accelerator, task/input resolution, warm-up policy, timing
boundaries, batch size, and percentile. Record both systems' P50/P95 and task
accuracy. No comparable ACE timing result is currently recorded here, so no
latency-parity claim is supported.

## Phase 3 profiler & TensorRT/FP8 parity tooling (2026-12-03)

- **100-step stateful rolling-KV profiler (`avcs/runtime/vla_profiler.py`):**
  Verified bounded `RollingMemoryState.step_summaries` (`max_observed_history_len=16`
  for `max_history_steps=16`) and measured `PureRGBVLAPolicy` (`224x320`, CPU)
  at `cold_start_ms=69.657`, `warm_p50_ms=23.178`, `warm_p95_ms=34.32`,
  `rss_growth_after_step16_mb=0.016` (`benchmarks/results/phase3_vla_100step_profile.json`).
  Note: this profiles the lightweight `PureRGBVLAPolicy` architecture on synthetic
  tensors, not the 3B OpenVINO Qwen2.5-VL checkpoint.

  Architecture clarification: `RollingKVMemory` is a historical class name for
  a bounded pooled-summary module, not transformer KV-cache reuse. Each Qwen
  frame still runs with `use_cache=False`; the module averages retained visual
  summaries before fusing them with the current query, and the temporal pointer
  residual also averages its recent summary vectors. Prior action is embedded
  separately by `prev_action_embed`; `RollingMemoryState.action_history` is
  currently unused. The profiler validates bounded summary-state overhead only,
  not cached transformer attention or <350 ms 3B inference.
- **TensorRT-LLM / FP8 / CUDA Graph gate (`avcs/train/trt_export.py`):**
  Enforces `fp8/fp16` backbone + `bf16/fp16` pointer-head precision policy and
  static `CUDAGraphRunner` parity (`max_coord_diff=0.0 <= 1e-4` in
  `benchmarks/results/phase3_trt_plan_validation.json`); live TRT compilation fails
  closed locally while CUDA/TensorRT are absent.
- **Real Golden-shard `overfit_check.py` smoke (`task-7879`):** Verified end-to-end
  loading and optimization (`30` dry-run steps on `runs/golden_corpus_verified`,
  loss `45.19->28.47`, `gate3_passed=false`). Full `>=98%` overfit and `<350 ms`
  serving remain blocked on CUDA/H100 + 10–20 Golden episodes.

### Gate 3 session-state eviction safety

Per-session inference locks prevent same-session calls from racing, but active
session state must also be protected from the bounded LRU store. Eviction now
selects only sessions with no active or waiting calls. If all retained sessions
are pinned, a new session request fails explicitly and can be retried after an
inference finishes; temporal state is not evicted underneath in-flight work.
This preserves state continuity and makes no inference-latency claim. Regression
coverage is in `tests/test_vla_engine_sub350ms.py`.

### OpenVINO GPU latency-hint diagnostic (2026-12-05)

On the local Intel GPU, an explicit OpenVINO `PERFORMANCE_HINT=LATENCY` and
`NUM_STREAMS=1` compile was compared with the default compile policy on the same
first 10 labeled Showdown frames, current 3-epoch Stage 2 checkpoint
(`e75fcfb46cc62f109d4a0eb4bab51ac9c16c10792fea97d7c642f0dc09576d50`),
`max_pixels=501760` (640 visual tokens), and the existing FP16-visual / INT4-LM
bundle. All three graphs compiled to `GPU` in both runs.

- Default policy, same 10 frames: P50 **12,441.1 ms**, bbox **1/10**, within
  15 px **1/10**.
- Explicit latency hint, same 10 frames: P50 **12,527.3 ms**, P95 **13,851.0
  ms**, bbox **1/10**, within 15 px **1/10**.
- Explicit-hint warm stage P50: visual graph **9,059.6 ms**, language graph
  **2,580.2 ms**, pointer/action decode **638.6 ms**. Peak RSS was not captured
  in this diagnostic.

The explicit hint did not improve this small slice, so it is not enabled as a
runtime default. This diagnostic does not change the production latency gate or
establish a speed/accuracy pass. Report:
`runs/ov_export_output/gpu_latency_hint_diagnostic.json`.

## Option A Cloud GPU Gate A1 Benchmarks (2026-12-17)

Following the Option A private-GPU serving pivot (hosting the 3B policy via
`avcs/runtime/vla_server.py` rather than consumer-laptop OpenVINO inference),
`benchmarks/bench_cloud_gpu_option_a.py` evaluates untouched
`microsoft/GUI-Actor-3B-Qwen2.5-VL` (`--preset l4-gate-a1`: `bf16`, pixel
budgets `501,760`, `752,640`, and `1,003,520`, strict accuracy floor `65.0%`,
warm steady-state target `<350 ms` P95):

- **Kaggle Tesla T4 (`sm_75`, FP16, `flash_attn=False`):**
  - Untouched base model (`showdown-clicks-dev`, 100-sample slice): **`61.0%`
    strict / `72.0% @15px`** at `501,760 px` (**`799 ms` P50**), and **`73.0%`
    strict / `80.0% @15px`** at `1,003,520 px` (**`1,673 ms` P50**).
  - Pixel-budget reduction sweep (`50`-sample slice): shrinking inputs to
    `105,840–214,032 px` reduced T4 latency to **`211.95–350.88 ms` P50** but
    collapsed strict accuracy from **`24.0%` to `6.0%`**; `501,760 px` took
    **`830.54 ms` P50 / `840.09 ms` P95**.
- **AIC Cloud RTX 4090 Full Confirmatory `557`-Sample Gate A1 Sweep
  (`2026-12-17`, commit `ce03de5`, `runs/rtx4090_557.json`):**
  Evaluated untouched `microsoft/GUI-Actor-3B-Qwen2.5-VL` (`--preset l4-gate-a1 --no-compile --eval-limit -1`:
  `24,109.7 MB` VRAM, `32` CPU, `torch==2.2.1`, `flash_attn_installed=false`,
  eager `BF16` SDPA fallback, `0`-generate single-pass, full `557/557`
  Showdown-Clicks Dev samples per pixel budget, primary metric
  `subpixel_argmax`):
  - `501,760 px` (`~640` tokens): cold start `434.24 ms`, warm **`P50 154.68 ms` / `P95 155.16 ms`** (mean `154.94 ms`), WebSocket `/ws/act` **`P50 162.26 ms` / `P95 164.48 ms`** (`18.36 KB` payload), peak VRAM `7,549.89 MB`, **`54.94%` strict** (`95% CI [50.79%, 59.02%]`, `65.71% @15px`). Passes `<350 ms` P95; misses `65.0%` strict floor.
  - `752,640 px` (`~960` tokens): cold start `288.36 ms`, warm **`P50 239.06 ms` / `P95 239.50 ms`** (mean `239.12 ms`), WebSocket `/ws/act` **`P50 243.19 ms` / `P95 246.54 ms`** (`18.36 KB` payload), peak VRAM `7,618.11 MB`, **`60.50%` strict** (`95% CI [56.38%, 64.48%]`, `68.40% @15px`). Passes `<350 ms` P95; misses `65.0%` strict floor.
  - `1,003,520 px` (`~1,280` tokens): cold start `393.90 ms`, warm **`P50 337.20 ms` / `P95 337.55 ms`** (mean `337.15 ms`), WebSocket `/ws/act` **`P50 341.62 ms` / `P95 342.15 ms`** (`18.36 KB` payload), peak VRAM `7,683.81 MB`, **`63.55%` strict** (`95% CI [59.48%, 67.45%]`, `71.63% @15px`). Passes `<350 ms` P95 (`under_p95_budget: true` across all 3 budgets and even over WebSocket `/ws/act`!), and sits `1.45` percentage points shy of the predeclared `65.0%` strict accuracy bar (`passes_option_a_gate: false`).
  - **Gate A1 takeaway:** On an RTX 4090-class GPU, `<350 ms P95` serving at full `1,003,520 px` (`1,280` tokens) and over authenticated WebSocket (`342.15 ms` P95) is **physically achieved in eager `BF16` SDPA** without `flash-attn`, `torch.compile`, or FP8 quantization (`18.36 KB` JPEG frame transport). Because untouched zero-shot `GUI-Actor-3B` scored `63.55%` (`1.45%` under `65.0%`) on `showdown-clicks-dev` (a macOS dev split), formal `any_full_option_a_pass` remained `false`.
  - *(Note on earlier `50`-sample stdout diagnostic: the small `50`-sample slice had shown `68%`/`74%`/`80%` due to small-sample variance, and its `compile=True` second pass hit PyTorch `2.2.1` + `transformers==4.51.3` `torch.compiler.is_compiling()` Dynamo error—fixed in `ce03de5` via automatic eager fallback + `--no-compile` + per-row JSON flush.)*

## Kaggle T4 A/B Sweep: `max_pixels` Smart-Resize, FP16 Guards & Static Prefix KV Cache (2026-12-24)

Verified on untouched `microsoft/GUI-Actor-3B-Qwen2.5-VL` (`Tesla T4`, `FP16`, `SDPA`, `1920×1200` varying probe frames, `2` warmup + `10` measured iters, `runs/kaggle_nkr1_t4_ab_bench/out_v2/t4_ab_resolution_guards_prefix.json`):

- **v1 before `transformers v5` fixes:** both `752,640` and `501,760 px` ignored `max_pixels` (`vis=2,967`, `prefill=3,086`, **`4,584.70–5,063.70 ms` P50**, `9,014 MiB` VRAM), and static prefix KV cache hit **`0/12`** (`+74–496 ms` slower).
- **v2 after `_smart_resize_for_qwen25vl` + v5 `DynamicCache` fixes (`hits=11/misses=1`):**
  - `752,640 px` (`936` vis tok): guards ON / cache OFF **`1,031.18 ms`** P50 → guards ON / cache ON **`862.14 ms`** (`-16.4%`, `max Δ=0.04 px`) → guards OFF / cache OFF **`979.75 ms`** (`-5.0%`, `ovf=0`) → guards OFF / cache ON **`813.75 ms`** P50 / **`816.89 ms`** P90 (`7,609.1 MiB`, `ovf=0`, `max Δ=0.04 px`, `action_match=100%`, **`5.63×`** vs v1).
  - `501,760 px` (`640` vis tok): guards ON / cache OFF **`708.52 ms`** P50 → guards OFF / cache ON **`598.47 ms`** P50 / **`601.26 ms`** P90 (`7,549.9 MiB`, `ovf=0`, `hits=11/misses=1`, **`8.46×`** vs v1; note `coord Δ mean=16.03 px, max=34.82 px`, `action_match=80%` vs `752,640 px`).
- **Scope note:** Model-call only on untouched base weights; still above `<350 ms P95` on T4, and `guards=0` / `pfx_kv=1` remain opt-in pending fine-tuned checkpoint verification. L4/RTX 4090 should be re-measured with `AVCS_STATIC_PREFIX_CACHE=1`.
