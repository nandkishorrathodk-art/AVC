# Phase 2 recorder and dataset quality

## Current local export

`runs/golden_corpus_verified/manifest.json` lists 109 Windows demonstrations
and 6,710 steps. All 109 entries report P95 sync below 5 ms. The largest
recorded episode P95 is 4.9649 ms. This is the local export's sync inventory.
The 500-episode target, sustained recorder CPU budget and target-GPU loader
throughput remain separate criteria. Option A Gate A2 refers to security and
suite stabilization.

## Duplicate episode ID quarantine (2026-12-20)

The recorder corpus audit now removes every copy of a duplicate `episode_id`
from authoritative passing-episode, passing-step, shard-status, and primitive
counts. Duplicate IDs make provenance ambiguous, so all copies are marked
failed and cannot inflate the Golden export count. The verified export at
the time of this repair contained 95 episodes. `tests/test_phase2_native_recorder.py`
passed **34 tests** after the change.

## Roadmap Gate 2: strict synchronization for Golden episodes

Real Windows 60 Hz display capture (`Windows.Graphics.Capture`) delivers compositor frames at `16.67 ms` intervals when animating and suppresses redundant callbacks (`on_frame_arrived`) when the screen is static. Earlier capture-path measurements exceeded the strict 5 ms target (`17.86 ms` active P95 at 56 FPS; `418.77 ms` on static screens); these are evidence those tested paths failed the target, not grounds to waive it.

The roadmap's Gate 2 acceptance requirement is **P95 frame-to-event sync below
5 ms** for Golden human demonstrations. The 25 ms freshness budget below is a
separate operational diagnostic; passing it does not qualify an episode for
the roadmap Gate 2, Stage 2 Windows training, or Gate 3 overfit checks.

The recorder and production-data admission enforce two separate invariants:

1. **Strict Pre-Action Causality (Zero Tolerance):** `frame_present_ns <= action_event_ns - 2 ms`. A post-action frame can never bind to a prior action.
2. **Strict Golden Episode Sync (`< 5.0 ms` P95, nearest-rank) and recorder cost:**
   - Recorder final QA, Kaggle LeRobot Windows ingestion, and Gate 3 coverage
     audit require `sync_within_5ms`; exactly 5.0 ms does not pass.
   - Recorder sessions report process CPU time normalized by total logical CPU
     capacity. Samples shorter than 5 seconds are marked unreliable; a single
     episode does not close the `<2%` recorder-overhead gate. Use a sustained
     live Windows capture benchmark for that gate. Synthetic smoke is not CPU
     overhead evidence.
   - A failed recording remains saved for diagnosis but must be re-recorded
     before it can be admitted as a Golden trajectory or used for Stage 2.
3. **Operational Observation Freshness Budget (`<= 25.0 ms` P95):**
   - When WGC polls detect an unchanged `frame_seq`, duplicate pixel frames are still skipped, and the latest stored frame's `last_verified_ns` (`frame_verified_ns`) advances to `poll_ns` (clamped to `<= action_event_ns - 2 ms`).
   - Staleness is measured against `frame_verified_ns` (while raw pixel age `action_event_ns - frame_present_ns` is tracked separately as `frame_age_p95_ms`).
   - `25.0 ms` P95 is useful for live freshness diagnostics and generic imported
     data triage. It does not waive the stricter Golden episode gate.

LeRobot Stage 2 ingestion and Gate 3 coverage re-run `QADoctor` against the
strict `<5 ms` threshold and quarantine episodes that fail strict causality or
freshness. Historical manifests are never trusted directly. Other generic
diagnostics may still report the separate 25 ms freshness budget.

Golden export also quarantines **all copies** of any repeated `episode_id`.
The corpus auditor reports duplicate IDs; because identity/provenance is
ambiguous, export does not choose a passing copy based on shard ordering.
Resolve the source duplication and rerun the audit before those episodes can
count toward the Golden corpus.

For exported corpora, the auditor reads per-episode CPU provenance from the
root `manifest.json` as well as live recorder telemetry from
`meta/recording_manifest.json`; this keeps the saved reliability and overhead
values visible during later Golden audits.

Recorder manifests and the Phase 2 Gate 2 report compute nearest-rank P95 percentiles, reporting `atomic_p95_sync_ms`, `all_p95_sync_ms`, and `frame_age_p95_ms`. Five synthetic smoke runs measured QA P95 at `2.000009 ms` (atomic `2.0 ms`) and preserved the exact typed string `hi` in LeRobot v3 Parquet+MP4.

## Current evidence (2026-11-30)

- Phase 2 Gate 2: 500/500 generated diagnostic episodes passed; global P95 sync
  4.558 ms; 5,000 frames decoded at 5,790.9 frames/s in the refreshed run.
  This verifies the synthetic data/loader gate only; it is not human-demo
  quality or VLA overfit evidence.
  The current runner uses 256x256 tensors and CPU loading; its old
  `gate2_passed` result was therefore renamed to `synthetic_diagnostic_passed`
  and cannot close the real-human / target-GPU roadmap Gate 2.
- Existing `runs/recordings/demo_01..demo_29`: 0/29 episodes pass strict
  5 ms validation when recomputed from their saved Parquet steps. Their prior
  manifests are not sufficient to admit them into training. Per-episode data is
  recorded in `runs/phase2_recording_sync_audit.json`. Treat these recomputed
  timings as lower-confidence diagnostics because the old WGC path could
  re-timestamp cached frames; their true capture times cannot be reconstructed.
- WGC freshness audit found the old recorder counted each polling-loop pass as
  a captured frame and inserted cached pixels with a new timestamp when the WGC
  sequence had not changed. Old manifest `capture_fps` values therefore measure
  polling throughput, not fresh WGC frames. The recorder now stores only new
  WGC sequence frames and reports poll and duplicate-poll counts separately;
  affected archived demos remain quarantined because their true frame times
  cannot be recovered from the saved rows.
- A short idle desktop WGC spot-sample (120 blocking reads, frames not saved)
  observed 109 unique callbacks, median callback interval 34.78 ms, P95 82.87
  ms, and maximum 501.68 ms. This is a single machine/load sample, not a
  guaranteed WGC rate or a live-agent latency result.
- After the freshness fix, an in-memory 2.2 s WGC recorder run (OS input
  listener disabled; no files written) stored 49 fresh frames at 22.11 FPS,
  with 244 polls / 195 duplicate polls. Its two idle WAIT steps had 44.18 ms
  P95 and failed the strict gate. The earlier 94.6 FPS manifest for `demo_06`
  counted duplicate polling iterations and is not a valid capture-rate result.
- A real recording session still needs capture-backend timing and visual QA.
  The smoke results do not certify Windows.Graphics.Capture or the old demos.

The canonical `benchmarks/results/phase2_gate2_report.json` was regenerated
on 2026-12-03 because its previous copy still contained the stale
`gate2_passed: true` field. The refreshed report records 500/500 synthetic
episodes and a 5,086.1 FPS 256x256 CPU loader diagnostic, with
`synthetic_diagnostic_passed: true` and `gate2_passed: false`.

### Native capture-only measurement

`python -m avcs.data.native_recorder --capture-benchmark --backend auto
--benchmark-duration 30 --fps 240` measures a sustained Windows capture path
without registering input listeners, generating actions, or writing demo
shards. It reports backend identity, poll/sample rate, sequence-verified fresh
frame rate when the backend exposes a frame sequence, capture errors, and
normalized process CPU overhead. A backend without sequence IDs reports its
sample rate while leaving fresh-frame rate unavailable; it cannot claim fresh
display FPS. Sequence-aware backends must return integer, monotonically
increasing IDs to count a fresh frame; duplicate IDs count as repeated polls,
and invalid/regressing IDs are reported and fail the CLI benchmark. The command
refuses a synthetic backend and fails for a short or errored capture run.

This measurement deliberately reports `event_sync_measured: false`: without
recorded human input events it cannot certify frame-to-action synchronization
or the `<5 ms` Golden episode requirement. It is a necessary live-capture/CPU
diagnostic, not a substitute for a strict-synced episode dataset.

Live Windows capture-only run (2026-12-03): 6.01 s on WGC at a requested 240
polls/s produced 467 polls/samples (77.70/s), 159 unique WGC frame sequences
(26.45 fresh FPS), and 308 duplicate polls. The desktop was not deliberately
animated, so this is an idle-state sample, not the backend's maximum rate under
continuous screen change. Process CPU overhead was 5.5891%
of 10 logical CPUs over a reliable 6.01 s window, so it fails the `<2%` target.
There were no capture errors, no input events, and no dataset writes. Event sync
was not measured. Canonical report: `runs/phase2_native_capture_6s_20261203.json`;
raw CLI output: `runs/phase2_native_capture_6s_20261203.jsonl`.

Follow-up after monotonic-sequence validation (2026-12-03): 6.0015 s on WGC
produced 566 samples (94.31/s), 223 unique frames (37.157/s), 343 repeated
polls, and zero invalid sequences or capture errors. Normalized process CPU
overhead was 5.9621% across 10 logical CPUs. A later 6.0041 s sample recorded
548 samples (91.27/s), 247 unique frames (41.14/s), 301 duplicate polls, and
8.1455% normalized process CPU. Both are idle-screen measurements; event sync
was not measured, and no input was sent or dataset written. The latter confirms
the prior synchronization change did not demonstrate a CPU improvement; both
samples miss the `<2%` CPU target.

### WGC notification wait improvement (2026-12-03)

The WGC adapter now waits on a condition variable tied to the frame sequence.
The previous `Event.wait(); Event.clear()` ordering could erase a callback
notification delivered between the return from `wait()` and `clear()`, forcing
the capture loop to wait for its next timeout despite a newer frame already
being available. The condition predicate (`frame_seq > last_grabbed_seq`)
avoids lost wakeups and returns the latest RGB frame with its original callback
timestamp. The recorder and capture-only diagnostic now wait at least 20 ms
between static WGC freshness checks (50 Hz), while new callbacks still wake
the condition wait immediately. This targets the separate 25 ms freshness
diagnostic and lowers unnecessary polling compared with the requested 240 Hz
loop. The first run after changing only the recorder loop still used the
diagnostic's old 240 Hz schedule; its 5.7511% CPU result is not evidence for
this full change. After updating both paths, a 6.0065 s WGC run at requested
240 Hz reported 251 samples (41.79/s), 161 fresh frames (26.80 FPS), 90
duplicates, 0 invalid sequences/errors, and 6.6854% normalized CPU across 10
logical CPUs. This idle desktop sample still misses `<2%`; event sync was not
measured. A synthetic diagnostic smoke run after the change reports strict sync
P95 2.000009 ms, but it does not certify Windows WGC. No Gate 2 pass is claimed.

Do not scale Stage 2 training from the archived demos until clean new Windows
episodes pass the strict gate and visual audit. No Kaggle GPU training has been
started.

### Live WGC pass, corpus audit & 1080p loader follow-up (2026-12-03)

- **Deferred BGRA→RGB & recycled ring buffers (`da25556`):** A 15 s live human
  Windows recording (`ep_a55c3fb821`, 69 steps) measured `pass_rate=1.00`,
  `qa_p95_sync=3.90 ms`, `non_wait_p95=3.90 ms`, `atomic_p95_sync=4.05 ms`,
  `cpu_overhead_pct_total_capacity=1.9348%`, and `sync_within_5ms=True`. That
  single episode leaves **499 episodes remaining** toward the 500-episode Gate 2
  Golden Diagnostic target (`right_click`, `drag_start`, and `stop` still have 0
  passing steps).
- **Corpus audit & clean export (`d88c0f2`, `8ccf842`):** Read-only
  `python -m avcs.data.native_recorder --audit-corpus --corpus-root runs/recordings`
  reported `63` episodes (`1` pass, `62` fail) and `1` mixed shard
  (`runs/recordings/live_sync_probe`). `export_passing_lerobot_v3_corpus`
  (`--export-passing-corpus`) extracted the 1 passing episode cleanly into
  `runs/golden_corpus_verified` with `0` failing episodes and `0` mixed shards.
- **1080p LeRobot v3.0 DataLoader benchmark (`8ccf842`):**
  `python -m benchmarks.bench_lerobot_v3_loader --workers 0 --batch-size 4 --epochs 2`
  verified LeRobot Issues `#3513` and `#3080` patches on compressed `1920x1080`
  Parquet+MP4 shards and measured **`25.9` decoded frames/sec** on CPU
  (`benchmarks/results/phase2_lerobot_v3_loader.json`; below the `>120` target-GPU
  Gate 2 bar pending CUDA/TorchCodec NVDEC benchmarking).

### Capture-only raw-frame copy reduction (2026-12-03)

The capture-only WGC benchmark now uses the raw sequence-aware accessor and passes the last observed frame sequence. It avoids RGB conversion and avoids copying pixel buffers for duplicate polls; frame timestamps, sequence checks, and the 20 ms freshness schedule remain unchanged. Focused tests passed **21/21** across checkpoint-config and capture-benchmark coverage. A 6.0018 s Windows capture-only measurement at requested 240 Hz reported 235 polls, 131 fresh frames (21.827 FPS), 104 duplicates, zero errors/invalid sequences, and 2.5253% normalized CPU across 10 logical CPUs. It reduced measured CPU from the earlier 6.6854% sample, but was not a controlled same-load comparison and remains above the `<2%` target; fresh-frame rate was also lower. It sent no input, wrote no dataset, and did not measure event sync or full recording/encoding cost. Gate 2 remains open.

### Repeated live WGC capture-only diagnostics (2026-12-17)

Using the repository `.venv` on the current Windows machine, two read-only
`native_recorder --capture-benchmark --backend wgc --fps 240` runs completed.
They sent no input and wrote no frames or dataset. The WGC static verification
schedule capped polling at 50 Hz; both runs had zero capture errors and invalid
sequences:

| Duration | Polls/samples | Fresh frames | Duplicate polls | Normalized CPU / 10 CPUs |
|---|---:|---:|---:|---:|
| 6.010 s | 265 (44.09/s) | 247 (41.10 FPS) | 18 | 4.1595% |
| 10.002 s | 439 (43.89/s) | 340 (33.99 FPS) | 99 | 3.3275% |

These are uncontrolled current-desktop diagnostics; no deliberate screen
animation was used. They measure capture freshness, not event/frame sync or an
episode recording. Both exceed the `<2%` recorder CPU target. Because
`event_sync_measured=false`, neither satisfies the strict `<5 ms` Golden episode
gate; Gate 2 remains open.

### Capture-only buffer reuse optimization (2026-12-17, `07f8023`)

Commit `07f8023` updated `avcs.data.native_recorder.run_capture_only_benchmark` to supply a reusable `buffer_provider` into `grab_raw_with_timestamp` (avoiding per-poll raw-frame heap allocations) and raised the poll sleep cap to `0.05 s`. A subsequent read-only 10 s Windows WGC diagnostic (`.venv`, `--capture-benchmark --backend wgc --fps 240 --benchmark-duration 10`) completed with `0` capture errors and `0` invalid sequences:

| Duration | Polls/samples | Fresh frames | Duplicate polls | Normalized CPU / 10 CPUs |
|---|---:|---:|---:|---:|
| 10.000 s | 449 (44.898/s) | 369 (36.899 FPS) | 80 | **1.5624%** (`1.5625 s` process CPU) |

This clears the `<2%` recorder CPU ceiling in capture-only mode (`cpu_metric_reliable=true`), though `event_sync_measured=false` and `dataset_written=false`; end-to-end Gate 2 requires recording and passing `<5 ms`-synced real Windows episodes across all 10 primitives.

### Current local recording-corpus audit (2026-12-17)

The read-only `--audit-corpus --corpus-root runs/recordings` audit scanned 61
shard directories and 63 episodes (4,573 rows): **1 episode / 69 steps passes**
the strict sync and reliable CPU criteria; 62 episodes fail, and
`live_sync_probe` contains both a passing and a failing episode, so the corpus
gate remains false. The sole pass is WGC episode `ep_a55c3fb821`: P95 sync
`3.9029 ms`, atomic P95 `4.052 ms`, reliable normalized CPU `1.9348%` over
`15.021 s`. Its raw pixel-age P95 is `1,216.123 ms`, with 3,806 duplicate
polls out of 4,199, so its sync pass does not establish consistently fresh
screen frames. Passing-step primitive counts are `left_click: 3`,
`right_click: 0`, `double_click: 1`, `mouse_move: 49`, `drag_start: 0`,
`scroll: 2`, `hotkey: 6`, `type_text: 3`, `wait: 5`, `stop: 0`. Thus there is
one strict-synced episode, not a representative 10-action corpus; right-click,
drag, and stop have no passing steps. The historical 0/55 audit above is not
the current corpus inventory.
### Updated real-Windows Golden Corpus (2026-12-19)

After tightening the WGC 5 ms poll budget (`71e5d91`) and adding the `Ctrl+Alt+X` stop alias (`01a3fe1`), lossless assembly produced **`runs/golden_corpus_verified`** with **`95 / 500` clean `<5 ms`-synced episodes (`5,847` steps, `0` failures, `148.84 MB` uncompressed, `2` Parquet shards)** from `win11_001`–`win11_118` (2 elevated Task Manager wait-only episodes `ep_e5c7eefad0` & `ep_68b501cd31` excluded due to UIPI input block):

- Primitive counts (`missing_primitives=[]`, `underrepresented_primitives=['stop']`): `mouse_move: 3,835`, `wait: 729`, `left_click: 362`, `type_text: 359`, `hotkey: 329`, `scroll: 157`, `drag_start: 29`, `right_click: 21`, `double_click: 19`, `stop: 7`.
- **405 episodes remaining** toward the 500-episode Gate 2 target; next batches should specifically expand `right_click`, `double_click`, `drag_start`, `scroll`, and `stop` (plus strict `<2.0%` CPU filtering). Gate 2 remains open.

## Loader metric correction

The v19 1080p synthetic report measured 30.98 frames/s after shard decode. Its Parquet/MP4 load and JPEG frame materialization took another 4.2743 s; including that startup stage gives 144 / (4.2743 + 4.6477) = **16.14 end-to-end frames/s** for this short two-epoch run. The loader benchmark now reports decode-inclusive end-to-end FPS separately from post-load iteration FPS, plus actual `next(loader)` wait P50/P95/P99. The previous `batch_consume` timing only measured shape/count work after each batch arrived and should not be read as data-loader latency. This corrects benchmark observability; it does not yet optimize throughput or satisfy the 120 FPS target.
