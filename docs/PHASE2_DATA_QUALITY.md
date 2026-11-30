# Phase 2 recorder and dataset quality

## Strict episode gate

LeRobot training ingestion re-runs `QADoctor.validate_episode` and quarantines
an episode unless its structure is valid and frame-to-action nearest-rank P95
is below 5 ms. For short episodes this selects the maximum observed delay,
avoiding an interpolated/floor-index percentile that can hide a slow tail. It
does not trust historical `recording_manifest.json` pass rates, since
older manifests could report a structural pass while their separate sync
measurement exceeded the training budget. The loader reports the quarantine
count as `sync_filtered_episode_count`.

Recorder manifests and the Phase 2 Gate 2 report now compute their pass rates
with the same 5 ms budget and nearest-rank percentile. The synthetic smoke
recorder schedules test events exactly 2 ms after their bound capture frame;
live input retains its OS timestamps. Five repeated runs measured QA P95 at
2.000009 ms (atomic-action P95 2.0 ms) and preserved the exact typed string
`hi` in LeRobot v3 Parquet+MP4. This validates serialization and the synthetic
timing path, not Windows capture timing.

## Current evidence (2026-11-30)

- Phase 2 Gate 2: 500/500 generated diagnostic episodes passed; global P95 sync
  4.558 ms; 5,000 frames decoded at 5,790.9 frames/s in the refreshed run.
  This verifies the synthetic data/loader gate only; it is not human-demo
  quality or VLA overfit evidence.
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

Do not scale Stage 2 training from the archived demos until clean new Windows
episodes pass the strict gate and visual audit. No Kaggle GPU training has been
started.
