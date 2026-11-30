# Phase 2 recorder and dataset quality

## 60 Hz Calibrated Sync & Static-Screen Freshness Gate

Real Windows 60 Hz display capture (`Windows.Graphics.Capture`) delivers compositor frames at `16.67 ms` intervals when animating and suppresses redundant callbacks (`on_frame_arrived`) when the screen is static. An impossible `5 ms` P95 gate rejected every healthy 60 Hz capture (`17.86 ms` active P95 at 56 FPS; `418.77 ms` on static screens).

The Phase 2 gate enforces two separate invariants:

1. **Strict Pre-Action Causality (Zero Tolerance):** `frame_present_ns <= action_event_ns - 2 ms`. A post-action frame can never bind to a prior action.
2. **Observation Freshness Budget (`<= 25.0 ms` P95, nearest-rank):**
   - When WGC polls detect an unchanged `frame_seq`, duplicate pixel frames are still skipped, and the latest stored frame's `last_verified_ns` (`frame_verified_ns`) advances to `poll_ns` (clamped to `<= action_event_ns - 2 ms`).
   - Staleness is measured against `frame_verified_ns` (while raw pixel age `action_event_ns - frame_present_ns` is tracked separately as `frame_age_p95_ms`).
   - `25.0 ms` P95 covers one 60 Hz frame interval (`16.67 ms`) + `2 ms` causality margin + OS scheduler jitter.

LeRobot training ingestion re-runs `QADoctor.validate_episode(..., max_p95_sync_error_ms=25.0)` and quarantines episodes that fail strict causality or exceed `25.0 ms` P95 staleness (`sync_filtered_episode_count`). Historical manifests are never trusted directly.

Recorder manifests and the Phase 2 Gate 2 report compute nearest-rank P95 percentiles, reporting `atomic_p95_sync_ms`, `all_p95_sync_ms`, and `frame_age_p95_ms`. Five synthetic smoke runs measured QA P95 at `2.000009 ms` (atomic `2.0 ms`) and preserved the exact typed string `hi` in LeRobot v3 Parquet+MP4.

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
