# Phase 1 evaluation status

## Current evidence

The Phase 1 harness smoke test verifies protocol serialization, the mock agent
lifecycle, and the pure-RGB observation contract. A passing smoke test is
plumbing evidence only; it does not pass roadmap Gate 1.

The gate runner defaults to `AceAgent` over `LocalVAMClient` in
`offline_mock` mode. An explicit checkpoint mode is now available; it loads
the local `FastVLAInferenceEngine`, records backend/device/checkpoint identity,
and never falls back to the mock if loading fails. The local
Showdown-Clicks dev CSV is present, but ScreenSpot-Pro and OSWorld-Verified
manifests are absent, so those paths use cleanroom synthetic fixtures.

The historical `benchmarks/results/phase1_gate1_leaderboard.json` reported
`gate1_passed: true` even though its own Showdown accuracy was 0%, ScreenSpot
and OSWorld sources were synthetic, and it did not identify a trained VLA
checkpoint. That pass flag was incorrect. It has been corrected to Gate 1
open, with the recorded measurements retained as historical diagnostics.

A checkpoint-backed diagnostic was run on the available 8-epoch Step 4
checkpoint with all three OpenVINO graphs confirmed compiled on `GPU`. The
five-sample loader smoke scored 3/5 strict and 4/5 within 15 px. The expanded
20-sample slice scored 13/20 strict (65%) and 16/20 within 15 px (80%), with
P50 13,258.8 ms and P95 14,614.2 ms (mean 13,371.8 ms). The latency is far above the roadmap's
real-time target. These small diagnostics do not replace the 557-sample
benchmark or establish Gate 1. Reports:
`runs/phase1_showdown_step4_checkpoint_smoke_20261203.json`,
`runs/phase1_showdown_step4_checkpoint_20_20261203.json`, and
`runs/phase1_showdown_step4_device_audit_20261203.json`. Checkpoint SHA-256 is
`857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66`.

The full checkpoint-backed Showdown-Clicks evaluation completed on 2026-12-03 with the 8-epoch checkpoint (`857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66`): **283/557 strict hits (50.81%; Wilson 95% CI 46.66–54.94), 344/557 within 15 px (61.76%; Wilson 95% CI 57.66–65.70)**. Latency: P50 13,080.5 ms, P95 17,104.2 ms, mean 17,404.3 ms, P99 31,363.8 ms. Runtime reports the model host as CPU and all three OpenVINO graphs compiled on Intel `GPU`; the separate graph timings and CPU-side orchestration are recorded in `docs/VLA_LATENCY_GATE.md`. Report: `runs/phase1_showdown_step4_checkpoint_557_20261203.json`. Peak RSS was not recorded in the full run; a separate 10-frame audit measured process-tree RSS. This checkpoint misses the roadmap accuracy and real-time latency targets, so Gate 1 remains open.

## Remaining Gate 1 work

- Integrate the completed 557-sample Showdown report into the canonical Gate 1
  leaderboard while preserving checkpoint SHA-256, backend/device, and latency.
- Supply the official ScreenSpot-Pro annotations plus RGB images and the
  OSWorld-Verified task assets plus a real benchmark VM/verifier. The expected
  local paths `data/screenspot-pro` and `data/osworld-verified` are absent;
  synthetic cleanroom fixtures and the deterministic smoke environment cannot
  satisfy these requirements.
- Connect OSWorld through a real VM adapter using RGB capture and action
  injection only, with the official task success verifier. Keep DOM, a11y,
  and OCR unavailable. (`PureRGBOSWorldHTTPAdapter`, `PureRGBDesktopEnvAdapter`,
  and `phase1_gate.py --osworld-server-url` are now implemented in `avcs/eval/osworld_runner.py`
  and `avcs/eval/phase1_gate.py`, with fail-closed modality checks verified in
  `tests/test_osworld_pure_rgb_adapter.py`; only a live containerized OSWorld VM server
  and official `data/osworld-verified` / `data/screenspot-pro` assets remain.)
- Enforce training dataset licensing before Gate 4 ingestion via
  `configs/DATA_PROVENANCE.yaml` and `avcs/data/provenance.py` (wired into
  `avcs/data/prepare_vla_dataset.py`), keeping `showdown-clicks-dev`,
  `screenspot-pro`, and `osworld-verified` strictly held-out.
- Produce the full reproducible leaderboard and clear its configured accuracy
  threshold; keep protocol/mock lifecycle verification as a separate check.
  (`benchmarks/results/phase1_gate1_leaderboard.json` integrates the 557-sample Showdown
  run with `gate1_passed: false`.)

Checkpoint diagnostic invocation:

```powershell
python -m avcs.eval.phase1_gate `
  --checkpoint runs/step4_results_latest/extracted/runs/checkpoints_step4_windows/gui_actor_step6_2_best.pt `
  --openvino-dir runs/ov_export_output --ov-device GPU `
  --output runs/phase1_gate1_checkpoint_diagnostic.json
```
