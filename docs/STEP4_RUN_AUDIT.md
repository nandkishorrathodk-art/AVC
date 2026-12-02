# Step 4 Windows Stage 2 run audit

## Latest Kaggle run (completed 2026-12-02)

Artifacts were downloaded to `runs/step4_results_latest/` and the output ZIP
passed CRC validation. This was the user-started Kaggle run; no additional GPU
training was launched for this audit.

### Training and checkpoint provenance

- Eight epochs completed with the `gui_actor_3b` backend, RollingKV enabled,
  pointer frozen, and ShowUI token pruning disabled/untrained.
- The training log partition reports 1,818 training samples and **zero held-out
  validation samples**. The per-epoch Windows guard therefore evaluated
  training episodes and selected the checkpoint against contaminated data.
- Best checkpoint: `runs/step4_results_latest/extracted/runs/checkpoints_step4_windows/gui_actor_step6_2_best.pt`
  SHA-256 `857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66`;
  metadata says epoch 8, backend `gui_actor_3b`, RollingKV enabled,
  `token_pruner_trained=false`.

### Gate results

- Windows Stage 2 report covers 40 episodes (40 QA-passed), 200 balanced
  action samples and 92 spatial bbox samples. Action accuracy is 66.00%,
  macro action recall 55.62%, and sharp/subpixel bbox accuracy 42.39%.
- Primitive recall remains uneven: left click 32%, right click 10%, double
  click 37.5%, drag 43.75%, scroll 76.92%, wait 56%, stop 0%. The report labels
  Gate 3 **FAIL**.
- The purported overfit check ran `steps=0`, with `initial_loss=final_loss=0`.
  It is an inference evaluation, not evidence that the model can overfit a
  balanced 200-sample set.
- Showdown 100-frame evaluation reports subpixel argmax 73/100 (Wilson 95% CI
  63.57–80.73%), 80% within 15 px, and P50 latency 1,776.32 ms (P90 1,831.90
  ms). The point estimate clears the report's 65% threshold, but the interval
  crosses it and latency is far above the 350 ms target. Treat this as a
  benchmark result only, not a live-runtime pass.

## Local fix prepared for a future approved run

`kaggle/train_vla_gui_actor.py` now splits Windows data by complete episode
before rare-episode replay, preserves at least one training episode for each
action primitive, gives replay copies distinct episode identities (so recurrent
state resets correctly), and selects Windows guard checkpoints only from held-
out validation episodes. If there is no held-out Windows set, the guard is
skipped rather than silently reading training examples. A regression test
covers episode disjointness, singleton-class retention, and sequential order.

Focused verification: `py -3.14 -m py_compile kaggle/train_vla_gui_actor.py
tests/test_gui_actor_singlepass.py`; and
`pytest tests/test_gui_actor_singlepass.py -k "sequential_windows_split or
sequential_sqrt_class_weights" -q` => **2 passed**. `git diff --check` passes.

The fix changes future run behavior; it does not retroactively make the
completed run's training-set guard an independent validation score. A future
GPU run still requires explicit user approval. The token pruner remains
disabled until independently trained and validated.

## Local balanced Gate 3 diagnostic (2026-12-02)

Five QA-passed episodes (`demo_56..demo_60`) were sampled across all ten action
primitives, including `stop`. The 24-sample CPU dry-run executed 50 optimizer
steps: loss fell from 40.6022 to 26.1709, action accuracy was 33.33%, macro
recall 31.67%, and spatial bbox accuracy 0%. Gate 3 failed. This was a
memorization diagnostic with identical train/evaluation samples, not held-out
validation. CPU dry-run mode did **not** load the named Step 4 checkpoint; it
uses the dry-run model initialization. The report now records
`checkpoint_loaded=false` and `model_initialization=dry_run_initialization` to
make that provenance explicit. Full metrics:
`runs/step4_results_latest/local_gate3_balanced_50step.json`.


## OpenVINO resolution/accuracy diagnostic (2026-12-02)

The local OpenVINO bundle was evaluated on the same deterministic 20-frame
1280x800 Showdown slice at four `max_pixels` settings. The checkpoint was the
Step 3.5B artifact (SHA-256
`537e5a93dce044eb8fcbed4822a2513b9e4ef7be34c73984a2676af7fef5b050`), with
Intel GPU OpenVINO, token pruning and RollingKV disabled, and subpixel pointer
decoding.

| visual tokens | bbox hit | within 15 px | P50 latency | P95 latency | mean peak probability |
|---:|---:|---:|---:|---:|---:|
| 112 | 2/20 (10%) | 6/20 (30%) | 2,457 ms | 2,677 ms | 0.873 |
| 240 | 5/20 (25%) | 9/20 (45%) | 3,320 ms | 3,404 ms | 0.895 |
| 476 | 9/20 (45%) | 15/20 (75%) | 8,270 ms | 8,673 ms | 0.872 |
| 640 | 10/20 (50%) | 14/20 (70%) | 12,128 ms | 12,839 ms | 0.792 |

This is an exploratory within-slice comparison, not a confidence interval or
broad accuracy claim. The 476-token setting led on 15 px hits; 640 tokens was
slightly better for strict bbox hits at much higher latency. None is close to
real-time. No default changed and no live actuation was performed. Per-frame
results are in `runs/ov_export_output/pointer_pixel_budget_comparison.json`;
the runner is `runs/ov_export_output/eval_pointer_by_pixel_budget.py`.

## Follow-up balanced Gate 3 CPU diagnostic (2026-12-02)

The follow-up dry-run used the same 24 samples, 140 optimizer steps, and
`lr=0.003`. Loss fell from 40.6882 to 15.4985; action accuracy and macro
recall both reached 83.33%, but sharp bbox accuracy was 27.27% and subpixel bbox
accuracy was 9.09%. All ten primitives were represented. Gate 3 still failed.
This run also did not load the named Step 4 checkpoint. Full report:
`runs/step4_results_latest/local_gate3_balanced_140step_lr3e-3.json`.

## Gate 3 harness spatial-mask correction (2026-12-02)

Audit found the CPU overfit harness omitted `spatial_loss_mask` when calling
`UnifiedMultiTaskLoss`, while the Kaggle trainer supplies it. Non-spatial
actions were therefore contributing dummy pointer targets during the overfit
check. The harness now derives the mask from the five spatial action names,
passes it to the criterion, and records `spatial_supervision_samples`.
Regression suite: `tests/test_phase3_overfit_check.py` => **3 passed**; Python
compile and `git diff --check` passed.

After the fix, the same 24-sample / 140-step CPU dry-run had loss 25.5058 to
8.1160, action accuracy 79.17%, macro recall 71.67%, and **0% sharp and 0%
subpixel bbox accuracy**. All ten primitives were included. Gate 3 remains
failed, and this dry-run still did not load the Step 4 checkpoint. Full report:
`runs/step4_results_latest/local_gate3_spatial_mask_140step_lr3e-3.json`.

## 600-step all-primitive memorization diagnostic (2026-12-02)

With the spatial mask in place, a 12-sample CPU dry-run (five QA-passed
episodes, all ten primitives, 600 optimizer steps, `lr=0.003`) reduced loss
from 28.66 to 0.1068 and reached 100% action accuracy/macro recall. Sharp and
subpixel bbox accuracy were both 85.71% (6/7 spatial samples), so the strict
98% Gate 3 criterion still failed. This is same-sample memorization on the
dry-run initialization; `checkpoint_loaded=false`. Report:
`runs/step4_results_latest/local_gate3_spatial_mask_600step_12samples_lr3e-3.json`.

## Integrated Stage 2 and recorder changes

The local implementation now has a conditional local `type_text` burst path,
fail-closed ShowUI pruning with explicit training opt-in and preserved source
position IDs, and console minimization before recorder construction/Frame 0.
Exact typed strings are covered by recorder shard/reload tests. After resolving
the pruner state synchronization failures, the focused integration command
covering single-pass VLA, Stage 2 wiring, recorder, pruner, and Gate 3 passed:
`66 passed in 102.61s`. Python compilation and `git diff --check` pass. No
Kaggle training was launched.

## Learned subpixel head diagnostic and rollback (2026-12-02)

The 600-step normalized-offset experiment reduced aggregate loss to 0.1644 and
reached 100% action accuracy, but only 0/7 subpixel bbox hits; it was a same-
sample dry-run initialization and did not load the Step 4 checkpoint. The
per-sample report is
`runs/step4_results_latest/local_gate3_subpixel_norm_seed20261202_600.json`.

To determine whether aggregate loss concealed an unsupervised pointer branch,
the CPU harness now reports how often its positive-patch gate opens for
subpixel regression. On the same fixed sample selection, the initial forward
had 0/7 positive patches. A seeded 60-step probe opened the gate on only 2.62%
of spatial supervision opportunities (0.183 positive samples per forward out
of 7); loss increased 27.4940 to 32.7256, action accuracy was 75%, and sharp
and subpixel bbox accuracy were each 14.29%. Report:
`runs/step4_results_latest/local_gate3_subpixel_gate_coverage_60step.json`.

This supports a sparse-supervision explanation: the offset head receives no
localization gradient unless attention already selects a patch inside the
target box. The hidden-only learned offset head was removed from inference because it
regressed from the earlier 85.71% sharp/subpixel baseline to 0% subpixel on the
600-step trial. The coverage metric and regression assertion remain in the
CPU harness. At that point, the affected Gate 3 and single-pass VLA suites
passed (**24 passed**); the later patch-conditioned update is verified below.
This is a diagnostic, not a Gate 3 pass; no GPU run was launched.

## Patch-conditioned subpixel head diagnostic (2026-12-02)

The hidden-only offset head was replaced with a compact patch-conditioned head:
it predicts one bounded local offset per visual patch from that patch's visual
feature and the pointer query. The loss supervises every patch center inside a
target bbox with zero offset, so any selected in-bbox patch has a trained local
output; when the bbox contains no grid center, it supervises the nearest patch
with a bounded target offset. Inference still uses the attention argmax patch.
Old checkpoints retain the prior connected-region decoder until all new head
weights are present. Checkpoint loading and the OpenVINO hybrid path were wired
for the head.

On the same 12-sample CPU dry-run setup and seed `20261202`, 600 steps reduced
loss `28.6698 → 0.1068`, reached 100% action accuracy and **7/7 subpixel bbox
hits (100%)**, with 6/7 sharp bbox hits (85.71%). Local offset supervision
coverage was 100%; the original attention positive-patch gate reached 73.05%.
Report: `runs/step4_results_latest/local_gate3_patch_local_offset_v2_seed20261202_600.json`.
The harness emitted `gate3_passed=true` for this bounded memorization check, but
`checkpoint_loaded=false`, `model_initialization=dry_run_initialization`, and
training/evaluation used the same 12 samples. This does not close the roadmap's
Gate 3: held-out Windows performance, the actual checkpoint, latency, VRAM
stability, and LiteTrain uplift remain unverified or failing. No Kaggle GPU run
was launched. The latest affected regression suites pass (**46 passed**), with
Python compilation and `git diff --check` clean.


## Checkpoint inference overlap correction (2026-12-02)

An inference-only evaluation of `local_gate3_patch_local_offset_v2_seed20261202_600.pt` on `demo_60` produced 16.67% action accuracy (4/24, all four correct predictions were `wait`) and 0/14 sharp or subpixel bbox hits. The report was `runs/step4_results_latest/local_gate3_patch_offset_eval_demo60_seed20261202.json`. This is not held-out evidence: the checkpoint metadata omitted training episode IDs, while its training report lists `ep_595a4dbfb8`, matching the evaluated episode ID. The report therefore correctly scopes itself as checkpoint inference only, not independent validation.

A fresh CPU-only dry-run diagnostic trained on `demo_56..59` (IDs `ep_6ce37809a2`, `ep_ccf8123bf0`, `ep_355ecd5bb8`, and `ep_6b1de44f8b`) and saved provenance in both its report and checkpoint. `demo_60` is `ep_595a4dbfb8`; the report verifies no overlap and `evaluation_independence=held_out_episodes`. Training-set metrics were 29.17% action, 41.67% sharp bbox, and 66.67% subpixel bbox (12 spatial samples; same-sample diagnostic). On held-out `demo_60`, action accuracy was 16.67% (4/24, all four correct predictions were `wait`), with 0/14 sharp and 0/14 subpixel bbox hits. Reports: `runs/step4_results_latest/local_gate3_cross_episode_train56_59_seed20261202_600.json` and `runs/step4_results_latest/local_gate3_cross_episode_eval_demo60_seed20261202.json`; checkpoint: `runs/step4_results_latest/local_gate3_cross_episode_train56_59_seed20261202_600.pt`. This uses the synthetic dry-run model, not the actual Step 4 checkpoint, so it does not pass real Gate 3. Kaggle GPU training remains parked pending explicit user approval.


## Corrected follow-on Kaggle runner (prepared, not launched)

The previous Step 4 run froze the pointer and disabled LoRA (`pointer_frozen=true`, `lora_layers=0`, `backbone_lr=0`), so it did not test the planned Stage 2 adaptation. The local runner now defaults to top-8 LoRA (rank 16) plus a trainable pointer, with the trainer's conservative default backbone/pointer-LoRA LR; ShowUI pruning remains off. Legacy frozen mode is explicit and incompatible configurations fail closed.

The trainer now records Windows train/validation episode IDs and their disjointness in each checkpoint. The Kaggle runner reads those IDs and evaluates only matching held-out demo directories from their recording manifests; absent IDs, missing dirs, or overlap abort the final evaluation. `overfit_check` propagates checkpoint train episode IDs into its evaluation report so it can distinguish held-out checkpoint evaluation from in-sample inference. Focused checks: Python compilation passed; combined `tests/test_gui_actor_singlepass.py tests/test_phase3_overfit_check.py tests/test_stage2_wiring.py tests/test_kaggle_step4_runner.py` => **51 passed**.

The user has approved syncing these changes and launching one GPU run. `run_step4_windows_stage2.py` clones the remote branch, so the tested code is being pushed before Kaggle can use it; no new GPU job has launched yet. The attached Kaggle dataset currently contains 40 demo directories, including `demo_56..60`; this run will not satisfy the separate 500-episode Phase 2 scale gate.
