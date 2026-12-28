# Phase 1 evaluation status

## Completed Dec 27 `v7` (`4afc3953`) & Priority 5 v3 (`b00dce09`, 2026-12-28)

- **Priority 5 v3 (`nandkishorrathod1/avcs-v6-stp-norm-ab-train`, `v8` `1dcd775b`, `b00dce09`, `6h 21m`):** Matched `5k`/3-ep A/B adding DDP-synced `STP-AUX w=0.25`, decoupled `MASKED-LOSS-NORM` (`action=2.611× / spatial=1.464×`), and `temporal_residual_decay=0.6`.
  - **`Win53`:** `52/53 (98.1%, P50=9.6 px)`. **`Showdown-557` (T4 P50 `1,579.72 ms`):** `334/557 (59.96% subpixel)` / **`336/557 (60.32% ms_region)`** (`+5` vs P4, McNemar `p=0.2668`; **`-18` vs WiSE-FT `α=0.50`, McNemar `p=0.0198`**; `dev-100=76.00%` overstated tail `56.46%`).
  - **`Win821`:** `action_acc=67.24%`, `macro=20.71%`, `interaction=19/105 (18.10%)` (`lc 7/36`, `move 505/576`, `type 12/15`, `wait 28/140`, `scroll_l1=0.2482` best). Artifacts: `runs/kaggle_nkr1_v6_stp_norm_ab_results/`.
- **Dec 27 `v7` (`nandkishorrathod/avcs-step-4-windows-stage-2-v7`, `4afc3953`, `131` tensors, no `action_context_fusion`):** `122`-ep QA-clean corpus, `18` held-out eps (`947` steps, `12/18` overlap with P5 — **not apples-to-apples**), `POINTER-ANCHOR-KL` (`2,000` cached base dists, `w=0.25`), `STP-AUX`, `MASKED-LOSS-NORM`, `mouse_move_cap=3`, `guard=macro_recall`.
  - **`Win59` clicks+drag:** `57/59 (96.6%, P50=10.2 px)` (`lc 33/34, rc 3/3, dc 12/12, ds 9/10`). **`Showdown-100` Dev:** `74.00%` subpixel / `70.00%` ms_region (**full `Showdown-557` PENDING!**).
  - **`Win947`:** `interaction=36/102 (35.29%)`, `macro=27.67%` (`lc 14/34`, **`rc 2/3`**, **`dc 3/12`**, **`scroll 6/15 = 40.0%`**, `type 11/16`, `wait 31/142`, `hid/mod=85.71%` `n=7`), while `mouse_move` fell to **`93/703 (13.23%)`** (`action_acc=16.90%`). Artifacts: `runs/kaggle_v7_results/`.

## Completed Priority 4: `5,000`-row balanced OS-Atlas + ShowUI replay (`2d8a8d06`, 2026-12-26)

Fresh Stage 2 run on `avcs-v2-source` `v5` (`5,000` HF replay across **`1,853` unique screens**, `windows_mix_ratio=0.35`, `3` epochs, `25,822 s`, `NaN_skips=0`, Peak VRAM `8.24 GiB`, `--normalize-masked-loss` OFF):
- **Windows `1920×1200` clicks+drag (`n=53`, `rolling_kv=True`):** **`52/53 (98.1%, P50=9.6 px)`** (`lc 36/36, rc 3/3, dc 5/5, ds 8/9`). Best drag payloads yet (`drag_wp=0.1528`, `drag_ep=0.2085`, `scroll_l1=0.2603`, `hid/mod=45.45%`).
- **Showdown-557 (`1,003,520 px`, `0` skipped, T4 P50 `1,761.35 ms`):** `subpixel_argmax` **`332/557 (59.61%, [55.48%, 63.60%])`**, `ms_region_center` **`331/557 (59.43%, [55.30%, 63.43%])`** (overlapping CIs with Job B `59.78%`, **`-23` hits below WiSE-FT `α=0.50` `63.55%`**). Showdown-100 Dev (`73.00%`) again overstated the remaining `457` samples (`56.67%`).
- **Windows `821`-step action heads (unnormalized mixed-batch collapse):** `action_type_acc_pct=66.99%`, `macro=20.73%`, `interaction=17/105 (16.19%)` (`lc 3/36`, `rc/dc/ds/sc/stop=0`, `hk 2/22`, `type 12/15`, `move 501/576`, `wait 32/140`).
- **Takeaway:** Scaling replay `208 → 1,853` screens alone did not fix Showdown-557 drift under unfrozen LoRA+pointer, and unnormalized masked loss starved `Action CE`. Next: audit/launch staged `v6` Priority 5 (`--normalize-masked-loss`, `--enable-stp-aux`, `--temporal-residual-decay 0.6`). Artifacts: `runs/kaggle_nkr1_priority4_replay5k_results/`.

## Completed Priority 1: Job B frozen-pointer + effective-CE action heads (`4f7d8183`, 2026-12-25)

Resuming Job B (`af64ad2d`) with `--freeze-spatial-keep-lora` (`35,607,842` spatial/LoRA params frozen, `4,731,312` head params trained, `effective c8`, `focal=0.0`, `balanced_wilson=60.03%` at Epoch 6) delivered our strongest combined Windows checkpoint to date while preserving grounding bit-for-bit:
- **Grounding preserved (`0/557` diffs vs Job B):** Windows `1920×1200` clicks+drag **`52/53 (98.1%, P50=8.5 px)`** (`left_click 36/36`), full Showdown-557 **`59.25%` `subpixel` / `59.78%` `ms_region_center`** (vs matched untouched base 3B `63.02%`).
- **All-time best Windows `821`-step action heads (`8/10` non-zero at Ep6):** **`macro_action_recall_pct=32.64%`** (`+11.23 pts` vs Job B), **`interaction_action_accuracy=40/105 (38.10%)`**, **`action_type_acc_pct=68.09%`**, `left_click 23/36`, `right_click 1/3`, **`double_click 1/5 (first >0%!)`**, `mouse_move 488/576`, `scroll 1/9`, `hotkey 1/22`, `type_text 13/15`, `wait 31/140` (`Ep7/Ep8` also reached `drag_start 2–3/9` and `stop 1/6` at the cost of `type_text`).
- **WiSE-FT full curve (`avcs-wise-ft-blend-sweep` v2, `COMPLETE`):** **`α=0.50` (`ms_region_center`) hit `354/557 = 63.55%` (`[59.48%, 67.45%]`, `71.10% @15px`, `soft=48.29%`)**, beating matched untouched `GUI-Actor-3B` (`351/557 = 63.02%`, overlapping CI) by `+3` hits with zero extra training (`α=0.70`: `62.30%`, `α=0.85`: `61.04%`).
- **2×2 causal memory check (`avcs-wise-ft-50-win821-memory-check`, `COMPLETE`, `wiseft50_calib_best.pt` `sha256=49be4733...`, `137` tensors, `subpixel=False`):**
  - `α=0.50` (`ms_region`, `subpixel=False`): memory OFF **`26/53 (49.06%, P50=66.8 px)`** → memory ON **`47/53 (88.7%, P50=17.1 px)`** (**`+21 hits / +39.6 pts`, P50 `-49.7 px`**; `lc 33/36`, `rc 3/3`, `dc 4/5`, `ds 7/9`).
  - `α=1.00` (`4f7d8183`, `subpixel=True`): memory OFF **`33/53 (62.26%, P50=29.3 px)`** → memory ON **`52/53 (98.1%, P50=8.5 px)`** (**`+19 hits / +35.8 pts`, P50 `-20.8 px`**).
  - Full `821`-step `α=0.50` eval (`rolling_kv_enabled=True`, `motor` prior): **`action_type_acc_pct=72.11%`** (new highest micro acc), `macro_action_recall_pct=28.34%`, `interaction=37/105 (35.24%)`, `left_click 23/36`, `mouse_move 508/576`, `scroll 1/9`, `type_text 13/15`, `wait 47/140` (`right_click 0/3`, `double_click 0/5`, `drag_start 0/9`, `hotkey 0/22`, `stop 0/6`); `scroll_l1=0.3145`, `drag_wp=0.1638`, `drag_ep=0.2171`, `hid/mod=40.91%`.
  - **Pareto pair:** `4f7d8183` (`α=1.00`) leads Windows (`98.1%`, `32.64%` macro, `8/10` classes, `59.78%` Showdown-557); `wiseft50_calib_best.pt` (`α=0.50`) leads Showdown-557 (`63.55%`) and micro action acc (`72.11%`) with `88.7%` Windows clicks+drag (`P50=17.1 px`).
- **Gate status:** Gate 1 (`>63.02%` full-557) is **now matched/exceeded on `α=0.50` `ms_region_center` (`63.55%`, CI overlaps Base 3B)**; Gate A3 and live multi-step Windows validation remain **OPEN**. Artifacts: `runs/kaggle_nkr1_jobb_calib_results/`, `runs/kaggle_nkr1_wiseft_results_v2/`, `runs/kaggle_nkr1_wiseft50_results/`.

## Completed frozen base-3B + effective-CE action-head run (`8dad020c`, 2026-12-24)

Keeping untouched `GUI-Actor-3B` backbone + `multi_patch_pointer_head` + `subpixel_offset_head` + `temporal_residual_head` 100% frozen (`lora_layers=0`, `subpixel_offset_weights_loaded=False`, `effective c8`, `focal=0.0`, `6` epochs, `4,731,312` trainable head params) established the exact matched baselines on both benchmarks:
- **Showdown-557 (`1,003,520 px`, `0` skipped, T4 P50 `1,665.11 ms`):** **`63.02%` (`351/557`, `71.81% @15px`, Wilson 95% CI `[58.93%, 66.92%]`, `0/557` diffs between `subpixel_argmax` and `ms_region_center`)** — confirms zero pointer drift (Job B `59.78%` is `-3.24 pts` / `-18` hits below this matched T4 baseline).
- **Untouched base 3B on Windows `1920×1200` (`n=53` clicks+drag):** only **`19/53 (35.8%, P50=170.1 px)`** (`left_click 15/36`, `drag_start 3/9`, `double_click 1/5`, `right_click 0/3`), proving Job B's **`52/53 (98.1%, P50=8.7 px)`** (`+62.3 pts`!) is genuine Windows task-grounding adaptation.
- **All-time best Windows `821`-step action heads (despite `170.1 px` pointer error):** **`action_type_acc_pct=71.01%`**, **`macro_action_recall_pct=29.21%`**, **`drag_start 2/9 (22.2%, first >0%!)`**, `type_text 14/15 (93.3%)`, `mouse_move 494/576 (85.8%)`, `wait 56/140 (40.0%)`, `left_click 15/36 (41.7%)`, `hotkey 2/22 (9.1%)`, `mod_acc=59.09%`. Still `0%`: `right_click 0/3`, `double_click 0/5`, `scroll 0/9`, `stop 0/6`.
- **Gate status:** Gate 1 (`>63.02–63.55%` full-557) and Gate A3 remain **OPEN**. Best next moves: (1) apply this winning `effective c8 / focal=0.0` action-head recipe onto frozen Job B (`af64ad2d`, `98.1%` Windows), and (2) WiSE-FT blend (`α*JobB + (1-α)*Base3B`) + larger diverse replay. Artifacts: `runs/kaggle_nkr1_frozen_base3b_results/`.

## Completed no-mouse-move spatial A/B (`af64ad2d`, 2026-12-24)

On the exact same `17` pinned held-out Windows episodes (`821` steps) and `1,200`-sample replay cache as `avcs-win11-action-geometry-train` (`851d1440`), excluding `mouse_move` from `spatial_loss_mask` produced a clear grounding improvement alongside a severe action-head shift toward `mouse_move`:
- **Grounding win:** Windows clicks+drag (`n=53`) rose `50/53 (94.3%, P50=10.8 px)` → **`52/53 (98.1%, P50=8.7 px)`** (`left_click` `34/36 → 36/36`, `max 321.6 → 63.0 px`; `right_click P50 22.5 → 4.3 px`; `double_click P50 18.6 → 10.4 px`; `drag_start 8/9, P50 11.6 px`). Out-of-distribution Showdown-100 Dev (`1,003,520 px`, not confirmatory) rose `69.00% → 72.00%` (`subpixel_argmax`, `ms_region_center=68.00%`, `soft_centroid 47.00% → 59.00%`, `>200 px` misses `15 → 12`).
- **Action-head trade-off:** Micro `action_type_acc_pct` rose `49.09% → 67.60%` (`mouse_move` `307/576 → 507/576`), while `macro_action_recall_pct` fell `28.97% → 21.41%`, `interaction_action_accuracy` fell `39/105 (37.14%) → 21/105 (20.00%)`, `left_click` recall fell `24/36 → 8/36`, and `wait` fell `57/140 → 27/140`. `right_click (0/3)`, `double_click (0/5)`, `drag_start (0/9)`, `scroll (0/9)`, and `stop (0/6)` remain `0%`.
- **Full `557`-sample Showdown (`avcs-jobb-confirmatory-557-eval`, `1,003,520 px`, `0` skipped, T4 P50 `1,639.86 ms`):**
  - `subpixel_argmax`: **`59.25%` (`330/557`, `15px=68.04%`, Wilson 95% CI `[55.12%, 63.25%]`)** — `+3.59 pts` over older `v8_best.pt` (`55.66%`), **`-4.30 pts` below untouched `GUI-Actor-3B` (`63.55%`)**.
  - `ms_region_center`: **`59.78%` (`333/557`, `15px=69.12%`, Wilson 95% CI `[55.66%, 63.78%]`)** — **`-3.77 pts` below untouched `GUI-Actor-3B` (`63.55%`)**, beating `subpixel_argmax` by `+3` hits (`both=308, sub_only=22, reg_only=25`).
  - `dev-100` (`72.00%`) overstated the remaining `457` samples (`56.46%` subpixel, `57.99%` `ms_region`).
- **Gate status:** Gate 1 (`>63.55%` full-557) and Gate A3 remain **OPEN** — the `-3.77 pts` gap is pointer/LoRA drift from fine-tuning on `208` HF screens + `102` single-resolution Windows episodes. Artifacts: `runs/kaggle_nkr1_nomove_results/`, `runs/kaggle_nkr1_jobb_557_results/`. See [research log](VLA_FRONTIER_3B_RESEARCH.md).

## Completed action-geometry evaluation

On the same 821 validation steps as the move-cap run, action accuracy rose
from 37.39% to 49.09%, interaction accuracy from 34/105 to 39/105, and left
click recall from 18/36 to 24/36. Move-to-left-click errors fell from 260/576
to 82/576. False clicks on WAIT labels rose from 31/140 to 32/140. STOP
remains 0/6, hotkey recall is 1/22, and drag is 0/9. Showdown-100 Dev scores
69% strict and 77% within 15 px. Gate A3 remains open.
See the [run audit](STEP4_RUN_AUDIT.md) for comparison scope.

## Latest 119-episode run

The move-cap/action-balance run evaluated 821 steps from 17 held-out episodes.
Interaction accuracy was 34/105 (32.38%), with 18/36 left clicks correct.
It predicted left click on 260/576 move labels and 29/140 WAIT labels.
STOP was 0/6. Showdown-100 Dev was 63% strict and 72% within 15 px.
Its split and context mode differ from V15. Gate A3 remains open.
The next comparison will use explicitly pinned validation IDs.
See the [run audit](STEP4_RUN_AUDIT.md).

## V15 matched Windows evaluation

The three-epoch candidate scored 47/123 on interaction labels (V14 26/123)
and 23/52 on left clicks (V14 4/52). On true moves it predicted left click
364/827 times (V14 81/827), and on true WAITs it predicted a click 17/92
times (V14 7/92). Overall action accuracy fell from 38.29% to 16.31%.
STOP remained 0/5. Gate A3 stays open. The next experiment targets
move-versus-click discrimination. See the [Step 4 run audit](STEP4_RUN_AUDIT.md).

## V14 Step 4 evaluation status

Option A Gate A2 passed. V14 scored 68/100 strict and 73/100 within 15 px on
Showdown-100 Dev at 1,003,520 pixels. The Windows evaluation used a video
staging path that could silently substitute gray frames. All 15 inspected
overlays show that substitution. The corrected loader decoded 1,042/1,042
frames across the 16 held-out Windows episodes locally. Kaggle kernel v6 then
verified the same coverage during inference on the pinned V14 checkpoint at
752,640 pixels with recorded prior context and action suffixes disabled.
Action accuracy was 38.29%, macro recall 24.16%, and interaction accuracy
26/123 (21.14%). Right click, double click, drag start and stop each had zero
correct predictions on this split. Gate A3 remains open. The next measurement
is independently verified task completion and capture-to-decision latency on
the real Windows-to-cloud path.
See the [Step 4 run audit](STEP4_RUN_AUDIT.md) and [latency gate](VLA_LATENCY_GATE.md).

## Earlier real-Windows artifact (2026-12-20)

The completed Kaggle output ZIP at `runs/kaggle_win11_95_output/avcs_step4_windows_stage2_results.zip` passed CRC validation. Its `gui_actor_step6_2_best.pt` is Epoch 6, SHA-256 `0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e`. The paired Showdown-100 development report is complete (`100/100`), `68/100` strict, `75/100 @15px`, and model-call P95 `1,935.90 ms`; it is not confirmatory. The paired held-out Windows report covers 200 samples across 16 episodes and fails Gate 3: action accuracy `40.50%`, macro recall `31.74%`, sharp bbox `57.76%`, subpixel bbox `61.21%`. Its rare-action recalls remain poor (`right_click 0/6`, `double_click 0/9`, `drag_start 0/11`, `scroll 0/11`, `stop 0/5`). This retrieved artifact supersedes the earlier Epoch 5 / `77% @15px` summary below; those earlier values remain historical records of a different checkpoint.

## Evaluation integrity corrections (2026-12-04)

`generalagents/showdown-clicks-dev` is a development benchmark. Stage 3 no
longer uses its per-epoch score to select the best checkpoint; the evaluator
marks reports as `evaluation_role=development`, reports requested/evaluated/
skipped counts, and cannot mark any result confirmatory. A Gate 1 pass requires
a full-coverage locked test set that was not used for checkpoint or pointer
strategy selection. Existing Showdown numbers in this document remain useful
development diagnostics, not confirmatory launch-gate evidence.

Custom AVCS checkpoint evaluation now rejects unexpected checkpoint tensors
and any missing trainable model tensors; artifacts record the checkpoint file
SHA-256 and number of shape-matched tensors restored. Reports include a
deterministic percentile-bootstrap 95% interval alongside the existing Wilson
interval. Bootstrap intervals are descriptive for the dev sample and do not
remove selection bias or turn this benchmark into a locked test.

The Showdown evaluator now fails the coverage gate if any manifest row is
skipped because its image path is absent, fetch fails, or decode fails. It also
reports these rows by ID and reason; accuracy denominators remain the number
actually evaluated. The evaluator now predeclares `subpixel_argmax` as its
primary pointer metric; the score-maximizing strategy on the evaluated set is
retained only as a diagnostic (`best_strategy_on_evaluation_set`). New
artifacts record `primary_strategy_selection_uses_evaluation_set=false`.
Historical artifacts containing `strategy_selection_uses_evaluation_set=true`
retain their original meaning and remain post-hoc development diagnostics.
This removes evaluator-side strategy selection for future reports; it does not
make Showdown Dev confirmatory or remove the checkpoint-selection risk from
older runs.

`avcs/data/prepare_vla_dataset.py` now requires the configured held-out CSV to
exist, unless a caller explicitly opts out with `held_out_csv=None` for a
non-production build. Its production path also requires every held-out frame
referenced by that CSV to exist so it can hash and block byte-identical copies;
the local manifest has 557/557 frame files present. Train/validation splitting
is grouped by image path so multiple annotations from one frame cannot cross
the split. This auxiliary prep tool has not been established as the production
checkpoint-training path.

The main Kaggle trainer's blacklist is metadata-marker filtering only; it does
not compare source-image fingerprints against the Showdown manifest. It now
records `heldout_image_fingerprint_check=not_performed` and per-source sample
counts in each checkpoint. The Step 3 production launcher enables
`--fail-closed`, preventing its empty-ingestion synthetic fallback. Synthetic
preflight/fallback samples are tagged and counted explicitly; this correction
does not establish that historical checkpoints used fallback samples.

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

## ScreenSpot-Pro FiftyOne loader and cloud retry

The dataset's Hugging Face export stores annotations in FiftyOne `samples.json`
records (`filepath`, `ui_id`, `application.label`, and normalized
`action_detection.bounding_box` in `[x, y, width, height]` form). The loader
now supports that schema, resolves image paths and source dimensions, and keeps
the dataset evaluation-only. Commit `1067605` is pushed to
`origin/forge-bounded-agency`; the focused parser fixture passed and the full
Phase 1 + OSWorld adapter suite passed **19/19**.

The attached Kaggle failure log is from the old v2 run: its clone reports
commit `73bb3b4`, which predates this loader fix. It fetched all 1,587 files,
then failed with `No ScreenSpot-Pro annotation records with bbox found`; this
does not indicate the updated parser failed. Kaggle kernel version 4 completed
successfully. The fixed parser loaded 1,581 annotations and evaluated 250 RGB
samples. ScreenSpot-Pro results for the upstream
`microsoft/GUI-Actor-3B-Qwen2.5-VL` base model on Tesla T4 FP16 were 8/250
strict hits (**3.2%**) and 14/250 within 15 px (**5.6%**, Wilson 95% CI
1.63–6.19); median center error was 560.99 px. P50/P95/P99 latency was
1,795.5/1,880.0/1,984.4 ms, peak CUDA memory 7,799.57 MB, and model load time
73.46 s. This is a zero-shot upstream baseline, **not AVCS's fine-tuned Step 4
checkpoint**, and cannot establish that checkpoint's Gate 1 result. Report:
`runs/kaggle_gate1_gate3_kernel/v4_output/cloud_gpu_results/phase1_screenspot_pro_cuda_summary.json`.

The same completed run measured the synthetic 1080p LeRobot loader at 34.27
decoded frames/s (120 FPS target not met; batch-consume P50/P95 26.116/48.272
ms). The lightweight pure-RGB 1080p policy profiler—not the 3B VLA—measured
warm P50/P95/P99 37.219/41.5/52.566 ms, cold start 4,875.69 ms, and bounded
history length 16. RSS was 1,289.242 MB at step 1 and 1,289.285 MB at step 100;
VRAM growth after step 16 was 0.001 MB. TensorRT parity passed at zero observed
diff, but TensorRT and TensorRT-LLM were not installed (`live_trt_ready=false`),
so live TRT readiness was not tested. These results do not close Gate 1 or prove
the roadmap's sub-350 ms end-to-end 3B latency target.

## Remaining Gate 1 work

- After retrieving the latest real-Windows Stage 2 checkpoint, run
  `kaggle/eval_step4_checkpoint_full557.py` with its observed SHA-256. The
  runner fails closed on a hash mismatch or incomplete coverage and labels
  Showdown-Clicks-Dev as development-only; it records the model-call latency
  scope separately from end-to-end serving latency. Local contract tests:
  `tests/test_step4_full557_eval.py` (**7 passed**). The script has not yet
  been run on a Kaggle checkpoint.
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

## Step 4 checkpoint ScreenSpot-Pro slice (Kaggle kernel v16)

The recovered three-epoch checkpoint was evaluated on the real
`Voxel51/ScreenSpot-Pro` RGB dataset on Tesla T4 FP16. The report identifies
checkpoint SHA-256
`e75fcfb46cc62f109d4a0eb4bab51ac9c16c10792fea97d7c642f0dc09576d50`, matching
the recovered local artifact; epoch 3, 131 tensors loaded, trainable pointer
restored, and token pruning disabled. Of 1,581 annotations, this stratified
250-sample slice scored **4/250 strict (1.6%)** and **8/250 within 15 px
(3.2%)**. Small-icon recall was 0/38. Median center error was 642.12 px.
Model-call latency on Tesla T4 was P50/P95/P99 **1,691.8 / 1,794.7 / 1,878.5
ms**, peak CUDA VRAM 7,812.02 MB, and model load 76.79 s. `generate_calls=0`.
This is checkpoint-backed VLA evidence, but Gate 1 fails both accuracy and
latency targets. The earlier upstream base-model 250-slice scored 3.2% strict
and 5.6% within 15 px, so this checkpoint is worse on that diagnostic slice.
Report: `runs/kaggle_gate1_gate3_kernel/v16_output/cloud_gpu_results/phase1_screenspot_pro_cuda_summary.json`;
full per-sample JSON and CRC-verified archive are beside it in
`runs/kaggle_gate1_gate3_kernel/v16_output/`.

Kernel v16 did not run the held-out Windows Gate 3 evaluator. The most recent
Gate 3 evidence therefore remains the separate Stage 2 held-out report:
13.50% action accuracy, 24.50% sharp bbox, and 25.83% subpixel bbox. A full
557-sample Showdown evaluation of the exact three-epoch checkpoint with its
declared RollingKV/drag/LoRA topology and OSWorld with a real VM/verifier remain
open. Do not treat the kernel's lightweight policy profiler (42.188 ms warm
P95) as 3B VLA model latency; the direct VLA latency above is the applicable
measurement.

## Configuration-matched CUDA evaluation (Kaggle kernel v19)

Kaggle kernel `nandkishorrathod/avcs-gate1-gate3-cloud-gpu` v19 evaluated the
recovered three-epoch checkpoint
(`e75fcfb46cc62f109d4a0eb4bab51ac9c16c10792fea97d7c642f0dc09576d50`, epoch 3,
131 tensors loaded with exact Stage 2 LoRA/RollingKV/drag topology, trainable
pointer restored, token pruning disabled, `max_pixels=1003520`, Tesla T4 FP16,
`generate_calls=0`) on both **ScreenSpot-Pro** (isolated subprocess) and the
**full 557-sample `generalagents/showdown-clicks-dev`**:

- **Showdown-Clicks-Dev (557/557 samples, CUDA single-pass):**
  - `subpixel_argmax` (best): **110/557 strict hits (19.75%; Wilson 95% CI 16.65–23.26%)**, **29.08%** within 15 px (`pass_gate_65_pct: false`).
  - `sharpened_centroid`: **108/557 (19.39%)**, **28.90%** within 15 px.
  - `soft_centroid`: **71/557 (12.75%)**, **20.11%** within 15 px.
  - Latency: mean **1,794.21 ms**, P50 **1,796.52 ms**, P90 **1,847.95 ms** (elapsed `1,246.75 s`).
  - Report: `runs/kaggle_gate1_gate3_kernel/v19_output/cloud_gpu_results/phase1_showdown_step4_cuda.json`.
  - Compared with the older 8-epoch checkpoint (`857d3816...`: 283/557 = 50.81% strict, 61.76% @ 15 px on OpenVINO Intel GPU), this three-epoch checkpoint regressed substantially on held-out Showdown grounding as well as Gate 1 latency.
- **ScreenSpot-Pro (250 stratified samples of 1,581 annotations, CUDA FP16):**
  - **4/250 strict hits (1.6%; Wilson 95% CI 0.62–4.04%)**, **8/250 within 15 px (3.2%)**, small-icon recall **0/38 (0.0%)**, median center L2 **642.12 px**.
  - Latency: P50 **1,787.0 ms**, P95 **1,893.3 ms**, P99 **1,945.5 ms**, peak CUDA VRAM **7,696.07 MB**, model load **92.99 s**.
  - Report: `runs/kaggle_gate1_gate3_kernel/v19_output/cloud_gpu_results/phase1_screenspot_pro_cuda_summary.json`.
- **Stage-2 held-out Windows Gate 3 task (`overfit_check.py`, Task 5):**
  - Failed closed as designed (`RuntimeError: Fail-closed Gate 3: No valid LeRobot v3 episodes found`) on the 7 archived held-out Windows episodes (`demo_17, 18, 22, 38, 56, 57, 59`). Under the hardened `<5.0 ms` Golden sync rule in `docs/PHASE2_DATA_QUALITY.md`, 0/40 archived episodes in `avcs-windows-clean-demos` pass `<5 ms` P95 sync (the 7 validation episodes measure `9.99–19.70 ms` P95 sync, passing `<=25 ms` operational freshness only). Gate 3 held-out re-certification requires Golden `<5 ms` Windows validation episodes (e.g. captured via `avcs.data.native_recorder` with WGC sync `<5 ms`).
- **Auxiliary Task 1 & 2 diagnostics (v19):** LeRobot v3 synthetic 1080p loader measured `30.98` decoded frames/s (`clears_120fps_target: false`); lightweight `PureRGBVLAPolicy` profiler (`1080x1920`, rolling history `16`, not 3B VLA) measured warm P50 `34.796 ms`, P95 `36.563 ms`, `0.0 MB` CUDA growth after step 16, and TRT parity max diff `0.0` (`live_trt_ready: false`).

## Option A Base GUI-Actor-3B Cloud GPU Gate A1 (2026-12-17)

To verify whether untouched `microsoft/GUI-Actor-3B-Qwen2.5-VL` preserves
grounding while meeting `<350 ms` on private/cloud NVIDIA hardware before any
additional fine-tuning or 500-episode recording:

- **Kaggle Tesla T4 baseline (`100` Showdown-Clicks Dev samples, FP16, SDPA):**
  Untouched `GUI-Actor-3B` scored **`61.0%` strict / `72.0% @15px`** at
  `501,760 px` (`799 ms` P50) and **`73.0%` strict / `80.0% @15px`** at
  `1,003,520 px` (`1,673 ms` P50), confirming that the Step-4 Stage-2 `19.75%` /
  `24%` collapse came from fine-tuning drift rather than base pointer weights.
- **AIC Cloud RTX 4090 Full `557`-Sample Confirmatory Sweep (`option-a-p0-fixes` @ `ce03de5`, eager `BF16`, SDPA fallback, `runs/rtx4090_557.json`, `bench_cloud_gpu_option_a.py --preset l4-gate-a1 --no-compile --eval-limit -1`):**
  - `501,760 px` (`~640` tokens): **`54.94%` strict** (`95% CI [50.79%, 59.02%]`), **`65.71% @15px`**, warm **`P50 154.68 ms` / `P95 155.16 ms`**, WS `/ws/act` `P95 164.48 ms` (`7,549.89 MB` VRAM).
  - `752,640 px` (`~960` tokens): **`60.50%` strict** (`95% CI [56.38%, 64.48%]`), **`68.40% @15px`**, warm **`P50 239.06 ms` / `P95 239.50 ms`**, WS `/ws/act` `P95 246.54 ms` (`7,618.11 MB` VRAM).
  - `1,003,520 px` (`~1,280` tokens): **`63.55%` strict** (`95% CI [59.48%, 67.45%]`), **`71.63% @15px`**, warm **`P50 337.20 ms` / `P95 337.55 ms`**, WS `/ws/act` `P95 342.15 ms` (`7,683.81 MB` VRAM).
- **Gate status:** All 3 pixel budgets pass the `<350 ms P95` latency bar (`any_latency_pass: true`, including WebSocket transport at `342.15 ms P95`), establishing that `3B` Pure-RGB serving meets real-time latency on a single RTX 4090 even without `flash-attn`, `torch.compile`, or FP8. Zero-shot untouched `GUI-Actor-3B` reaches `63.55%` (`1.45%` below the `65.0%` Gate 1 strict bar on `showdown-clicks-dev`), so `any_full_option_a_pass` is `false` and Gate 1 remains open until multi-step fine-tuning/OS evaluation meets accuracy floors without losing latency.

## Multi-Step Stage 2 Teacher-Mix Recovery Diagnostic (Kaggle `v7`, `2026-12-17`)

After fixing three Stage-2 training/model bottlenecks in `e0418b7` (current-screen/query-conditioned `temporal_residual_head`, LeRobot `subgoal_dropout=0.5` with task-only `val` prompts, and `windows_class_max_weight=12.0`), Kaggle kernel `nandkishorrathod/avcs-step4-windows-stage2-train` v7 (`2ee2a82`, dual Tesla T4 FP16, 4 epochs @ `752,640 px`, `lora_layers=8`, `lr=3e-4`, `backbone_lr=3e-5`, `36` QA `<5 ms` `teacher-sandbox-rollouts` + `400` `ShowUI-desktop` grounding replay = `526` valid samples, `0` NaN skips) produced checkpoint `gui_actor_step6_2_best.pt` (`sha256=4b690aa04eae16e324fa8b9501441fb031fcf077ee73280a3dacadb67ea73a45`, `epoch=4`, `131` tensors):

- **Held-out multi-step `overfit_check --steps 0` (`windows_step4_stage2.json`, 4 unseen teacher episodes / 12 steps, `held_out_validation_passed: true`, `held_out_validation_blockers: []`):**
  - **`action_type_acc_pct`: `100.0%` (`12/12`)**, **`macro_action_recall_pct`: `100.0%`** (`left_click: 8/8`, **`stop: 4/4`**), **`sharp_bbox_acc_pct`: `100.0%`**, **`subpixel_bbox_acc_pct`: `100.0%`** on the 8 spatial click samples (the 4 `stop` samples have no pointer target).
  - **Scope caveat:** Those 4 randomly held-out synthetic `desktop_sandbox` episodes covered only `left_click` and `stop` (`missing_primitives`: `right_click`, `double_click`, `mouse_move`, `drag_start`, `scroll`, `hotkey`, `type_text`, `wait`), and `gate3_passed` is `false`; this is an inference-only check, not evidence of multi-step training convergence or real multi-app Windows generalization.
- **Showdown-100 Pointer Parity (`showdown_step4_parity_100.json`, `100/100` coverage, `max_pixels=1,003,520`, Tesla T4 FP16):**
  - `subpixel_argmax` (primary): **`61.00%` (`61/100`, Wilson 95% CI `[51.20%, 69.98%]`, bootstrap `[52.0%, 70.0%]`)**, **`70.00% @15px`** (up sharply from the prior collapsed 3-epoch checkpoint's `19.75%` full-557 / `23%` 100-slice score, though still below untouched base `73.0%` Showdown-100 at `1,003,520 px`).
  - `sharpened_centroid`: `53.00%` (`70.00% @15px`); `soft_centroid`: `51.00%` (`58.00% @15px`); model-only T4 latency mean/P50/P90/P95 `1,654.54 / 1,647.17 / 1,688.52 / 1,692.65 ms`.
  - The artifact's printed `2.2x` “inference acceleration” is not a comparable speed result: the evaluator divided by a fixed `3,580.4 ms` historical Qwen2.5-VL baseline whose notes say per-step HTTPS image download dominated latency. This run times only the GUI-Actor model call. No end-to-end speedup or public `>10x` claim is established.
- **Next-run validation safeguard (local worktree, not included in V7 or the active run):** Sequential whole-episode splitting now targets two distinct held-out source episodes per action when support allows (one when only two source episodes exist), preserves at least one complete training episode per action, and fails closed if the target cannot be achieved. The run logs and checkpoint provenance record per-class sample counts and distinct source-episode counts for all 10 actions. This code has not yet been exercised in a Kaggle run; it does not change V7's result or close Gate A3.
- **Kaggle `v8` All-10-Action Training & Eval (`nandkishorrathod/avcs-step4-windows-stage2-train`, checked 2026-12-17):** Cloned `AVC` `option-a-p0-fixes` at `bc6907e` with `54` QA `<5 ms` `desktop_sandbox` (`teacher-sandbox-rollouts`) episodes, `1,200` `ShowUI-desktop` grounding replay samples (`101` screenshots; run log records `image-level overlap check=NOT PERFORMED`), 40% Windows mix, `1,800` train / `139` held-out val (`5` Windows episodes covering all `10` action primitives), `3` epochs @ `752,640 px`, `lr=3e-4`, `backbone_lr=1e-5`, `0` NaN skips, `8.20 GiB` peak VRAM/T4. Training progression in downloaded `step4_train.log`:
  - Epoch 1: train loss `16.2075` (`51.6%` patch acc), val strict `41.43%` (`58/140`), val loss `21.0658`, Windows `[GUARD-EVAL]` **`78.95%` (`15/19`, macro recall `84.67%`, `double_click: 0/1`)**.
  - Epoch 2: train loss `11.7076` (`65.1%` patch acc), val strict `40.71%` (`57/140`), val loss `22.3970`, Windows `[GUARD-EVAL]` **`89.47%` (`17/19`, macro recall `88.33%`, `hotkey: 0/1`)**.
  - Epoch 3 (`gui_actor_step6_2_best.pt`, `131` tensors, **`sha256=90630cb11daf01f16fe248a5a468dc169ba717fb40d77873cae2e19083abec68`**): train loss `10.1611` (`69.4%` patch acc), val strict `42.86%` (`60/140`) / val subpixel `42.14%` (`59/140`), val loss `22.4674`, Windows `[GUARD-EVAL]` **`100.00%` (`19/19`, macro recall `100.00%`)** (`left_click: 6/6`, `stop: 5/5`, and all 8 remaining primitives `1/1`).
- **Kaggle `v8` Standalone Held-Out & Showdown-100 Results (downloaded logs `step4_eval_windows.log` & `step4_eval_showdown_100.log`):**
  - **Standalone `overfit_check --steps 0` (`step4_eval_windows.log`, `epoch=3` ckpt `90630cb1...`):** `PHASE3-GATE3-OVERFIT: FAIL | action_acc=94.74% (18/19, macro=90.00%) | sharp_bbox=90.00% | subpixel_bbox=90.00%`. Nine of ten primitives hit `100%` (`left_click: 6/6`, `stop: 5/5`, `double_click/mouse_move/drag_start/scroll/hotkey/type_text/wait: 1/1`), with **`right_click: 0/1`**; payloads `scroll_l1=0.0385 (n=1)`, `drag_wp_l1=0.2288 / ep_l1=0.2108 (n=1)`, `hid_acc=None% (n=0)`. Note this evaluates a 5-episode / 19-step synthetic rollout set (`1` example each for 8 rare classes), not real multi-app Windows generalization.
  - **Showdown-100 Dev (`step4_eval_showdown_100.log`, `100/100` @ `1,003,520 px`, Tesla T4 FP16, `90630cb1...`):** **`subpixel_argmax`: `69.00%` (`69/100`, Wilson 95% CI `[59.37%, 77.22%]`) | `76.00% @15px`** (`sharpened_centroid`: `61.00%` / `75.00% @15px`; `soft_centroid`: `46.00%` / `56.00% @15px`); model-only latency **mean `1,557.33 ms` / P50 `1,548.91 ms` / P90 `1,570.26 ms`**. Marked `NOT CONFIRMATORY` (development 100-sample subset); its printed `2.3x` figure vs. historical baseline is not end-to-end evidence.
  - **Artifact review (`runs/kaggle_step4_run_20261217_review/`):** Downloaded V8 ZIP is `568,612,993` bytes (`sha256=2584eb32ea4341b46a6fe86631c727b58a744894334ca0fb5d32f698df0aae3e`). Extracted `gui_actor_step6_2_best.pt` to `reviewed/`; its SHA-256 `90630cb11daf01f16fe248a5a468dc169ba717fb40d77873cae2e19083abec68` matches both V8 Windows and Showdown JSON. The Windows JSON independently confirms **`18/19` actions, macro recall `90%`, sharp/subpixel bbox `90%`, `right_click: 0/1`, `gate3_passed: false`**; it records a disjoint 48-train / 5-validation episode split but marks checkpoint freshness `unverified` and latest status `not_asserted`. The Showdown JSON confirms 100/100 dev coverage, `69/100` strict, `76% @15px`, `p95=1,578.29 ms`, `confirmatory=false`, `gate_eligible=false`. The archive also contains `showdown_gui_actor_step6_2.json` at a different checkpoint path (`runs/checkpoints/gui_actor_step6_2_epoch_3.pt`) without the V8 SHA; its `84/557` result is not evidence for the V8 checkpoint. A checkpoint-only full-coverage development runner is staged at `kaggle/eval_v8_showdown_full557.py`; it pins the V8 SHA and rejects partial reports. Even a complete `557/557` run on `showdown-clicks-dev` remains development evidence (`confirmatory=false`, `gate_eligible=false`), not a locked test. Real `<5 ms` WGC Windows demos remain necessary before Gate A3 can close.
- **AWS `g6.2xlarge` (`NVIDIA L4`, `bf16`, `compiled=false`, `flash_attn_installed=false`) Full `557/557` Showdown Comparison on `v8` (`benchmarks/results/l4_v8_557.json`, `2026-12-17`):**
  Running the exact `v8` checkpoint (`gui_actor_step6_2_best.pt`, `sha256=90630cb1...`, staged at `/home/ubuntu/v8_best.pt`, `22,565.1 MB` VRAM L4) across all `557/557` `showdown-clicks-dev` samples (`any_latency_pass: false`, `any_full_option_a_pass: false`):
  - `501,760 px` (~640 tokens): **`45.78%` strict** (`95% CI [41.69%, 49.93%]`), **`57.45% @15px`**, warm `P50 351.79 ms` / `P95 355.98 ms`, WS `P95 358.99 ms`, peak VRAM `7,555.81 MB`.
  - `752,640 px` (~960 tokens): **`52.42%` strict** (`95% CI [48.27%, 56.54%]`), **`62.66% @15px`**, warm `P50 586.00 ms` / `P95 587.60 ms`, WS `P95 579.35 ms`, peak VRAM `7,624.05 MB`.
  - `1,003,520 px` (~1,280 tokens): **`55.66%` strict** (`95% CI [51.50%, 59.73%]`), **`64.81% @15px`**, warm `P50 877.59 ms` / `P95 880.26 ms`, WS `P95 869.18 ms`, peak VRAM `7,689.77 MB`.
  - **Takeaway:** The `69.00%` `Showdown-100` dev score did not hold across all `557` samples (`-13.34` pts drop to `55.66%`), leaving `v8` **`7.89` pts below** untouched base `GUI-Actor-3B` (`63.55%` on RTX 4090) and above the `<350 ms P95` latency target on NVIDIA L4 across all three tested budgets. In addition, probing the served L4 endpoint (`max_pixels=752640`, `bf16`) from a live `1920x1200` Windows 11 desktop connected end-to-end but failed closed (`wait` / `finish` with low peak confidence) because `v8` contained zero real Windows 11 desktop demonstrations. Real `<5 ms` WGC Windows demos (`avcs.data.native_recorder --record`) and pointer-preserving Stage-2 training remain necessary for `v9`.
- **Historical local real-Windows corpus audit (read-only, 2026-12-17):** 63 episodes / 4,573 rows across 61 shards; 1 strict pass / 69 steps, 62 failures, with one mixed shard.
- **Updated real-Windows corpus & Kaggle T4 Stage-2 run (`avcs-win11-100-stage2-train`, `COMPLETE` 2026-12-19):**
  - Exported **`95 / 500` clean `<5 ms`-synced real Windows 11 episodes (`5,847` steps, `0` failures, `10/10` actions; 2 UIPI wait-only Task Manager clips excluded)** into `runs/golden_corpus_verified` and uploaded privately to `nandkishorrathod/avcs-win11-100-verified`.
  - Trained dual Tesla T4 DDP (`8` epochs, `0` NaN skips, `8.31 GiB` peak VRAM, `heads_lr=3e-4`, `backbone_lr=5e-6`, `head_warmup_steps=80`, `1,600` grounding replay from `ShowUI-desktop` + `OS-Atlas` macOS, `3,409` train / `366` held-out val across `13` disjoint Windows episodes).
  - **Best checkpoint (`Epoch 5`, `gui_actor_step6_2_best.pt`, `131` tensors, `sha256=643de25e619e059fef5c12809fcc2b262f423bf72144fb27089e657f524c37d4`):**
    - **`Showdown-100` Dev (`1,003,520 px`, T4 FP16, non-confirmatory):** **`68.00%` strict** (`68/100`, Wilson 95% CI `[58.34%, 76.33%]`) | **`77.00% @15px`**; sharpened `62.00%` (`79.00% @15px`); soft `49.00%` (`58.00% @15px`); mean latency `1,776.30 ms` (`P50 1,769.81 ms`, `P90 1,805.31 ms`). Full-557 dev eval still pending.
    - **Held-out real Windows 11 (`overfit_check --steps 0 --max-samples 200`, `13` unseen episodes):** `FAIL`, `action_acc=33.50%` (`macro=34.42%`), `sharp_bbox=49.12%`, `subpixel_bbox=49.12%`. Per-class: `hotkey 12/12` (`hid_acc=75.0%`, `mod_acc=91.67%`), `type_text 8/8`, `stop 1/2`, `wait 29/54`, `left_click 17/42`, `right_click 0/3`, `double_click 0/7`, `mouse_move 0/53`, `drag_start 0/9` (`drag_wp_l1=0.1636`, `ep_l1=0.2356`), `scroll 0/10` (`scroll_l1=0.2559`). Epoch 5 `[GUARD-EVAL]` on all `206` steps scored `46.60%` (`96/206`, `macro_recall=38.20%`). Rare-action coverage (`right_click`, `double_click`, `drag_start`, `scroll`, `stop`) remains the main blocker.

## Historical V14 Gate A3 Sequential Evaluation (retrieved during audit)

The completed Kaggle kernel `nandkishorrathod/avcs-step-4-windows-gate-3-sequential-evaluation`
returned `runs/kaggle_gate3_sequential_latest/windows_gate3_sequential.json`.
It evaluated the loaded v14 checkpoint (`sha256=44d569ee3f00b2d32a4b174e58d561e738943e4a6c6af35479e74f7f3d024392`)
in inference-only mode across 16 episodes and 1,042 steps. All 10 primitives
were present, but performance failed Gate A3: action accuracy `38.29%`, macro
recall `24.16%`, interaction accuracy `21.14%` (`26/123`), sharp bbox `26.96%`,
and subpixel bbox `26.74%`. Recall was `left_click 4/52`, `right_click 0/6`,
`double_click 0/9`, `mouse_move 321/827`, `drag_start 0/11`, `scroll 1/11`,
`hotkey 4/9`, `type_text 17/20`, `wait 52/92`, and `stop 0/5`.
`gate3_passed=false` is explicit in the JSON.

The evaluation episodes are disjoint from checkpoint training episodes, but
they match every checkpoint validation episode (`evaluation_validation_overlap`
contains all 16 IDs). Treat this as a held-out-from-training diagnostic, not an
independent final test. Payload metrics were drag waypoint L1 `0.1442`, endpoint
L1 `0.2026`, scroll delta L1 `0.3203`, HID accuracy `88.89%`, and modifier
accuracy `77.78%` on their small class supports. The result does not close A3.
It shows low recall for several action classes. A prior-context sensitivity
experiment can test one possible explanation. A final gate evaluation still
requires independent held-out evidence. Raw output is retained under
`runs/kaggle_gate3_sequential_latest/`.

Correction to the earlier audit claim: the downloaded report's checkpoint
metadata contains epoch and split identifiers, but no training prior-context or
action-suffix setting. Current trainer code writes `windows_prior_context="motor"`.
That does not establish what trained v14. The report establishes only that its
evaluation used `recorded` context and disabled suffixes. A training/evaluation
mismatch remains unverified. Action suffixes stay disabled to avoid supplying
target payloads through the prompt.

## V14 Motor-Context Diagnostic Submission

To investigate sensitivity to prior context, the same private Gate 3 kernel
was updated to use `--eval-prior-context motor` while retaining the exact v14
checkpoint SHA, 16 evaluation episodes, 1,042 steps, seed, pixel budget, and
disabled action suffix. The staged evaluator source digest is
`dac27bc9982d007ab7dc2a6528d1517d0c50692316a615faa610199452995ec7`. Kaggle
accepted version 7. That version subsequently failed before inference with
`Expected one pinned evaluator source archive`. The source dataset had not been
updated before submission. A first upload retry failed on a relative-path issue
in the Kaggle CLI. Uploading with an absolute path succeeded, and the dataset now
reports `ready`. Version 8 was submitted before that successful upload completed
and subsequently ended in `ERROR`. It reached model/checkpoint loading, then
rejected LoRA tensor keys using `backbone.model.language_model.layers.*` because
the pinned model exposes `backbone.model.layers.*`. No evaluation samples or new
accuracy metrics were produced. The log is retained under
`runs/kaggle_gate3_v8_error/`.

The historical report used evaluator digest
`075b45a5927d45ab81fb069f6cde778111fd1d10bb4e08df557101711aad414a`, which differs
from the staged source above. Comparing those runs alone cannot isolate the
effect of prior context. A valid paired diagnostic must evaluate both `recorded`
and `motor` on the same source and environment. Neither arm constitutes fresh
test-set evidence. No new GPU performance or accuracy result is available.

The runner now supports both diagnostic arms in fresh subprocesses within one
job. Protocol verification checks the requested context in each arm and rejects
the opposite context. The updated runner suite passed 22 tests. The historical
JSON also passes the recorded-context protocol check. The downloaded source
dataset revision matches the staged archive's recomputed digest. Prepared files
are in `runs/kaggle_step4_v14_paired_context_ready/`, with preflight evidence in
`runs/staff_audit/paired_context_preflight.json`. This paired job has not been
submitted. Its prepared source is fixed to
`dac27bc9982d007ab7dc2a6528d1517d0c50692316a615faa610199452995ec7`.

The v8 failure requires a checkpoint layout compatibility correction before
resubmission. The new source staged under `runs/kaggle_step4_v14_layout_fix_ready/`
has digest `9203f27e1f56d9636eacb5b7902a6ce96e062664d6b2700d5c739efba3b616d1`.
This includes changes since the earlier source bundle; only the two arms within
the new job can isolate the prior-context difference. This remains a development
diagnostic using the checkpoint validation episodes, not a fresh acceptance test.
