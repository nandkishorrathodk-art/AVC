# Step 4 Windows Stage 2 run audit

## Completed action-geometry experiment

Downloaded reports from `nandkishorrathod/avcs-win11-action-geometry-train`
match source `2f7b41b5824cf2f7374e64f6ba7fef2adb7431ded2dfb760be013170ac4caa42`
and epoch 4 checkpoint
`851d1440cf030607dd5bf0a825df914b3d2a3688783852a08f0c91b5ffd5fef5`.
The validation episode IDs, 821 frame counts, RGB coverage, action supports,
752,640 pixel budget, motor prior context and held-out checks match the
preceding move-cap/action-balance report.

| Offline measure | Move-cap run | Geometry run |
|---|---:|---:|
| Action accuracy | 37.39% | 49.09% |
| Interaction accuracy | 34/105 | 39/105 |
| Left-click recall | 18/36 | 24/36 |
| Move labels predicted as left click | 260/576 | 82/576 |
| Move labels predicted as any click | 280/576 | 84/576 |
| WAIT labels predicted as any click | 31/140 | 32/140 |
| Hotkey recall | 2/22 | 1/22 |
| Typing action recall | 13/15 | 12/15 |
| STOP recall | 0/6 | 0/6 |
| Showdown-100 Dev strict / within 15 px | 63% / 72% | 69% / 77% |

The geometry recipe also changes loss weights, focal loss, gradient routing
and memory decay, so these outcomes cannot isolate the contribution of any
one component. Right click is 1/3, double click 0/5 and drag 0/9. The full
checkpoint file has not yet been independently hashed locally. Gate A3 remains
open. Showdown model-call P50 is 1,681.72 ms on T4 at 1,003,520 pixels.

The updated serving-compatible source was uploaded privately as
`nandkishorrathod/avcs-action-geometry-verified-source`. Its additional
training kernel was never pushed because the completed geometry run arrived.
Next work should target STOP, hotkey and rare action failures using this
fixed split, while tracking false clicks on true WAIT labels.

## Action geometry serving compatibility

The locally staged action-geometry experiment enables an additional visual
and cursor-geometry action head and memory recency decay. The cloud engine
now reconstructs both from checkpoint metadata. It also recognizes geometry
weights when older metadata omits the enable flag, and rejects an incomplete
geometry state. The OpenVINO path rejects these new configurations until it
implements the same forward computation.

A small CPU checkpoint with nonzero geometry-head weights reproduces the
training model's action logits through the production loader over three
successive frames. The test also rejects a checkpoint missing a geometry
tensor. This verifies serialization and serving compatibility. Desktop
accuracy for the new architecture remains unmeasured.

The completed inverse-weight run capped per-class weights at 15. With its
training counts, STOP has nominal weighted label mass 150, right click 330,
double click 345 and drag 405, while each uncapped class has mass 806.
These products describe loss coefficients before gradients and clipping.
They do not establish the cause of zero rare-action recall. The staged
geometry/focal-loss recipe changes multiple settings and must be reported
as an exploratory architecture experiment.

## 119-episode move-cap and action-balance run

The supplied log and downloaded JSON from
`nandkishorrathod/avcs-win11-move-cap-action-balance-train` identify source
`3a0909d52f2bae82f5b18e691c21cd8cc84bca344124e192bce27297dba4fa87`
and epoch 4 checkpoint
`07cc4c9bda215d197457c9054e3bbf4db918f5c72421fa61603511835729a5c5`.
The Windows report SHA-256 is
`e612260fa7d56e8f13a9aae883871cc93cd3e54c3b0ec4b14d15a09351569c76`.
Its class supports and all 821 frame counts across 17 validation episodes
match the local 119-episode corpus Parquet. The full checkpoint archive for
this run has not yet been verified locally.

On these 821 steps, action accuracy is 37.39%, macro recall 23.62%,
interaction accuracy 34/105 (32.38%), and left click recall 18/36.
Mouse moves produced 260 left clicks, 19 double clicks and 1 right click
across 576 labels. True WAIT labels produced 29 left clicks and 2 double
clicks across 140 labels. Right click, double click, drag and STOP recalls
are respectively 0/3, 0/5, 0/9 and 0/6. Showdown-100 Dev is 63% strict,
72% within 15 px, with model-call P50 1,657.01 ms at 1,003,520 pixels.

The corpus, split, previous-action context, epoch count and loss settings
all differ from V15. Five former V14 validation episodes appear in this
run's training IDs. Comparing the reported percentages as a controlled
improvement would confound those changes.

The trainer now accepts `--windows-validation-ids`, a JSON list of fixed
episode IDs, wired through `AVCS_STEP4_VALIDATION_IDS`. The list takes
precedence over split generation for sequential Windows training.
Missing IDs, duplicate IDs, absent training support and contaminated resume
checkpoints fail before training. The 17 current IDs are saved in
`runs/kaggle_move_balance_results/locked_validation_ids.json`.
Future trials can retain this split while varying a training setting.
The current candidate still requires better discrimination of movement,
clicking and stopping before live deployment.

## V15 click and WAIT experiment (2026-12-22)

Kaggle completed three epochs on pinned source
`36e95082d497d77eba411957ad21658a93c1a95dcbc7c415d70bfc50ba0fda67`.
The epoch 3 selected checkpoint is
`ba10342d89f1589ce9d7423a9444bd671082233d5f6862c182eb5f7193037bf5`.
Both Windows reports cover the same 16 held-out episodes, all 1,042 decoded
nonuniform RGB frames, 752,640 pixels and recorded prior context.

| Offline measure | V14 corrected | V15 |
|---|---:|---:|
| All action labels correct | 399/1,042 | 170/1,042 |
| Interaction labels correct (excludes move and wait) | 26/123 | 47/123 |
| Left clicks correct | 4/52 | 23/52 |
| True left click predicted as WAIT | 31/52 | 21/52 |
| True move predicted as left click | 81/827 | 364/827 |
| True WAIT predicted as a click | 7/92 | 17/92 |
| True WAIT predicted as WAIT | 52/92 | 38/92 |
| True STOP predicted as STOP | 0/5 | 0/5 |
| Macro action recall | 24.16% | 24.64% |
| Showdown Dev subpixel strict / within 15 px (100 samples) | 68% / 73% | 65% / 73% |

V15 Showdown model-call P50 was 1,912.03 ms on T4 at 1,003,520 pixels.
The offline action counts precede local authorization and motor execution.
Keep V15 as an experiment. Gate A3 remains open. The training log confirms
that 62 repeat WAIT rows were removed. The train-only Parquet audit counted
3,633 moves across 93 episodes. Step 4 retained 279 moves and all 353 left
clicks. The next controlled sampling comparison should test preserving more
pre-click approach moves, measuring both missed and spurious clicks on the
same split. A train-only count with the original 93 IDs fixed yields 279,
555, 732 and 1,076 move rows at caps of 3, 6, 8 and 12 per episode.
These are data counts. No alternative cap has been trained in this experiment.
Several training settings changed since V14, so this run cannot
isolate the effect of WAIT deduplication.

Matching predictions to held-out Parquet event times by episode and step, only
6 of the 364 move-to-left-click errors had any recorded left click in the next
500 ms of that episode. This look-ahead is for offline error analysis only.
The production model receives no future events.

## Corrected V14 Windows evaluation (2026-12-21)

The user approved one V14 evaluation-only GPU run. Kaggle accepted
[kernel version 6](https://www.kaggle.com/code/nandkishorrathod/avcs-step-4-windows-gate-3-sequential-evaluation) and
reported `COMPLETE`. Its
[private source dataset](https://www.kaggle.com/datasets/nandkishorrathod/avcs-step4-v14-rgb-eval-source)
reported ready with the expanded source tree. The run pins evaluator source
SHA-256 `075b45a5927d45ab81fb069f6cde778111fd1d10bb4e08df557101711aad414a`
and V14 checkpoint SHA-256
`44d569ee3f00b2d32a4b174e58d561e738943e4a6c6af35479e74f7f3d024392`.
The downloaded `runs/kaggle_step4_v14_corrected_v6/windows_gate3_sequential.json`
(SHA-256 `f7c89ede7edbea35df834fa76e9cd77853782cffb99c578201a95e1505cfe104`)
passed the staged evaluator's provenance, split, RGB coverage and confusion
matrix checks. This offline run used all 1,042 steps across 16 held-out
episodes, 752,640 pixels, recorded previous context and zero training steps.

| Ground-truth action | Correct / support |
|---|---:|
| Left click | 4/52 |
| Right click | 0/6 |
| Double click | 0/9 |
| Mouse move | 321/827 |
| Drag start | 0/11 |
| Scroll | 1/11 |
| Hotkey | 4/9 |
| Type text | 17/20 |
| Wait | 52/92 |
| Stop | 0/5 |

Overall action accuracy was 399/1,042 (38.29%) and macro recall was 24.16%.
On the 123 interaction steps excluding move and wait, 26 were correct
(21.14%) and 59 were predicted as wait, including 31 of 52 left clicks.
Action-label accuracy measures neither executed actions nor typed contents.

Across 905 spatial labels, sharp/subpixel hit rates were 26.96%/26.74%
inside a box extending 0.035 of screen width and height on either side of
the recorded target. On the 67 click rows (left/right/double), the sharp
point hit that box 66 times, fell within 15 px of the target 22 times,
and matched both action class and box 4 times. Joining diagnostic rows to
the original Parquet by episode and step showed the recorded pre-action
cursor already inside the box on all 67 clicks. Autonomous target acquisition
and capture-to-decision latency require a closed-loop Windows test.
Gate A2 passed and Gate A3 remains open.

### Click and WAIT data corrections after kernel v6

The native trajectory cleaner now preserves a menu click followed by a
normal Escape dismissal. Undo attribution stops at intervening typing or
another command. This affects newly curated recordings. The exported corpus
does not contain a record of every row previously removed by the cleaner.

Sequential training now takes one example from adjacent WAIT rows sharing
the same source capture timestamp, episode, cursor, previous motor action
and instruction. Raw step indices must be consecutive. The filter runs
after the split and the existing sampling caps. Replaying this rule on the
verified V14 split gives 2,141 training rows from 2,203 before the filter
across 93 episodes. WAIT supervision falls from 587 to 525. All 353 left
clicks and every other non-WAIT row survive. All 1,042 full evaluation steps
remain available. This CPU result measures training data coverage only.
Compare the next checkpoint's interaction accuracy, predicted WAIT count
on interactions, correct WAIT count, and spurious clicks on true WAITs to
the v6 baseline (26/123, 59/123, 52/92 and 7/92 respectively).

The private three-epoch training bundle is staged locally under
`runs/kaggle_step4_click_wait_train_ready/` with evaluator/trainer source
tree SHA-256 `36e95082d497d77eba411957ad21658a93c1a95dcbc7c415d70bfc50ba0fda67`.
It uses recorded prior context for the post-training offline comparison
at 752,640 pixels. On 2026-12-22 the private source dataset reported ready
and Kaggle accepted [training kernel version 15](https://www.kaggle.com/code/nandkishorrathod/avcs-step-4-windows-stage-2-real-corpus-v9)
and reported `RUNNING`. The completed checkpoint comparison is recorded above.
Live Windows task completion and latency remain unmeasured.

### Training data available for the next experiment

A CPU audit of the verified corpus excluded the 16 V14 evaluation episode IDs
before counting raw Parquet rows. The remaining 93 episodes contain 5,668
steps before sampling or replay. All 24 drag labels have at least two distinct
trajectory points, all 173 scroll labels have a nonzero delta, all 354 hotkey
labels carry an ID, and all 385 typing labels contain text. These checks
establish payload presence only. Correct targets and execution outcomes still
need separate checks.

Only 10 training rows carry STOP and zero rows have `is_recovery_step=true`.
The recorder sets `task_success=True` when constructing a step, so this field
alone cannot verify task completion. Prioritize outcome-checked STOP and
recovery examples for new training data. Keep the existing 16 episodes held
out. Compare action recall and pointer accuracy separately when the corrected
V14 baseline arrives.

## Latest completed Stage 2 run: Kaggle v14

The checkpoint-only sequential evaluation subsequently completed on source
`7e0e224`. The report at
`runs/kaggle_step4_v14_sequential_report/windows_gate3_sequential.json` matches
the v14 checkpoint hash below and its 16 disjoint validation episodes. It scored
22.84% action accuracy, 15.71% macro recall, and 1.88% sharp / 0% subpixel bbox
accuracy on 905 spatial steps. The full evaluation includes 1,042 steps
including 827 mouse moves. Of 123 interaction steps excluding mouse movement
and wait, 8 (6.50%) matched the action label and 53 were predicted as wait.
Across all steps, 652 predictions were wait, including 606 on non-wait labels.
The training guard below covers a smaller, capped sequence. The standalone
report used recorded previous actions and cursor values, so the metrics are
offline diagnostics. Every spatial prediction used the same sharpened center
point. **The Windows results cannot establish V14 desktop accuracy.** The
materializer at `7e0e224` used external video symlinks on Kaggle. The loader
resolved each link outside its episode directory, rejected it, and suppressed
the decode error. Rows without image bytes then received a uniform gray frame.
The separate V14 Stage 2 output contains 15 saved evaluation overlays. Below
their HUD (rows 25 onward), 99.88–100% of pixels in each are RGB (128,128,128).
The subsequent 1,042-step JSON omitted per-frame RGB provenance.

The materializer now copies the required MP4s inside each held-out shard.
The local preflight reselected all 16 checkpoint validation IDs from the
verified corpus, strictly decoded all 1,042 frames at 1920×1200, and found
spatial variation in each frame. Per-episode evidence is in
`runs/kaggle_step4_v14_sequential_report/heldout_rgb_preflight.json`.
Checkpoint evaluation keeps frames compressed until their inference batch and
records decoded and nonuniform frame counts by episode. Strict decoding also
applies to production training. The corrected run is reported above.
Gate A2 passed. Gate A3 remains open.

The local sampler replay on 109 verified episodes (seed 42, move cap 3,
wait cap 8) reproduced the V14 training and validation ID sets. Shuffling
replay copies together with original episodes before truncation displaced
18 of 93 training episodes. Only 6 of 10 training episodes with STOP
survived. The corrected sampler allocates original blocks first and shuffles
the selected blocks, preserving the order inside each episode. At the same
budget it included all 93 training IDs and kept all 16 validation IDs
disjoint and unchanged. The capped validation set still contains 244 steps.
See `sampling_before.json` and `sampling_after.json` alongside the preflight.
These are changes to the next training dataset. V14 weights are unchanged.

Run `python kaggle/prepare_step4_rgb_eval.py` to stage the private source
archive and evaluation kernel locally in `runs/kaggle_step4_v14_rgb_eval_ready`.
The builder performs no uploads. The runner checks the source digest and
checkpoint SHA-256, uses recorded prior context with action suffixes disabled
at 752,640 pixels, and requires decoded, spatially nonuniform RGB for every
expected step of each V14 validation episode before publishing the report.
The runner accepts a mounted source tree or its ZIP. It checks per-action
support and confusion against the held-out data. The 1,042 rows include
827 mouse moves, 92 waits and just 5 STOP labels. Inspect per-action
denominators and interaction accuracy when judging readiness.
This is an offline checkpoint diagnostic. Its split verification is separate
from the overfit gate and Gate A3.

The next Step 4 trainer uses 25% probability of masking the recorded previous
action and cursor during supervised rolling-memory training. Drag flow retains
its measured start point. Both training and evaluation strip trailing recorder
stop shortcuts from goal prompts. The evaluator can additionally score the
same chronological frames with missing prior action and cursor values, and
reports interaction accuracy with mouse moves and waits excluded. These code
changes have no measured impact on checkpoint quality yet.
The Windows evaluation also uses the training pixel budget for new runs. V14
trained at 752,640 pixels while the standalone evaluator defaulted to
1,003,520 pixels.

The trainer now keeps the last motor action across recorded WAIT steps, before
any sampling. The chronological evaluator exposes this replay through
`--eval-prior-context motor` and the new Step 4 runner uses it. The V14
evaluation still uses recorded labels for its corrected baseline. On the
V14 held-out split, using the previous label in place of the last motor
action affected 86 of 1,042 steps, including 21 of 123 interaction steps and
all 5 STOP examples. In the other 93 episodes it affected 660 of 5,668 steps.
This is a metadata audit. The offline replay assumes recorded commands
completed and still uses the recorded cursor. It does not measure task
success under model-generated actions.

The supplied v14 log uses private source revision
`3f6e412feacc5aa056ecc164b81f050ee67f9615`; Kaggle reports the kernel as
`COMPLETE`. Training ran on `2x Tesla T4`, with LoRA on 8 decoder blocks,
pointer training enabled, 3 epochs, and token pruning off. It ingested `3,300`
training and `364` held-out mixed samples. Each epoch completed `828/828`
steps with zero NaN skips. The best checkpoint was from Epoch 3; SHA-256
`44d569ee3f00b2d32a4b174e58d561e738943e4a6c6af35479e74f7f3d024392`.

The chronological Windows guard evaluated all `244` steps in `16` held-out
episodes and reported `37.30%` action accuracy, `23.83%` macro recall, and
`0/6` right-click, `0/9` double-click, `0/11` drag-start, `0/11` scroll, and
`0/5` stop correct. The separate inference-only Gate 3 checker sampled `200`
class-balanced steps and reported `11.00%` action accuracy, `11.22%` macro
recall, and `0%` sharp/subpixel bbox. Because the checkpoint enables rolling
memory, this sparse subset omits intervening frames and is not comparable to
the chronological guard. The Step 4 runner now requests every held-out step in
episode order for the next Gate 3 evaluation.

Showdown-Clicks-Dev evaluated `100/100` rows: subpixel argmax was `68/100`
strict and `73/100 @15px`; the score is marked development-only and
non-confirmatory. Model-call P50 was `1,703.59 ms`, P90 `1,744.87 ms`; P95 and
matched speed comparison were not reported. The run also logged internal
train/validation fingerprint diagnostics of `0` exact SHA matches, `19` exact
dHash matches, and `63` near dHash validation matches at Hamming distance 4 or
less. The dHash counts are diagnostic and do not by themselves establish
benchmark leakage.

The run completed and produced `/kaggle/working/avcs_step4_windows_stage2_results.zip`.
The downloaded best checkpoint is `153,501,376` bytes and its SHA-256 matches
the value recorded by the run. The retrieved V14 ZIP is 142,047,878 bytes.
All 21 archive members passed CRC verification. This run does not pass the Windows
multi-step or `<350 ms` gates.

## Retrieved completed real-Windows run artifact (2026-12-20)

Downloaded `runs/kaggle_win11_95_output/avcs_step4_windows_stage2_results.zip`;
`zipfile.testzip()` returned no CRC errors. The archive contains the Epoch 6
`gui_actor_step6_2_best.pt` (153,500,928 bytes; SHA-256
`0600a10a62517ed5dc9f2851a223f7a1f4034fa919ea6101a400c659a0172b4e`),
`showdown_step4_parity_100.json`, and `windows_step4_stage2.json`. The Showdown
report recorded 100/100 rows, `68/100` strict, `75/100 @15px`, and model-call
P95 `1,935.90 ms`; it marks the evaluation development-only and
`gate_eligible=false`. The Windows report recorded 200 samples across 16
held-out episodes, `40.50%` action accuracy, `31.74%` macro recall, `57.76%`
sharp bbox, `61.21%` subpixel bbox, and `gate3_passed=false`. Per-primitive
recall includes `right_click 0/6`, `double_click 0/9`, `drag_start 0/11`,
`scroll 0/11`, and `stop 0/5`. The associated log is
`runs/kaggle_win11_95_output/step4_train.log`; it records six epochs. These
artifacts supersede the older Epoch 5 summary; they do not close Gate 1 or 3.

The checkpoint's `dataset_provenance` records `windows_lerobot: 2447`,
`unknown_local: 1600`, `synthetic_sample_count: 0`, and
`heldout_image_fingerprint_check: "not_performed"`. The paired training log
attributes the 1,600 HF grounding items to `showlab/ShowUI-desktop` (1,204)
and `OS-Copilot/OS-Atlas-data` (396). A local trainer fix now preserves these
source IDs in new ingestion records and infers them from the exact `img_key`
prefix for older source-tag-free caches. This changes future provenance only;
it does not rewrite the retrieved checkpoint or failed v11 bundle.

The separate `avcs-step-4-windows-stage-2-real-corpus-v9` v11 kernel failed
before an optimizer step because rank 1 timed out waiting for the HF cache
sentinel under the read-only source mount. The v12 retry was cancelled by the
user before output. v13 used the updated writable cache path successfully:
both ranks completed cache loading and image-overlap checks, and the model
weights loaded. It then failed before optimizer step 1 because the trainer's
checkpoint `save_dir` still resolved under the read-only source mount. No
checkpoint or evaluation result was produced. The runner now redirects all
mutable output paths (checkpoints, eval JSON, overlays, optional teacher data,
and ZIP contents) to `/kaggle/working/avcs_step4_output`. Focused checks pass:
`tests/test_phase3_overfit_check.py` 9/9 and
`tests/test_kaggle_step4_runner.py` 17/17. The local all-sequential-step
evaluation fix has not yet been run on Kaggle; the corrected source bundle and
retry are pending.

## Latest real-corpus and launcher verification

The private Kaggle dataset `nandkishorrathod/avcs-win11-100-verified` was
downloaded locally as
`runs/kaggle_verified_corpus_audit/avcs-win11-100-verified.zip` (139,674,807
bytes, SHA-256
`b7e0eeafb885ff5eceb85205d7b9575837d4b0914f3888e5642be9f4eead1859`). ZIP
CRC validation passed (`ZipFile.testzip() == None`, 113 members). The three
Parquet shards contain 109 episodes and 6,710 steps. `load_lerobot_v3_shards`
and `QADoctor.validate_episode(max_p95_sync_error_ms=5.0)` loaded all 109
episodes with 109 valid, 0 invalid, and 0 sync failures. Action counts were:
left click 405, right click 25, double click 28, mouse move 4,460, drag 35,
scroll 184, hotkey 363, type text 405, wait 790, stop 15. The manifest lists
two `excluded_uipi_wait_only` IDs, but neither ID occurs in the Parquet shards;
therefore all 109 loaded episodes are present in the corpus data. The loader
now skips and counts manifest-excluded episode IDs if they occur in a shard.

Kaggle version 9 of
`nandkishorrathod/avcs-step-4-windows-stage-2-real-corpus-v9` failed before
repo clone or training because no `GITHUB_TOKEN` Kaggle secret was attached.
No training ran and no checkpoint was produced by v9. To remove that
dependency, a private 1.69 MiB source archive was uploaded as
`nandkishorrathod/avcs-step4-v9-source`; it contains 441 tracked Python/config
files, has no credential-pattern hits, and includes source revision
`f05f2b90aef2727492168afe06066b535c07ca48`. Kaggle expanded the uploaded ZIP to
`avcs_source/`, and the launcher now accepts either the expanded tree or the
original ZIP. Kernel version 10, using this source dataset and the verified
Windows corpus with teacher fallback disabled, was submitted and reported
`RUNNING` on the latest status check. Its training/evaluation output is not yet
available; no v10 metric or checkpoint result is asserted here.

## Provenance correction (2026-12-03)

This file's older 8-epoch results below describe the extracted checkpoint with
SHA-256 `857d3816c1c598d97b37300304198873e4c1f9d9893b23704462b66b72694b66`.
They are not the later 3-epoch Kaggle run on commit `3111d19`. The later run's
independent held-out Gate 3 result is 13.50% action accuracy, 24.50% sharp bbox,
and 25.83% subpixel bbox. Its output ZIP has now been downloaded and passed
`ZipFile.testzip()`; the recovered best checkpoint is pinned by SHA-256
`E75FCFB46CC62F109D4A0EB4BAB51AC9C16C10792FEA97D7C642F0DC09576D50`. Do not
attribute the 8-epoch checkpoint or its 66%/42.39%
metrics to that later run. The 8-epoch checkpoint is used only for labeled
local diagnostics, including the 20-sample Showdown report documented in
`docs/PHASE1_EVAL_STATUS.md`.

### Completed three-epoch Stage 2 rerun: recovered checkpoint and logs

The completed dual-T4 run trained with top-8 LoRA and an unfrozen GUI-Actor
pointer, pruning disabled. The dataset partition was 1,644 train samples and 93
validation samples across seven held-out Windows episodes. Epoch 3 was selected
with Windows guard action accuracy 30.65% and macro recall 10.29%; Epoch 1 and
2 guard macro recall was 8.50%. The independent checkpoint-backed Gate 3
evaluation loaded 131 tensors with zero missing or unexpected keys, then failed
at 13.50% action accuracy, 24.50% sharp bbox, and 25.83% subpixel bbox. It had
zero correct `mouse_move`, `right_click`, `double_click`, `drag_start`, and
`stop` samples in its reported held-out slice. Recovered checkpoint metadata
confirms epoch 3, `pointer_frozen=false`, RollingKV and flow-drag enabled,
ShowUI pruning untrained, LoRA 8/rank 16, and disjoint split metadata with 33
training and 7 validation episode IDs. The SHA-256 above identifies this
checkpoint; the full output ZIP CRC check returned no corrupt member.

The same run's 100-sample Showdown diagnostic reported 23% subpixel argmax
strict hits / 29% within 15 px and P50 latency 1,797.18 ms. Its loader reported
131 restored tensors but 22 unexpected keys because that evaluation path did
not instantiate all checkpoint-declared temporal/drag modules. Treat this
Showdown figure as a diagnostic pending a configuration-matched rerun. The
The bundled Gate 3 and Showdown JSON reports are extracted under
`runs/kaggle_step4_current/extracted/`; logs are in
`runs/kaggle_step4_remote/logs/`. A configuration-matched held-out evaluation
and ScreenSpot-Pro run are still needed to reproduce results with this exact
hash. The 3-epoch checkpoint is staged in private Kaggle dataset
`nandkishorrathod/avcs-step4-windows-stage2-checkpoint` (dataset status
`ready`); it is not a public model release. Evaluation kernel version 6 has
been pushed and failed after 454 seconds. Its environment checks, synthetic
loader diagnostic, base model load, and ScreenSpot-Pro download completed;
checkpoint loading did not start because `from kaggle.train_vla_gui_actor`
resolved against Kaggle's installed client package and raised
`ModuleNotFoundError`. This run produced no AVCS checkpoint accuracy or
latency result. The runner now loads the repository helper by explicit file
path, avoiding the installed-package namespace collision; regression tests
cover that import path. Kernel version 7 then failed before setup when its
initial GitHub clone received `fatal: could not read Username` (17.7 seconds);
this is a transient/noninteractive clone failure, not a checkpoint or model
failure. The runner now retries Git clones three times with terminal prompts
disabled. Because repeated worker errors showed the repo could not be fetched
from GitHub, a private 7 MB evaluation-source bundle was created (5,901 files;
ZIP CRC and required paths verified) and attached alongside the private
checkpoint dataset. Kernel version 10 found Kaggle had expanded the uploaded
ZIP into an `avcs_eval_source/` directory instead of exposing the ZIP itself;
version 11 failed on that path mismatch. The runner now accepts both layouts
and validates required paths. Version 13 was cancelled as requested. Version
14 then failed because the source bundle lacked `forge`, imported indirectly
by `avcs.eval.screenspot_pro`. Version 15 then exposed that `avcs.runtime`
imports Python modules under `skills_vault`; the source package import failed
because those code modules had been excluded with vault data. The bundle now
includes `forge` and the vault Python modules while excluding vault JSON/images,
model weights, and screen recordings (422 files; 1.57 MB). ZIP CRC and required
paths pass, and isolated imports of `avcs.eval.screenspot_pro` and `avcs.runtime`
pass locally. Evaluation-only kernel version 16 is running against the new
private dataset version. Local focused tests pass 26/26; this run needs no
Kaggle GitHub secret.

The local Phase 3 overfit checker now hashes any requested checkpoint, fails
closed for missing/unloadable checkpoints, records explicit run metadata, and
separates evaluation episode IDs from the checkpoint's recorded train/validation
IDs. It reports a held-out validation pass only when the evaluated episode set
is exactly contained in the checkpoint's declared disjoint validation split,
the checkpoint loaded, and the evaluation data was not used for training. A
mutable path or filename containing `latest` does not establish freshness;
reports mark freshness unverified unless run provenance proves otherwise.
Focused Phase 3 regression tests pass; this verifier improvement does not
change the completed Kaggle run or its held-out scores.

### Phase 3 evaluator provenance contract (2026-12-03)

`avcs.train.overfit_check` now treats the checkpoint file itself as the
identity of the evaluated model: each report records its resolved path and
SHA-256, plus available run ID, epoch, step, commit, and recorded Windows split
IDs. It hashes before loading and checks the hash again before writing results;
a changed file invalidates the report. A requested missing, unreadable, or
backend-incompatible checkpoint now aborts instead of silently evaluating a
random/dry-run initialization.

Held-out status is fail-closed. The report records checkpoint train and
validation episode IDs, train/validation overlap, evaluated IDs, and
train/evaluation overlap. `held_out_validation_passed` requires a loaded
checkpoint, inference-only execution, nonempty training IDs, zero evaluation
overlap, an explicit `windows_split_disjoint=true` declaration with disjoint
nonempty ID lists, and evaluation of the complete recorded validation episode
set (an arbitrary subset is not labeled a full validation pass). Missing split
evidence or any overlap leaves the status false and lists the blocker. A directory or
filename such as `step4_results_latest` is only a mutable path alias: reports
set `freshness_status=unverified` and `latest_status=not_asserted`; only an
explicit run ID is used as the run label. No latest-run claim is inferred from
an artifact location or modification time.

These checks establish provenance and split integrity, not model quality. The
existing eight-epoch checkpoint remains historical even when stored beneath a
`latest` directory. The later three-epoch Kaggle checkpoint is now locally
recovered and hash-pinned as described above; its original held-out metrics
still need a config-matched rerun to bind the result to that hash.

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
This is a diagnostic, not a Gate 3 pass; no GPU run had been launched at this diagnostic point.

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

A fresh CPU-only dry-run diagnostic trained on `demo_56..59` (IDs `ep_6ce37809a2`, `ep_ccf8123bf0`, `ep_355ecd5bb8`, and `ep_6b1de44f8b`) and saved provenance in both its report and checkpoint. `demo_60` is `ep_595a4dbfb8`; the report verifies no overlap and `evaluation_independence=held_out_episodes`. Training-set metrics were 29.17% action, 41.67% sharp bbox, and 66.67% subpixel bbox (12 spatial samples; same-sample diagnostic). On held-out `demo_60`, action accuracy was 16.67% (4/24, all four correct predictions were `wait`), with 0/14 sharp and 0/14 subpixel bbox hits. Reports: `runs/step4_results_latest/local_gate3_cross_episode_train56_59_seed20261202_600.json` and `runs/step4_results_latest/local_gate3_cross_episode_eval_demo60_seed20261202.json`; checkpoint: `runs/step4_results_latest/local_gate3_cross_episode_train56_59_seed20261202_600.pt`. This uses the synthetic dry-run model, not the actual Step 4 checkpoint, so it does not pass real Gate 3. At this earlier diagnostic point Kaggle GPU training remained parked; the later user-approved run is recorded in the final-result section.


## Corrected follow-on Kaggle runner (prepared before the approved rerun)

The previous Step 4 run froze the pointer and disabled LoRA (`pointer_frozen=true`, `lora_layers=0`, `backbone_lr=0`), so it did not test the planned Stage 2 adaptation. The local runner now defaults to top-8 LoRA (rank 16) plus a trainable pointer, with the trainer's conservative default backbone/pointer-LoRA LR; ShowUI pruning remains off. Legacy frozen mode is explicit and incompatible configurations fail closed.

The trainer now records Windows train/validation episode IDs and their disjointness in each checkpoint. The Kaggle runner reads those IDs and evaluates only matching held-out demo directories from their recording manifests; absent IDs, missing dirs, or overlap abort the final evaluation. `overfit_check` propagates checkpoint train episode IDs into its evaluation report so it can distinguish held-out checkpoint evaluation from in-sample inference. Focused checks: Python compilation passed; combined `tests/test_gui_actor_singlepass.py tests/test_phase3_overfit_check.py tests/test_stage2_wiring.py tests/test_kaggle_step4_runner.py` => **51 passed**.

At the time of this planning note, the user had approved syncing the changes and launching one GPU run. Version 5 was subsequently launched and completed; see the final Kaggle result section above. The attached dataset had 40 demo directories, including `demo_56..60`, so it did not satisfy the separate 500-episode Phase 2 scale gate.

## Kaggle Step 4 run progress (user-supplied log, 2026-12-02)

Version 5 is running on two NVIDIA T4 GPUs using commit `3111d19`, with 40
verified Windows demo directories, 1,644 training samples, and 93 held-out
validation samples across seven held-out episodes. Configuration: 3 epochs,
top-8 LoRA (rank 16), trainable pointer, token pruning off. The model has
3.79B total parameters; 38.36M are trainable (3.15M action heads and 35.21M
LoRA/pointer parameters); original backbone weights remain frozen.

At epoch 1, step 160/413, the user-supplied log reports loss 13.55 (epoch mean
15.41), patch CE 1.28, patch accuracy 32.5% on the latest step / 19.7% epoch
average, coordinate L1 0.018, zero NaN skips, and peak VRAM 8.21 GiB. These
are optimization diagnostics only; no held-out validation or final checkpoint
metrics are available in this snapshot. Gate 3 remains open until the final
held-out report and desktop runtime gates are verified. Kaggle GPU training
was explicitly approved by the user.

### Progress update (user-supplied log, 2026-12-02)

Epoch 1 reached step 380/413. At step 380, loss was 12.4163 and epoch mean
12.9273; patch CE 1.3859 and patch accuracy 17.5% for the latest step / 22.8%
epoch mean; coordinate L1 0.0244; NaN skips 0; step time 6.08s; peak VRAM
8.21 GiB; logged ETA 3.3 minutes. Relative to step 160, epoch-mean loss fell
15.4117 to 12.9273. Patch accuracy remains noisy. This is training telemetry,
not held-out performance; validation and final checkpoint results are pending.

## Latency is a release gate

The roadmap requires end-to-end policy-loop P95 below 350 ms and evaluation of
latency together with pointer/action accuracy, memory, hardware, pixel budget,
and timing boundaries. Current laptop results miss this target: warm Intel GPU
P50/P95 13.33/15.50 seconds on 10 real frames; a separate 112-token reduced
budget result is 2.457/2.677 seconds. These are different protocols and must
not be blended. The active Kaggle training run does not measure inference
latency. No ACE parity claim is supported until both systems are benchmarked
under matching conditions. See `docs/VLA_LATENCY_GATE.md`.

### Kaggle run update: epoch 1 validation and epoch 2 (user-supplied log, 2026-12-02)

Epoch 1 completed all 413 steps in 2,442.74s with total loss 13.1206, train
patch accuracy 24.7%, and no NaN skips. Validation reported strict pointer
accuracy 73.40% (69/94), subpixel 73.40% (69/94), patch accuracy 30.9%, and
loss 20.8513. The separate 10-primitive Windows guard was much weaker:
action accuracy 27.42% (17/62), macro recall 8.50%. The best checkpoint was
updated from epoch 1 using the 8.50% guard score; this is a low score, not a
Gate 3 pass.

The user-supplied log then shows epoch 2 at step 80/413: step loss 9.5323,
epoch mean 8.2498, patch accuracy 40.0% latest / 23.8% epoch mean, coordinate
L1 0.0046, zero NaN skips, peak VRAM 8.21 GiB, and logged ETA 34.0 minutes.
The training loss improvement does not yet establish a Windows action or
held-out task improvement. Await later guard/validation epochs and final
reports before evaluating the checkpoint.

### Kaggle run update: epoch 2 training complete (user-supplied log, 2026-12-02)

Epoch 2 completed 413/413 steps in 2,426.58s: total loss 8.7374, train patch
accuracy 29.5%, raw patch CE 0.8026, raw coordinate L1 0.0096, and zero NaN
skips. Peak VRAM remained 8.21 GiB. Compared with epoch 1, training loss fell
13.1206 to 8.7374 and training patch accuracy rose 24.7% to 29.5%. The supplied
snippet does not include epoch 2 validation or Windows guard metrics; do not
infer generalization from the training trend. Await validation before judging
whether the epoch-1 checkpoint (guard score 8.50%) is superseded.

### Pasted log continuation: epoch 2 validation and epoch 3 training (2026-12-02)

The attached log continues past the prior snapshot. Epoch 2 validation: strict
pointer 74.47% (70/94), subpixel 73.40% (69/94), patch accuracy 30.9%, loss
22.0396. Windows 10-primitive guard did not improve: action accuracy remained
27.42% (17/62), macro recall 8.50%; the best checkpoint was updated from epoch
2 with the same guard score. Thus pointer validation is roughly stable, while
the Windows action guard remains poor.

Epoch 3 training has now completed 413/413 steps: total loss 7.0064, train
patch accuracy 33.7%, raw patch CE 0.5838, raw coordinate L1 0.0060, zero NaN
skips, and peak VRAM 8.21 GiB. This snippet ends before epoch 3 validation,
Windows guard, Showdown evaluation, and artifact packaging. The run is not yet
fully audited; await those results before selecting or deploying a checkpoint.

### Final Kaggle run result (kernel COMPLETE; final log fetched 2026-12-02)

The Kaggle kernel status is `COMPLETE`. Full remote log was fetched through the
Kaggle output API without downloading the large artifact. Epoch 3 validation:
strict pointer 73.40% (69/94), subpixel 71.28% (67/94), patch accuracy 29.8%,
loss 21.5748. The Windows 10-primitive guard reached action accuracy 30.65%
(19/62), macro recall 10.29%; this is a small gain over epochs 1-2 (27.42% /
8.50%), but remains far below reliable multi-step operation. Best checkpoint
was updated from epoch 3 at guard score 10.29%.

The final sequential Gate 3 overfit evaluation reports **FAIL**: action
accuracy 13.50% (macro 13.54%), sharp bbox 24.50%, subpixel bbox 25.83%.
Primitive results include left click 25% (5/20), right click 0/1, double click
0/2, mouse_move 0/125, drag_start 0/3, scroll 1/3, wait 21/42, and stop 0/4.
Payload sample counts are too small to establish scroll/drag/HID reliability.

On the 100-sample held-out Showdown evaluation, subpixel argmax was 23/100
(23.00%, Wilson 95% CI 15.84-32.15%), 15px hit rate 29%; sharpened centroid
21% (28% within 15px), soft centroid 10% (14% within 15px). Latency was
1,806.77 ms per step (P50 1,797.18 ms, P90 1,867.32 ms). The 65% pointer gate
is pending/failed. Training loss improved across epochs, but did not translate
to acceptable action or pointer metrics. Do not use this checkpoint for live
autonomous actuation; Gate 3 remains open.

Artifact caveat: the Kaggle kernel output ZIP is about 572 MB. Two direct
Kaggle CLI downloads ended with `IncompleteRead`; the local ZIP is incomplete
and must not be treated as valid. The full Kaggle execution log was retrieved
successfully and contains the final evaluation above. The model checkpoint and
ZIP CRC have not yet been locally verified.

## Follow-up root-cause audit: held-out guard truncation (2026-12-02)

Fetched the standalone Kaggle `step4_eval_windows.log` and
`step4_eval_showdown_100.log`, avoiding the ~572 MB ZIP. This confirms the
previous final metrics. A checkpoint-selection flaw was found in
`kaggle/train_vla_gui_actor.py`: the epoch guard accumulated whole validation
episodes only while the total stayed at or below 64 steps. If an episode
crossed the cap, it skipped that whole episode, making guard coverage depend
on episode ordering. In this run, the dataset split had 93 held-out Windows
samples across 7 episodes, but the guard evaluated only 62. This can omit
classes and makes the 10-primitive macro recall/checkpoint choice unreliable.
The post-training evaluator separately loaded up to 200 steps, so its metrics
were not the same slice as the epoch guard.

Fixed the guard to evaluate every held-out Windows sample, sorted by episode
and chronological step. It now logs the number of episodes and exact step
count. Added a regression test for complete coverage and temporal ordering:
`tests/test_train_vla_gui_actor_preflight.py::test_windows_guard_evaluates_all_held_out_steps_in_temporal_order`
passes (1 passed); `py_compile` and `git diff --check` pass.

This corrects future validation/checkpoint selection only. It cannot change
this completed run's checkpoint, retroactively repair the reported 10.29%
macro recall, or make Gate 3 pass. Do not launch another GPU run without fresh
explicit approval; next evidence should use the corrected full-coverage guard
and log per-class support/confusion alongside the independent episode-level
report.

## Stage 2 follow-up: preserve temporal order with grounding replay

A deeper code-path check found that `build_mixed_train_val(..., sequential_episodes=True)` split Windows episodes correctly but then passed their training rows through round-robin action-class sampling and a shuffle. That invalidates RollingKVMemory's temporal inputs (and can present future steps before past steps) whenever Stage-1 grounding data is mixed in. The current completed run used pure LeRobot data, so this specific mixed-mode defect did not cause its failure; it would have broken the planned grounding-replay follow-up.

Fixed mixed sequential sampling to repeat complete episodes, keep each episode chronological, assign replay cycles distinct episode IDs, and keep class shuffling off for Windows sequences. Sequential mode now also applies the capped square-root action weights to Windows samples even when grounding replay is present. The Kaggle runner now defaults to a bounded 1,200-sample ShowUI Desktop grounding replay with a 0.40 Windows mix; setting `AVCS_STEP4_GROUNDING_REPLAY_SAMPLES=0` retains Windows-only mode. This is intended to reduce catastrophic pointer forgetting while preserving stateful training order. It has not been trained or benchmarked yet; HF data access/license/config and resulting generalization must be verified in the next authorized run.

Regression coverage: mixed-mode per-episode chronological order, disjoint whole-episode validation, guard full coverage/order, and runner replay defaults/opt-out. Focused command => **8 passed**. Both Kaggle scripts compile and `git diff --check` passes. These fixes have not been GPU-trained; the prior one-run approval has been used.

### Replay-source and future guard contract verification

Verified the new default replay source against the implementation: `mixed`
mode ingests the configured Windows LeRobot directories plus
`showlab/ShowUI-desktop` and OS-Atlas under the repo's fail-closed
`DATA_PROVENANCE.yaml` gate. Grounding rows carry `action_loss_mask=0` and
`spatial_loss_mask=1`, so they preserve the pointer objective without teaching
an artificial `left_click` action label. The Stage 2 trainer now reports
per-class correct/support counts with every full-coverage Windows guard score,
so absent/rare action support is visible rather than hidden in one macro number.
Focused tests remain **8 passed**, both runner/trainer compile, and whitespace
validation passes. No remote training was launched.

## Grounding validation split edge-case fix

The mixed replay audit found a second data-integrity edge case in
`GroundingDataset.split_train_val`: with exactly one unique screenshot, it split
annotation rows across train and validation; when every screenshot group was
larger than the target validation budget, its fallback also sliced rows from a
screenshot. Both paths violated the method's screenshot-level split contract.
The splitter now keeps a single-image corpus entirely in train (no independent
validation is claimed) and, when multiple oversized groups exist, holds out the
smallest whole screenshot even if that exceeds the nominal ratio. Regression
tests cover both cases and the existing skewed 151-image case. Focused data,
runner, and sequential-replay checks: **8 passed**; compilation and diff checks
pass. This prevents grounding-image leakage in the planned replay run; it does
not replace Windows episode holdout or prove model performance.

## Grounding replay fail-closed ingestion gate

The HF clean-corpus iterator intentionally catches source/network errors and
continues, which could leave a nonempty Windows dataset and silently skip the
requested replay. The Stage 4 runner now requires at least 600 ingested
non-Windows grounding annotations across at least 50 unique screenshots before
DDP/GPU initialization (bounded automatically if a smaller replay is configured).
If the source is unavailable, the run aborts with observed counts instead of
repeating Windows-only training. The check is configurable through
`--min-grounding-replay-samples`; explicit Windows-only mode sets it to zero.
Coverage-gate, replay config, screenshot split, and episode chronology tests:
**8 passed**. Compilation and diff checks pass. This is a launch preflight,
not evidence of model improvement; another GPU launch still needs new explicit
approval.

## Full local regression verification after replay and split gates

The complete affected policy/training suites pass: `tests/test_gui_actor_singlepass.py`,
`tests/test_kaggle_step4_runner.py`, and `tests/test_train_vla_gui_actor_preflight.py`
=> **69 passed in 47.05s**. Stage 2 wiring and native recorder/LeRobot schema
suites (`tests/test_stage2_wiring.py`, `tests/test_phase2_native_recorder.py`)
=> **39 passed in 11.15s**. Both Kaggle entrypoints compile and `git diff --check`
passes. These are local code/data-contract results only; no new Kaggle training
run or runtime performance claim is included.

Latest rerun after the grounding replay fail-closed check and screenshot-split fallback changes: affected VLA/trainer suites **69 passed in 43.38s**. Both Kaggle scripts compile and `git diff --check` passes.

## Current-turn follow-up: artifact, safety, and pruning parity

Revalidated the local OpenVINO bundle on 2026-12-02: the 3,241,517,004-byte ZIP
has 12 entries and `ZipFile.testzip()` reports no CRC failure. Each of its 11
file members byte-matches the extracted files by SHA-256. The ZIP SHA-256 is
`5af107b63fe9f2fc051b051edf46039839631eb53b4a5585191436c5d0784395`. This
does not change the older checkpoint's pointer failures or 13.3-second iGPU
P50 latency; see `docs/VLA_LATENCY_GATE.md` for the scoped n=20 Showdown and
30-frame Windows replay numbers.

Fixed two local wiring defects found during review. Live non-point actions now
reject NaN/infinite confidence before the capability kernel, which previously
could let NaN bypass a less-than threshold comparison. Training-time ShowUI
pruning now receives the same supplied cursor coordinates as inference; a
regression compares selected token indices in training and inference for the
same frame/cursor. The pruner stays disabled in the Step 4 runner, and no
pruner-training GPU run was started. The decoder audit also confirmed the
current PyTorch `type_text` burst uses instruction text only; it is not yet
screen-conditioned, and the OpenVINO export still lacks LM-head/KV decode
artifacts. `docs/STAGE2_WIRING.md` now states this boundary.

Verification: the full affected set (`test_gui_actor_singlepass`, runner,
trainer preflight, Stage 2 wiring, recorder, SDK live agent, and capability
kernel) passes **154 tests in 51.93s** using a workspace-local pytest temp
directory. The same set first hit a Windows PyTorch FileStore permission error
under the sandbox-managed temp path; the isolated failing test passed when
rerun with `--basetemp=runs/pytest_tmp`. No Kaggle run or push was started.


## Runner option ownership cleanup

Removed positional slicing of replay CLI arguments. The dataset source is now owned by the main command construction, and the replay helper emits only replay-specific flags. This makes mixed/Windows-only selection explicit and covered by `tests/test_kaggle_step4_runner.py`. Latest focused VLA/trainer suite: **69 passed in 42.31s**; both Kaggle entrypoints compile and `git diff --check` passes. No push or remote run was started.

## Recorder Gate 2 and local demo inventory audit

Audited the local recording tree with the LeRobot v3 loader without decoding video frames. It contains 60 demo directories: 54 have both Parquet and MP4, six are incomplete, and 55 episode shards load to 4,389 rows. `demo_13` has two episode shards (91 rows total) while its root manifest says 46, so old single-session manifests cannot be trusted as a complete dataset index. Of the 55 loaded episodes, 0 meet the strict `<5 ms` synchronization gate and 40 meet the previous `<=25 ms` diagnostic threshold; the median per-episode P95 is 18.78 ms and the maximum is 533.65 ms. The 40 episodes selected for the prior Kaggle upload are exactly those 40 under the 25 ms diagnostic gate. Their labels include only six `stop` events, so stop behavior remains weakly represented. These are local audit findings, not a claim that the demos pass Gate 2.

The recorder defaults now match the strict collection target: 240 Hz polling and a 5 ms synchronization threshold. Smoke-test and recording CLI paths return a failure status when the strict Gate 2 QA does not pass, while keeping the captured episode for diagnosis. The root manifest now stores a schema-versioned episode index, aggregate episode/step counts, a dataset-wide Gate 2 boolean, and a conservative maximum of per-episode P95 values; writes use a temporary file plus atomic replace. This prevents future appends from silently hiding earlier episodes, including when upgrading a legacy single-session manifest.

The synthetic recorder smoke check on Python 3.14 passed its strict QA: `pass_rate=1.00`, capture rate 201.2 FPS, and 2.00 ms atomic and P95 sync error (6 cleaned rows). This validates recorder plumbing only; it is not live Windows capture evidence. The real corpus still fails the strict `<5 ms` Gate 2 and must be re-recorded with the corrected settings before scaling or training.

## Roadmap Gate 2 admission aligned with Stage 2 and Gate 3

A final cross-check found that Kaggle's LeRobot ingestion and the Gate 3
trajectory coverage audit still admitted episodes at the generic 25 ms
freshness budget. This contradicted the roadmap's strict `<5 ms` P95 Gate 2 for
Golden human episodes. Both admission paths now require the explicit
`sync_within_5ms` result in addition to the other QA checks; exactly 5.0 ms is
rejected. The generic 25 ms freshness figure remains a diagnostic and does not
qualify a Golden episode. Regression coverage verifies an 8 ms episode is
quarantined even though it was within the old 25 ms threshold. Current local
recordings remain ineligible: the audited corpus had 0/55 episodes under the
strict gate, so fresh qualifying Windows demonstrations are still required.

## Synthetic Gate 2 runner scope correction

The existing `run_phase2_gate2()` harness generated synthetic episodes and
measured 256x256 CPU loading, but exposed that result as `gate2_passed`. That
was broader than its evidence and could falsely close the roadmap gate. The
report now keeps `synthetic_diagnostic_passed` separate and always leaves the
roadmap Gate 2 open from this synthetic-only path; it explicitly records the
missing real Golden audit, recorder CPU overhead measurement, and target-GPU
1080p compressed-shard throughput. The loader telemetry now names its CPU
execution and 256x256 resolution. Regression coverage asserts that synthetic
plumbing can pass while the actual roadmap gate remains open.

Live recording sessions now measure process CPU time over the capture interval
and normalize it by the host's logical processor count (`process_cpu_s /
wall_s / logical_cpu_count * 100`). The metric is saved in every session's
return value and recording manifest. `--record` now fails episode admission if
sync is not strictly below 5 ms, CPU overhead is not finite, or normalized
recorder CPU is at least 2%. Synthetic smoke prints the CPU estimate only; it
does not assert the real Windows CPU budget. This adds episode-level telemetry,
not proof of the full Gate 2 corpus or target-GPU decode requirements.

Recorder CPU telemetry was refined after the synthetic smoke run stopped after
about 30 ms: it reports the measurement window and marks windows under five
seconds unreliable. The `<2%` CPU budget remains open until a sustained live
Windows capture benchmark is measured; short single-episode values are
informational and do not decide dataset admission.

## Sustained synthetic recorder and backend-selection audit

Ran no-file, 6-second recorder sessions with the synthetic backend to validate
CPU telemetry over a reliable-length window. At a 240 Hz target, two runs
reported 9.32% / 9.38% total logical CPU capacity and 5.40 ms / 7.51 ms sync
P95; a 500 Hz run reported 9.39% CPU and 9.53 ms sync P95. All missed the strict
limits. These numbers measure the synthetic adapter only; its RGB generation
and JPEG path are not WGC/DXGI/MSS, so they do not establish live Windows
performance. Raising polling from 240 to 500 Hz did not improve this synthetic
result; keep the setting provisional pending a sustained real-backend capture
benchmark.

Backend review found that `select_capture_backend()` already opened native
adapters, then `ZeroLagWindowsRecorder` opened them a second time for `auto`.
That duplicate open is removed. Also, `auto` could silently return the
synthetic adapter when all native backends failed, allowing a live recording
command to save synthetic frames under a desktop-task label. `--record` now
fails before capture in that case; synthetic capture remains available when
explicitly requested for diagnostics. Regression checks cover one native open
and fail-closed auto fallback. Recorder suite: **23 passed**; compile and diff
checks pass.

## Gate 3 evaluation provenance hardening

`avcs/train/overfit_check.py` now records the evaluated QA-eligible episode IDs,
the checkpoint SHA-256, and any embedded run ID/epoch/step/commit metadata. A
checkpoint filename is never treated as evidence that it belongs to the latest
training run: if its payload has no run identifier, the report says
`unspecified_run`. Held-out validation is marked passed only for an actually
loaded checkpoint evaluated without optimizer training, with non-empty recorded
checkpoint training episode IDs and zero overlap with the evaluated episode
IDs. Missing IDs, overlap, training on the evaluation data, or a checkpoint
that was not loaded produces explicit blockers. Overfit/memorization metrics
remain labeled separately; this provenance status does not relabel an overfit
run as held-out validation.

Regression coverage verifies both sides: a synthetic checkpoint trained on a
distinct episode is hash-pinned and eligible as a held-out *diagnostic*, while
same-episode overfit and dry-run initialization cannot claim held-out status.
This does not establish Step 4 model performance or validate the artifact from
the latest Kaggle run; that checkpoint still requires verified artifact
retrieval and matching hash/run metadata before it can be called the latest.

## Cross-gate audit fixes (2026-12-03)

An independent review found the trainer writes `windows_episode_split_disjoint`
while the Gate 3 checker previously recognized only `windows_split_disjoint`.
The checker now accepts the trainer's emitted key and records the claim, while
still requiring non-empty train/validation IDs with no overlap and exact
evaluation coverage of the declared validation episodes. Checkpoint-backed
inference evaluation now ensures the capped sample set covers every eligible
episode, and fails clearly if `max_samples` cannot do so.

The capture-only CLI now fails if a sequence-aware backend returns samples but
no fresh frame sequences. Repeated recorder-session manifests now store
episode-level entries without recursively copying earlier `episode_records`.

Full Phase 1 evaluation is also fail-closed when genuine benchmark assets are
missing: only explicit `--smoke` mode may use synthetic fixtures. The local
ScreenSpot-Pro and OSWorld-Verified assets/VM remain absent, so Gate 1 remains
open. The OSWorld runner still uses its deterministic mock environment; a real
VM adapter and official task verifier must be connected even after assets are
provided. Regression evidence for these corrections: 46 Phase 2/3 tests passed;
the added evaluation-coverage tests passed (2/2), and the full Gate 1 preflight
plus explicit smoke tests passed (2/2).

## Configuration-matched Step 4 checkpoint ScreenSpot-Pro result (kernel v16)

The private source bundle was updated to include the Python modules required by
the `avcs.eval` import chain while excluding runtime vault data. Kernel v16
completed on Tesla T4 and evaluated the recovered Stage 2 checkpoint against
250 stratified real ScreenSpot-Pro samples. The checkpoint SHA-256 was
`e75fcfb46cc62f109d4a0eb4bab51ac9c16c10792fea97d7c642f0dc09576d50`, matching
the recovered artifact. It loaded 131 tensors, restored the trainable pointer,
and kept token pruning off. Results: **4/250 strict hits (1.6%)**, **8/250
within 15 px (3.2%)**, small-icon recall **0/38**, median center error 642.12
px. Per-frame VLA model-call latency was P50/P95/P99 **1,691.8 / 1,794.7 /
1,878.5 ms**; peak VRAM 7,812.02 MB; model load 76.79 s; `generate_calls=0`.
This does not pass Gate 1. The lightweight profiler output in the same run
(warm P95 42.188 ms) is a separate lightweight policy benchmark, not 3B model
latency.

This kernel did not execute the Windows Gate 3 evaluator. The separate Stage 2
held-out report remains 13.50% action accuracy, 24.50% sharp bbox, and 25.83%
subpixel bbox. A full 557-sample Showdown evaluation with the exact Step 4
checkpoint topology and a real OSWorld VM/verifier remain outstanding.
Artifacts: `runs/kaggle_gate1_gate3_kernel/v16_output/cloud_gpu_results/phase1_screenspot_pro_cuda_summary.json`
and `runs/kaggle_gate1_gate3_kernel/v16_output/avcs_cloud_gpu_results.zip`
(ZIP CRC verified).

## Configuration-matched full evaluation result (Kaggle kernel v19)

Kaggle kernel `nandkishorrathod/avcs-gate1-gate3-cloud-gpu` v19 completed Tasks
1–4 on Tesla T4 FP16 with checkpoint SHA-256
`e75fcfb46cc62f109d4a0eb4bab51ac9c16c10792fea97d7c642f0dc09576d50` (epoch 3,
131 tensors restored with exact Stage 2 LoRA, RollingKV, flow-drag, and
trainable pointer topology; token pruning off; `max_pixels=1003520`;
`generate_calls=0`), then failed closed on Task 5:

- **Full `generalagents/showdown-clicks-dev` (557/557 samples, `phase1_showdown_step4_cuda.json`):**
  `subpixel_argmax` **110/557 strict hits (19.75%; Wilson 95% CI 16.65–23.26%)**,
  **29.08%** within 15 px (`pass_gate_65_pct: false`); `sharpened_centroid`
  **108/557 (19.39%)**; `soft_centroid` **71/557 (12.75%)**. Latency: mean
  **1,794.21 ms**, P50 **1,796.52 ms**, P90 **1,847.95 ms** (elapsed
  `1,246.75 s`). This full run confirms the 3-epoch checkpoint performs far
  below Gate 1 (65%) and below the older 8-epoch `857d3816...` checkpoint
  (50.81% strict / 61.76% @ 15 px on OpenVINO Intel GPU).
- **ScreenSpot-Pro isolated subprocess (250/250 samples, `phase1_screenspot_pro_cuda_summary.json`):**
  **4/250 strict hits (1.6%)**, **8/250 within 15 px (3.2%)**, small-icon
  recall **0/38**, median center L2 **642.12 px**, P50/P95/P99
  **1,787.0 / 1,893.3 / 1,945.5 ms**, peak CUDA VRAM **7,696.07 MB**, model
  load **92.99 s**.
- **Task 5 Windows Gate 3 re-evaluation (fail-closed `<5 ms` Golden sync check):**
  Aborted cleanly with `RuntimeError: Fail-closed Gate 3: No valid LeRobot v3 episodes found`
  across the 7 held-out validation episodes (`demo_17, 18, 22, 38, 56, 57, 59`).
  Local audit confirms 0/40 episodes in `runs/kaggle_windows_35_dataset` pass
  the hardened `<5.0 ms` Golden sync check (their P95 sync errors are
  `9.99–23.94 ms`; the 7 validation episodes measure `9.99–19.70 ms`, which
  pass `<=25 ms` operational freshness only).
- **Runner hardening after v19:** HuggingFace/Showdown caches in
  `kaggle/run_gate1_gate3_cloud_gpu.py` were moved from `/kaggle/working/` to
  `/tmp/` so cache lock files do not break `kaggle kernels output`, and result
  ZIP bundling was wrapped in `finally` so Tasks 1–4 artifacts always bundle cleanly.

## Stage 2 trainer corrections (2026-12-04)

The mixed sequential training path now inserts grounding examples only between complete Windows episode blocks. Windows rows within each block stay chronological and contiguous for `RollingMemoryState`; the interleaver rejects a Windows episode ID that reappears after another block. Non-sequential training retains row-level mixing.

The Step 4 runner now defaults to 50 pretrained pointer/LoRA warmup optimizer steps and a backbone/pointer LoRA learning rate of `0.1 * heads_lr` (`3e-5` at the default `3e-4` head LR). `AVCS_STEP4_HEAD_WARMUP_STEPS` and `AVCS_STEP4_BACKBONE_LR` remain configurable. These safeguards address the Stage 2 forgetting risk; they do not prove accuracy recovery. Targeted regression tests cover episode contiguity, invalid split blocks, default optimizer settings, and overrides. No Kaggle GPU training was launched for this change.

## Evaluation integrity corrections (2026-12-04)

Stage 3 checkpoint selection no longer prefers per-epoch Showdown-Clicks-Dev
performance. The benchmark can remain enabled as development telemetry, but
only held-out Windows validation metrics (or the training validation fallback)
select a checkpoint. The Showdown evaluator reports incomplete image coverage
explicitly and never calls this development-set run a confirmatory Gate 1 pass.
Confirmatory Gate 1 evidence requires a separate, locked test set and complete
sample coverage. The auxiliary VLA dataset prep tool now fails if its configured
held-out manifest or any referenced frame is missing, hashes held-out image
bytes, and splits by source image, preventing multiple annotations from the
same frame crossing train/validation. The local Showdown manifest has 557/557
frames available. No cloud training run was launched.

The main Stage 3 trainer also now records ingested sample counts by source,
explicit synthetic sample count, and the limitation that it performs no
held-out image fingerprint check. Its production launcher passes
`--fail-closed`; the fallback remains available for explicit offline/test
paths and is tagged `source=synthetic` if used. Thus metadata-marker filtering
is no longer described as proof of zero image-level contamination. The
Showdown evaluator binds AVCS and GUI-Actor reports to the checkpoint file's
SHA-256 and labels its per-sample model-call timing scope separately from the
captured-frame-to-action full loop.

## Mixed episode continuity and temporal-memory scope (2026-12-04)

The current checkout is `8068290` (remote branch `forge-bounded-agency`), not
the `7f4f854` revision cited by the follow-up audit. The mixed sequential
builder interleaves grounding rows only between complete chronological Windows
episode blocks and rejects reappearing IDs. Its regression test now also
exercises the training-loop episode-memory reset helper, verifies history grows
through all four steps, and checks episode blocks remain contiguous in each DDP
shard.

Architecture naming correction: `RollingKVMemory` is a compatibility-era name
for pooled temporal summary memory, not transformer KV-cache reuse. The Qwen
forward path uses `use_cache=False`; its backbone recomputes every frame. The
summary module averages retained summaries, the temporal residual averages its
recent summaries, and `action_history` is currently unused. Previous action
embeddings are handled separately. True transformer KV-cache reuse remains a
roadmap gap; no latency or quality claim is made for it.

## Real-corpus Step 4 retry (Kaggle kernel v11)

Kernel `nandkishorrathod/avcs-step-4-windows-stage-2-real-corpus-v9` version 10
stopped before training because the mounted private source bundle did not
contain root `DATA_PROVENANCE.yaml`; no epoch or checkpoint was produced. The
private source dataset was versioned with the missing file and kernel version
11 was pushed against the same dataset slug. The latest status check shows
`KernelWorkerStatus.ERROR`. The downloaded `step4_train.log` confirms no
optimizer step or checkpoint was produced. Rank 0 attempted to use the default
cache under the read-only source mount; rank 1 timed out after 7,200 s waiting
for `/kaggle/input/avcs-step4-v9-source/avcs_source/data/cache/`
`cache_desktop_clean_v1_aspect_1200_max12.pt.done`. The runner now passes the
cache explicitly as `/kaggle/working/avcs_step4_cache` (configurable through
`AVCS_STEP4_CACHE_DIR`) so both DDP workers use writable shared storage. The
trainer also emits periodic fingerprint progress and uses Pillow's
`get_flattened_data()` where available. Tests and kernel relaunch are pending;
the failed v11 run is not a training result.

Local source bundle audit: `runs/avcs-step4-v9-source/avcs_source.zip`, 454
members, 1,997,339 bytes, SHA-256
`d46f756dcfe6407f9eed5c87538f52b0d63f526cee53a8eff7d736bf25a6d144`,
`ZipFile.testzip() == None`, and includes
`avcs_source/DATA_PROVENANCE.yaml`. Its `SOURCE_REVISION` is
`f05f2b90aef2727492168afe06066b535c07ca48`; SHA-256 checks for
`kaggle/run_step4_windows_stage2.py`, `kaggle/train_vla_gui_actor.py`, and
`avcs/models/gui_actor_singlepass.py` matched the current local checkout.
The Kaggle dataset file listing also showed `avcs_source/DATA_PROVENANCE.yaml`
(1,424 bytes). Record training configuration, checkpoint hash, evaluation
coverage, and latency only after v11 output is retrieved and audited.
