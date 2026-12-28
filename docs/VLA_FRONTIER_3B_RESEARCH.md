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

### Latest Completed Kaggle Run (Dec 27 `v7`: QA-Clean 122-ep + `POINTER-ANCHOR-KL` + `STP-AUX` + `MASKED-LOSS-NORM`)
- Kernel: `nandkishorrathod/avcs-step-4-windows-stage-2-v7` (`2× T4`, private, **`COMPLETE`**, `checkpoint sha256=4afc3953cc93b625357e528c0547368a748c13b9bb49c3df3888ec4261b438b9`, `131` tensors — **no `action_context_fusion`**, Epoch 3 selected by `guard_score_mode=macro_recall` `29.85%`).
- **Split caveat (NOT apples-to-apples with P4/P5 `821`-step eval):** `18` held-out Windows episodes (`947` full eval steps, `12/18` overlap with P4/P5's `17` pinned val episodes; `122`-ep `avcs-win11-v7-qa-clean` corpus, `2,400` replay across `371` unique screens — `ShowUI +1,192` / `100` unique, `OS-Atlas macOS +604`, `Linux +604`; `exact_sha256=0`, `dhash_exact=25`, `dhash_near_val=92`).
- Config diffs vs P5: **`POINTER-ANCHOR-KL` (`2,000` cached base pointer dists, `w=0.25`, `48 min` overhead)**, `exclude_mouse_move_spatial_loss=False`, `mouse_move_cap=3` (`309/43`), `guard_score_mode=macro_recall`, `STP-AUX w=0.25` (DDP-synced), `MASKED-LOSS-NORM` (`action=1.978×`, `spatial=1.488×`), `temporal_residual_decay=0.6`.
- **Windows `1920×1200` clicks+drag (`n=59`, `rolling_kv=True`, `motor` prior):** **`57/59 (96.6%, P50=10.2 px)`** (`left_click 33/34, P50=9.1`, `right_click 3/3, P50=16.6`, `double_click 12/12, P50=11.7`, `drag_start 9/10, P50=10.3, max=1,326.0`; `mouse_move 161/703 = 22.9%`).
- **Showdown-100 Dev (`1,003,520 px`, `2,034.55 ms` P50, NOT confirmatory — full `Showdown-557` PENDING!):** `subpixel_argmax` **`74.00%` (`[64.63%, 81.60%]`, `78.00% @15px`)**, `ms_region_center` `70.00%`, `sharpened=63.00%`, `soft=49.00%`.
- **Windows `947`-step action heads (rare classes surged, `mouse_move` starved!):** `action_type_acc_pct=16.90%` (`mouse_move 93/703 = 13.23%`), `macro_action_recall_pct=27.67%`, **`interaction=36/102 (35.29%, predicted_wait=34)`** — `left_click 14/34 (41.2%)`, **`right_click 2/3 (66.7%)`**, **`double_click 3/12 (25.0%)`**, **`scroll 6/15 (40.0%)`**, `type_text 11/16 (68.8%)`, `wait 31/142 (21.8%)`, `drag_start 0/10`, `hotkey 0/7`, `stop 0/5`; payloads `scroll_l1=0.3111`, `drag_wp=0.1642`, `drag_ep=0.2274`, `hid/mod=85.71%` (`n=7`, tiny sample).
- Artifacts: `runs/kaggle_v7_results/`.

### Completed Kaggle Run (Priority 5 v3 / `v8`: `5,000`-Row Replay + `STP-AUX` + `MASKED-LOSS-NORM` + `temporal_residual_decay=0.6`)
- Kernel: `nandkishorrathod1/avcs-v6-stp-norm-ab-train` v3 (`2× T4`, private, **`COMPLETE`**, `22,858 s / 6h 21m`, `checkpoint sha256=b00dce095c6cf8bf1ffa67aa6fd0eb09aa30e9c8557cade7acb068d1df782ac1`, `145` tensors, Epoch 3 selected by `balanced_wilson=37.16%`, `NaN_skips=0`, `/kaggle/working` free `18.33 GiB`).
- Exact matched A/B vs Priority 4 (`2d8a8d06`): `avcs-v2-source` `v8` (`1dcd775b...`, DDP-synced `STP-AUX w=0.25`, decoupled `MASKED-LOSS-NORM` `action=2.611× / spatial=1.464×`, `temporal_residual_decay=0.6`, fixed `LambdaLR` init order). Confirmed `ShowUI-desktop` literally has **`101` unique desktop screens** (`+303` samples, `skipped_cap=7,193`, zero errors).
- **Windows `1920×1200` clicks+drag (`n=53`, `rolling_kv=True`, `motor` prior):** **`52/53 (98.1%, P50=9.6 px)`** (`left_click 36/36`, `right_click 3/3`, `double_click 5/5`, `drag_start 8/9, max=1,106.5 px`; `mouse_move 110/576`).
- **Showdown-100 Dev (`1,003,520 px`, `1,572.43 ms` P50, NOT confirmatory):** **`76.00%` `subpixel` / `75.00%` `ms_region`** (overstated tail `56.46%` / `57.11%`).
- **Full Showdown-557 (`1,003,520 px`, `0` skipped, T4 P50 `1,579.72 ms` — fastest T4 eval so far!):**
  - `subpixel_argmax`: **`334/557 (59.96%, [55.84%, 63.95%], 68.04% @15px)`** (`+2` vs P4, McNemar `p=0.7539`).
  - `ms_region_center`: **`336/557 (60.32%, [56.20%, 64.30%], 69.30% @15px)`** (`+5` vs P4 `331/557`, McNemar `p=0.2668`; **still `-18` hits vs WiSE-FT `α=0.50` `354/557`, paired `both=318, W_only=36, P5_only=18`, McNemar `p=0.0198`!**).
  - `sharpened=54.22% (70.02% @15px)` · `soft=50.63%`.
- **Windows `821`-step action heads:** `action_type_acc_pct=67.24%` (`+0.25` vs P4), `macro=20.71%` (flat vs P4 `20.73%`), `interaction=19/105 (18.10%, predicted_wait=27)` (`left_click 3→7/36`, `hotkey 2→0/22`, `wait 32→28`, `mouse_move 505/576`, `type_text 12/15`, `rc/dc/ds/sc/stop=0`); **`scroll_delta_l1=0.2482` (new best!)**, `drag_wp=0.1570`, `drag_ep=0.2185`, `hid/mod=40.91%`.
- **Takeaway:** Even with `1,853` replay screens + `STP-AUX` + `MASKED-LOSS-NORM`, unfrozen LoRA+pointer training on Windows still drifts significantly below `WiSE-FT α=0.50` on `Showdown-557` (`p=0.0198`), and `Patch CE` (`69.5%`) still dominates shared features over action classification. Next high-leverage GPU checks: (1) full `Showdown-557` eval on `v7` (`4afc3953`, `POINTER-ANCHOR-KL`, `~20 min`) and (2) `WiSE-FT` blend + frozen-pointer `effective c8` action calibration on `P5` (`b00dce09`) / `v7`.
- Artifacts: `runs/kaggle_nkr1_v6_stp_norm_ab_results/`.

### Prior Completed Kaggle Run (Priority 4: `5,000`-Row Balanced OS-Atlas + ShowUI Replay, `v5` Control)
- Kernel: `nandkishorrathod1/avcs-priority4-replay5k-train` (`2× T4`, private, **`COMPLETE`**, `25,822 s / 7h 10m`, `checkpoint sha256=2d8a8d06703252b84b29020a396853dba9bdfa5e66765aef3e51bc8e66c39c45`, `145` tensors, Epoch 3 selected by `balanced_wilson=37.12%`).
- Source bundle: `avcs-v2-source` `v5` (`c5ed2bef...`). Replay gate: `5,000` samples across **`1,853` unique screens** (`+303` `ShowUI-desktop`, `+2,349` `OS-Atlas macOS`, `+2,348` `OS-Atlas Linux`, `max_elements_per_image=3`; `exact_sha256=0`, `dhash_exact=49`, `dhash_near_val=155`), `windows_mix_ratio=0.35` (`2,793/7,293 = 38.3%` Windows train), `3` epochs (`1,829` steps/ep, `3.70 s/step`, `NaN_skips=0`, Peak VRAM `8.24 GiB`, `/kaggle/working` free `18.34 GiB`). `--normalize-masked-loss` was **OFF** (clean control for `v6`).
- **Windows `1920×1200` clicks+drag (`n=53`, `rolling_kv=True`, `motor` prior):** **`52/53 (98.1%, P50=9.6 px)`** (`left_click 36/36, P50=8.9 px`, `right_click 3/3, P50=9.6 px`, `double_click 5/5, P50=13.7 px`, `drag_start 8/9, P50=12.9 px, max=1,101.7 px`; excluded `mouse_move 107/576 = 18.6%, P50=104.9 px`).
- **Showdown-100 Dev (`1,003,520 px`, `1,762.56 ms` P50, NOT confirmatory):** **`73.00%`** (`subpixel_argmax` = `ms_region_center`, `81.00% @15px`, matches Base 3B — **again overstated remaining `457` samples: `259/457 = 56.67%`!**).
- **Full Showdown-557 (`1,003,520 px`, `0` skipped, T4 P50 `1,761.35 ms`):**
  - `subpixel_argmax`: **`332/557 (59.61%, [55.48%, 63.60%], 67.15% @15px)`** (`+2` hits vs Job B `59.25%`).
  - `ms_region_center`: **`331/557 (59.43%, [55.30%, 63.43%], 67.86% @15px)`** (`-2` hits vs Job B `59.78%`, **`-23` hits vs WiSE-FT `α=0.50` `63.55%`**).
  - `sharpened (T=0.05)`: `302/557 (54.22%, 68.76% @15px)` · `soft (T=1.0)`: `286/557 (51.35%, 58.89% @15px)`.
- **Windows `821`-step action heads (collapsed — unnormalized mixed-batch `Action CE`!):**
  - `action_type_acc_pct=66.99%`, `macro_action_recall_pct=20.73%`, `interaction=17/105 (16.19%, predicted_wait=25)`.
  - `left_click 3/36`, `right_click 0/3`, `double_click 0/5`, `mouse_move 501/576`, `drag_start 0/9`, `scroll 0/9`, `hotkey 2/22`, `type_text 12/15`, `wait 32/140`, `stop 0/6`.
  - Best payload L1 so far: `scroll_delta_l1=0.2603`, **`drag_waypoint_l1=0.1528`**, **`drag_endpoint_l1=0.2085`**, `hid/mod=45.45%`.
- **Two decisive takeaways:** (1) Scaling replay `208 → 1,853` screens alone did **not** close the Showdown-557 drift while unfrozen LoRA+pointer train on Windows episodes (`59.43%` vs WiSE-FT `α=0.50` `63.55%`); (2) Unnormalized masked loss starved `Action CE` (`19.6–21.3%` of total loss, `17/105` interaction) — making staged `v6` Priority 5 (`--normalize-masked-loss` + `--enable-stp-aux` + `--temporal-residual-decay 0.6`) the exact causal test.
- Artifacts: `runs/kaggle_nkr1_priority4_replay5k_results/` (`gui_actor_step6_2_best.pt`, JSONs, logs; huge replay cache `.pt` & `.webp` left on Kaggle).

### Prior Completed Kaggle Run (Priority 1: Job B Frozen-Pointer + Effective-CE Action Heads)
- Kernel: `nandkishorrathod1/avcs-jobb-frozen-pointer-action-calib` (`2× T4`, private, **`COMPLETE`**, `checkpoint sha256=4f7d8183e314ddfd656a43ee8da0ec6b6d7c46a9cd648aba2efe5e6b51872bcc`, Epoch 6 selected by `balanced_wilson=60.03%`).
- Resumed Job B (`af64ad2d`, `145` tensors) with `--freeze-spatial-keep-lora` (`35,607,842` pointer/LoRA/subpixel/`temporal_residual_head` params frozen; **`4,731,312`** action/fusion/memory/payload params trained), `replay=0`, `effective (cap=8.0)`, `focal_gamma=0.0`, `4` epochs (`Ep5..Ep8`).
- **Bit-for-bit grounding preservation verified:**
  - Windows `1920×1200` clicks+drag (`n=53`): **`52/53 (98.1%, P50=8.5 px)`** (`left_click 36/36 = 100%, P50=8.5 px`, `right_click 3/3, P50=4.2 px`, `double_click 5/5, P50=10.5 px`, `drag_start 8/9, P50=11.5 px`).
  - Full Showdown-557 (`1,003,520 px`, `0` skipped): **`59.25%` `subpixel` / `59.78%` `ms_region_center` — `0/557` diffs on BOTH vs Job B (`af64ad2d`)!**
- **ALL-TIME BEST Action-Head Selection on Windows `821` steps (`8/10` classes non-zero at Ep6!):**
  - **`macro_action_recall_pct`: `32.64%`** (`+11.23 pts` vs Job B `21.41%`, `+3.43 pts` vs Frozen Base-3B `29.21%`, `+3.67 pts` vs Base Ep4 `28.97%`!)
  - **`interaction_action_accuracy` (`n=105`): `40/105 (38.10%)`** (all-time best!) · **`action_type_acc_pct`: `68.09%`**
  - `left_click`: **`23/36 (63.9%)`** (`+15` hits vs Job B `8/36`!) · `right_click`: **`1/3 (33.3%)`** · **`double_click`: `1/5 (20.0%, FIRST-EVER >0%!)`** · `mouse_move`: **`488/576 (84.7%)`** · `scroll`: **`1/9 (11.1%)`** · `hotkey`: `1/22 (4.5%)` · `type_text`: **`13/15 (86.7%)`** · `wait`: `31/140 (22.1%)`.
  - Ep6 had `0/9 drag_start` & `0/6 stop`, while **Ep7 (`guard=57.34%`) hit `9/10` non-zero (`drag_start 2/9, stop 1/6, hotkey 4/22, type_text 7/15`)** and **Ep8 (`guard=57.13%`) hit `drag_start 3/9 (33.3%), stop 1/6 (16.7%), type_text 6/15`** — showing clear data-limit trade-off on rare classes (`Val Loss` climbed `5.3280 Ep5 → 5.5065 Ep6 → 5.9794 Ep7 → 6.4541 Ep8`).
- **WiSE-FT FULL CURVE (`avcs-wise-ft-blend-sweep` v2, `COMPLETE`, `α·JobB + (1-α)·Base3B`, zero training!):**
  | `α` | `Win53` clicks+drag *(see memory caveat!)* | `Win53` P50 | `Showdown-557` `subpixel` | **`Showdown-557` `ms_region_center`** | `15px` (sub / reg) | `sharpened` / `soft` |
  |---:|---:|---:|---:|---:|---:|---:|
  | `0.00` (Base 3B `8dad020c`) | `19/53 (35.8%)` *(with mem=0)* | `170.1 px` | `351/557 (63.02%)` | `351/557 (63.02%)` | `71.81 / 71.81` | `52.06 / 40.57` |
  | `0.30` (v1 partial) | `18/53 (34.0%)` *(no mem)* | `194.6 px` | *(OOM v1)* | *(OOM v1)* | — | — |
  | **`0.50`** | `29/53 (54.7%)` *(no mem)* | `35.7 px` | `336/557 (60.32%)` | **`354/557 (63.55%!)`** `[59.48, 67.45]` | `70.74 / 71.10` | `55.12 / 48.29` |
  | `0.70` | `31/53 (58.5%)` *(no mem)* | `29.3 px` | `342/557 (61.40%)` | `347/557 (62.30%)` `[58.20, 66.23]` | `70.92 / 70.92` | `55.66 / 51.71` |
  | `0.85` | `33/53 (62.3%)` *(no mem)* | `25.5 px` | `338/557 (60.68%)` | `340/557 (61.04%)` `[56.93, 65.00]` | `70.02 / 70.02` | `56.01 / 51.71` |
  | `1.00` (Job B `af64ad2d`) | **`52/53 (98.1%)`** *(with mem!)* | **`8.5 px`** | `330/557 (59.25%)` | `333/557 (59.78%)` `[55.66, 63.78]` | `68.04 / 69.12` | `55.30 / 51.71` |
  - **Milestone:** **`α=0.50` (`ms_region_center`) hit `354/557 = 63.55%`**, **beating matched untouched `GUI-Actor-3B` (`351/557 = 63.02%`) by `+3` hits** with zero extra training (`soft_centroid +7.72 pts`, `sharp +3.06 pts` vs Base 3B; Wilson 95% CIs overlap `[59.48%, 67.45%]` vs `[58.93%, 66.92%]`, so treat as matched/+3 edge). Note: `subpixel_argmax` stayed `60.32%` only because unblended `subpixel_offset_head` was left active.
  - **2×2 CAUSAL CHECK (`avcs-wise-ft-50-win821-memory-check`, `COMPLETE`, `RollingKVMemory` OFF vs ON, `wiseft50_calib_best.pt` `sha256=49be473376f4423c6e2304502bc5e8e4f0b7309d297138941020d9c33241435f`, `137` tensors, `lora_B=32, ptr=14, subpixel=False`):**
    | Config (`Win53` clicks+drag) | `RollingKVMemory` OFF (`memory_state=None`) | `RollingKVMemory` ON (`motor` prior) | Causal Memory Gain |
    |---|---:|---:|---:|
    | `α=0.50` (`ms_region`, `subpixel=False`) | **`26/53 (49.06%, P50=66.8 px)`** (`lc 20/36, rc 0/3, dc 2/5, ds 4/9`) | **`47/53 (88.7%, P50=17.1 px)`** (`lc 33/36, rc 3/3, dc 4/5, ds 7/9`) | **`+21 hits (+39.6 pts)`, P50 `-49.7 px`** |
    | `α=1.00` (`4f7d8183`, `subpixel=True`) | **`33/53 (62.26%, P50=29.3 px)`** (`lc 25/36, rc 1/3, dc 3/5, ds 4/9`) | **`52/53 (98.1%, P50=8.5 px)`** (`lc 36/36, rc 3/3, dc 5/5, ds 8/9`) | **`+19 hits (+35.8 pts)`, P50 `-20.8 px`** |
    - **Finding:** `RollingKVMemory` (`temporal_residual_head`) drives the massive `+35.8 to +39.6 pt` Windows multi-step grounding jump **with zero cost to single-frame Showdown-557**. Note parity caveat: `α=0.50` ran `subpixel=False` (`ms_region_center`) in both memory cells (vs WiSE-FT v2 no-mem `subpixel=True` `29/53, P50 35.7 px`), while `α=1.00` ran `subpixel=True` in both cells.
    - **`α=0.50` full `821`-step Windows eval (`windows_wiseft50_821.json`, `elapsed=1,072.43 s`, `rolling_kv_enabled=True`):** **`action_type_acc_pct=72.11%`** (new highest micro acc!), `macro_action_recall_pct=28.34%`, `interaction_action_accuracy=37/105 (35.24%, predicted_wait=23)`, `sharp_bbox=20.83%` / `subpixel_bbox=20.03%` (micro-dominated by `576` `mouse_move` rows). Per-class recall: `left_click 23/36 (63.89%)`, `right_click 0/3`, `double_click 0/5`, `mouse_move 508/576 (88.19%)`, `drag_start 0/9`, `scroll 1/9 (11.11%)`, `hotkey 0/22`, `type_text 13/15 (86.67%)`, `wait 47/140 (33.57%)`, `stop 0/6`. Payloads: `scroll_delta_l1=0.3145`, `drag_waypoint_l1=0.1638`, `drag_endpoint_l1=0.2171`, `hid_acc_pct=40.91%`, `modifier_acc_pct=40.91%`.
    - **Pareto pair:** `4f7d8183` (`α=1.00`) leads Windows (`98.1%` clicks+drag, `32.64%` macro, `8/10` classes, `59.78%` Showdown-557), while `wiseft50_calib_best.pt` (`α=0.50`) leads Showdown-557 (`63.55%`, `+3` hits over Base 3B) and micro action acc (`72.11%`) while holding `88.7%` Windows clicks+drag (`P50=17.1 px`).
- Artifacts: `runs/kaggle_nkr1_jobb_calib_results/`, `runs/kaggle_nkr1_wiseft_results/`, `runs/kaggle_nkr1_wiseft_results_v2/`, `runs/kaggle_nkr1_wiseft50_results/`.

### Prior Completed Kaggle Run (Frozen Untouched Base-3B + Effective-CE Action Heads)
- Kernel: `nandkishorrathod1/avcs-frozen-base3b-action-train` (`2× T4`, private, **`COMPLETE`**, `checkpoint sha256=8dad020c8f20a49588464346ff8a6ee078a2947e794d4d6a2bcb16905f7ef722`, `73` tensors, Epoch 4 selected by `balanced_wilson=27.03%`).
- Source dataset: `nandkishorrathod1/avcs-v2-source` v4 (`99717b6825170e325137cdd92c33ad03a46ec4c1af7617dd6a622082c9802a83`).
- Config: `lora_layers=0`, `freeze_spatial_keep_lora=1` (`33,969,442` pointer/subpixel/`temporal_residual_head` params frozen; **`4,731,312`** action/fusion/memory/payload params trained), `subpixel_offset_weights_loaded=False` (exact `ms_region_point_from_attn` decoder), pure Windows `golden_corpus_119` (`replay=0`, `move_cap=8`, rare-episode replay → `4,618` rows/epoch), **`class_weight_mode="effective"` (`max_weight=8.0`)**, **`action_focal_gamma=0.0`**, `6` epochs (`2.78–2.82 s/step`, `7.48 GiB` VRAM, `0` NaN skips).
- **Showdown-557 parity verified (`1,003,520 px`, `guards=1`, `0` skipped, T4 P50 `1,665.11 ms`, P95 `1,694.65 ms`):**
  - **`subpixel_argmax = ms_region_center = 63.02%` (`351/557`, `71.81% @15px`, Wilson 95% CI `[58.93%, 66.92%]`, `0/557` diffs!)** — confirms **zero pointer drift** and establishes the exact matched T4 baseline (`Job B` `59.78%` is **`-3.24 pts` / `-18` hits** below base 3B; paired `ms_region`: `both=305, base_only=46, jobb_only=28`).
  - `sharpened (T=0.05)`: `52.06%` (`290/557`, `72.17% @15px`) · `soft (T=1.0)`: `40.57%` (`226/557`, `48.83% @15px`).
- **BOMBSHELL — Untouched `GUI-Actor-3B` grounding on real Windows 11 `1920×1200` (`n=53` clicks+drag):**
  - **`CLICKS+DRAG`: `19/53 (35.8%, P50=170.1 px, max=1,701.2 px)`** — `left_click 15/36 (41.7%, P50=90.8 px)`, `drag_start 3/9 (33.3%, P50=217.2 px)`, `double_click 1/5 (20.0%, P50=192.2 px)`, `right_click 0/3 (0.0%, P50=587.2 px)`, `mouse_move 12/576 (2.1%, P50=647.4 px)`.
  - **Proof our Stage 2 Windows training is real:** Job B (`af64ad2d`, `--exclude-mouse-move-spatial-loss`) lifted Windows clicks+drag from **`35.8% → 98.1%` (`+62.3 pts`, P50 `170.1 → 8.7 px`)** for only **`-3.24 pts`** on Showdown-557!
- **ALL-TIME BEST Action-Head Metrics on Windows `821` steps (despite frozen `170 px`-off pointer features!):**
  - **`action_type_acc_pct`: `71.01%`** (vs `49.09%` Base Ep4 / `67.60%` Job B)
  - **`macro_action_recall_pct`: `29.21%`** (vs `28.97%` Base Ep4 / `21.41%` Job B) · `interaction_action_accuracy`: `33/105 (31.43%)`
  - **`drag_start`: `2/9 (22.2%)` — FIRST-EVER `>0%`!** · `type_text`: **`14/15 (93.3%)`** · `mouse_move`: **`494/576 (85.8%)`** · `wait`: **`56/140 (40.0%)`** · `left_click`: `15/36 (41.7%; 19/36 at Ep6)` · `hotkey`: `2/22 (9.1%; 5/22 at Ep6)` · `modifier_acc=59.09%` (`hid=50.0%`, `drag_wp=0.1566`, `drag_ep=0.2159`, `scroll_l1=0.2552`).
  - Still `0%`: `right_click (0/3)`, `double_click (0/5)`, `scroll (0/9)`, `stop (0/6)`.
  - Note: `Val Loss` bottomed cleanly at Ep4 (`4.7902`, `balanced_wilson=27.03%`; Ep5 `4.8704`, Ep6 `4.9703` while guard-313 `action_acc` climbed `50.80% → 53.67%`). `Val Subpixel` stayed rock-steady `29.41% (10/34)` across all 6 epochs with our fixed `sp_mask` denominator (`sp=34/200`).
- Artifacts: `runs/kaggle_nkr1_frozen_base3b_results/`.
- **Two clean high-leverage next steps:**
  1. **Resume Job B (`af64ad2d`, `98.1%` Windows clicks+drag) with `--freeze-spatial-keep-lora` + `effective (cap=8.0)` + `focal_gamma=0.0` + `balanced_wilson`** so the winning action head reads real `8.7 px` target-widget features instead of `170.1 px` background patches.
  2. **Test WiSE-FT linear weight interpolation (`α * JobB + (1-α) * Base3B`, `α ∈ {0.3, 0.5, 0.7}`, zero training!)** to check whether blending retains `~90–98%` Windows clicks+drag while recovering/beating `63.02%` on full Showdown-557 (and scale HF replay beyond `208` screenshots for genuine >`63.55%` generalization).

### Prior Completed Kaggle Run (Job B: `--exclude-mouse-move-spatial-loss` Single-Variable A/B)
- Kernel: `nandkishorrathod1/avcs-win11-no-mouse-move-spatial-ab` (`2× T4`, private, **`COMPLETE`**, `~4h 48m`, `checkpoint sha256=af64ad2d3b3d138018ed445c8a1b002387faf80b3be6f4e8e6af012a27c70449`, `145` tensors, Epoch 4).
- Source dataset: `nandkishorrathod1/avcs-v2-source` v3 (`1.82 MB`, digest `72cde104dd9fccdbbbdf4027261510e91ef1b12287542a3b04c10057e5e52e4e`).
- Identical parameter inventory (`40,339,154` trainable: `5,125,842` heads + `35,213,312` pointer/LoRA), corpus (`golden_corpus_119`), replay cache (`1,200`), and `17` pinned val episodes (`313` guard steps / `821` full eval steps) as `avcs-win11-action-geometry-train`. Only changed training flag: `AVCS_STEP4_EXCLUDE_MOUSE_MOVE_SPATIAL_LOSS=1` (plus `AVCS_STEP4_GUARD_SCORE_MODE=balanced_wilson`, though both runs picked Epoch 4). `NaN_skips=0`, `Peak VRAM=8.37 GiB`, `3.41 s/step`.
- **Training/val metric artifact caught (do not misread `[VAL]`):** `micro_batch_size=1` with fixed `loss_scale=0.5` did not renormalize spatial loss when `sp_mask=False`, so weighted `Patch CE` dropped `8.1875 → 3.3998` (`0.42×`) and `Action CE` stayed `~1.04×` (`2.3876 → 2.4830`). Inside `val_eval_dataset` (`val[:200]` = `120` HF + first `80` Windows rows), **`28–31` rows (`14.0–15.5%`)** are `mouse_move`; `Val Patch Acc` (`46.5% → 41.5%`) and `Train Patch Acc` (`43.4% → 36.5%`) divide by ALL rows (`200`/`969`) instead of `sp_mask.sum()`, and `Val Subpixel` (`60.0% → 57.5%`) still grades masked `mouse_move` rows against `v_bboxes`.
- **GROUNDING WIN on Held-Out Windows `1920×1200` (Clicks+Drag, `n=53` — previously obscured by `576/629` `mouse_move` rows!):**
  - `left_click` (`n=36`): `34/36 (94.4%, P50=10.3 px, max=321.6 px)` → **`36/36 (100.0%, P50=8.6 px, max=63.0 px)`**
  - `right_click` (`n=3`): `3/3 (100.0%)`, `P50 22.5 px → 4.3 px`
  - `double_click` (`n=5`): `5/5 (100.0%)`, `P50 18.6 px → 10.4 px`
  - `drag_start` (`n=9`): `8/9 (88.9%)`, `P50 11.5 → 11.6 px`, `max 1,211.2 → 1,057.3 px`
  - **ALL clicks+drag (`n=53`):** `50/53 (94.3%, P50=10.8 px)` → **`52/53 (98.1%, P50=8.7 px)`** (`42/53` subpixel > sharp, median `-9.2 px`). Paired vs baseline Ep4: `28/53` closer, median `-0.5 px`.
  - Excluded `mouse_move` (`n=576`): `143/576 (24.8%, P50=97.6 px)` → `112/576 (19.4%, P50=104.4 px)` (expected; explains why combined `subpixel_bbox_acc_pct` fell `30.68% → 26.07%`).
- **GROUNDING WIN on Out-of-Distribution `showdown-clicks-dev` (`100` samples, `1,003,520 px`, `1,703.94 ms` P50, NOT confirmatory):**
  - Primary `subpixel_argmax`: `69.00%` → **`72.00%` (`[62.51%, 79.86%]`, `15px=76.0%`)** — `+3.0 pts` vs baseline Ep4 (`both_ok=66, improved=6, regressed=3`; fixed 3 huge outliers `1,214→0, 399→0, 1,325→0 px`, `>200 px` misses `15→12`), within 1 hit of untouched base 3B (`73/100`).
  - **`PatchLocalOffsetHead` vs `ms_region_center` (same attention map, resolves decoding confound):** `subpixel_argmax` **`72/100`** vs `ms_region_center` **`68/100`** (`15px=79.0%`, `both=66, sub_only=6, reg_only=2`). On `ms_region_center`, untouched base 3B leads `73` vs `68` (`both=60, base_only=13, jobb_only=8`).
  - `sharpened_centroid (T=0.05)`: `64.00% → 62.00%` (`15px=78.0%`).
  - **`soft_centroid (T=1.0)`: `47.00% → 59.00%` (`+12.0 pts` vs baseline Ep4, `+17.0 pts` vs untouched base 3B `42.0%`!)**
- **NEGATIVE TRADE-OFF — Action-head shift on Windows `821` steps (must NOT hide):**
  - `action_type_acc_pct`: `49.09%` → **`67.60%`** (micro-dominated by `576/821` `mouse_move`)
  - **`macro_action_recall_pct`:** `28.97%` → **`21.41%` (`-7.56 pts`)** · **`interaction_action_accuracy` (`n=105`):** `37.14% (39/105)` → **`20.00% (21/105)` (`-17.14 pts`)**
  - `mouse_move`: `307/576 (53.3%)` → **`507/576 (88.0%)`** · `left_click`: `24/36 (66.7%)` → **`8/36 (22.2%)`** (`23` misclassified as `mouse_move`) · `wait`: `57/140 (40.7%)` → **`27/140 (19.3%)`** (`62` as `mouse_move`)
  - Rare classes: `right_click 0/3`, `double_click 0/5`, `drag_start 0/9`, `scroll 0/9`, `hotkey 1/22`, `type_text 12/15`, `stop 0/6`. Payloads: `scroll_l1=0.2309`, `drag_wp_l1=0.1570`, `drag_ep_l1=0.2126`, `hid_acc=45.45%`, `mod_acc=50.0%`.
  - **Root cause hypothesis:** Because `detach_action_from_backbone=True`, `Action CE` does not update the pointer head — instead, removing `mouse_move` spatial supervision changed the detached `attended_vis`/`geom_vec`/`ptr_stack` features feeding `ActionContextFusionHead`, shifting the action head strongly toward the majority `mouse_move` class.
- **FULL `557`-SAMPLE SHOWDOWN ON JOB B (`avcs-jobb-confirmatory-557-eval`, `COMPLETE`, `1,003,520 px`, `guards=1`, `pfx_kv=0`, `0` skipped, `1,209.06 s`, T4 P50 `1,639.86 ms`, P95 `1,661.44 ms`):**
  - `subpixel_argmax`: **`59.25%` (`330/557`, `15px=68.04%`, Wilson 95% CI `[55.12%, 63.25%]`, bootstrap `[55.12%, 63.38%]`)** — **`+3.59 pts`** vs older `v8_best.pt` (`55.66%`, `310/557`, `64.81% @15px`), **`-4.30 pts`** vs untouched `GUI-Actor-3B` (`63.55%`).
  - `ms_region_center`: **`59.78%` (`333/557`, `15px=69.12%`, Wilson 95% CI `[55.66%, 63.78%]`)** — **`-3.77 pts`** vs untouched `GUI-Actor-3B` (`63.55%`), beating `subpixel_argmax` by `+3` hits (`both=308, sub_only=22, reg_only=25`).
  - `sharpened_centroid (T=0.05)`: `55.30%` (`308/557`, `15px=68.22%`) · `soft_centroid (T=1.0)`: `51.71%` (`288/557`, `15px=59.61%`).
  - Edge-distance tail (`n=557`): `subpixel` `>15px=178, >50px=140, >200px=86, max=1,438.8 px`; `ms_region` `>15px=172, >50px=142, >200px=88, max=1,434.5 px`.
  - **`dev-100` optimism trap proven:** Exact `100/100` parity on the first `100` rows (`72.00%` subpixel, `68.00%` `ms_region`), whereas the remaining `457` rows scored **`56.46%` (`258/457`) `subpixel`** and **`57.99%` (`265/457`) `ms_region`**. Never treat `Showdown-100` as representative!
  - **Key strategic takeaway:** Phase 1 Gate 1 (`>63.55%` on full `557`) remains **OPEN**. Because `ms_region_center` uses the exact same decoder as untouched base 3B, the **`-3.77 pts` drop comes from fine-tuned LoRA + `multi_patch_pointer_head` drifting** on only `208` HF replay screens + `102` single-monitor (`1920×1200`) Windows episodes. Strongest next experiment: keep untouched `GUI-Actor-3B` backbone + `multi_patch_pointer_head` **100% frozen** (guaranteeing the `63.55%` floor by construction) and train only `ParallelActionHeads` + `ActionContextFusionHead` + memory/payload heads (+ optionally tiny residual `PatchLocalOffsetHead`), **or** scale diverse multi-resolution grounding replay far beyond `208` screenshots.
- Artifacts: `runs/kaggle_nkr1_nomove_results/` and `runs/kaggle_nkr1_jobb_557_results/`.

### Prior Completed Kaggle Run (Action-Geometry + Detached Action Head)
- Kernel: `nandkishorrathod/avcs-win11-action-geometry-train` (`2× T4`, private, **`COMPLETE`**, `4h 44m`).
- Source dataset: `nandkishorrathod/avcs-action-geometry-source` (`1.80 MB`, digest `2f7b41b5824cf2f7374e64f6ba7fef2adb7431ded2dfb760be013170ac4caa42`).
- Replay cache: `showlab/ShowUI-desktop: 600` + `OS-Atlas macos: 600` = `1,200` samples across `208` unique screenshots (`cache_desktop_clean_v2_aspect_1200_max12.pt`).
- Split: `Train = 3,873` / `Held-out = 433` across `17` pinned Windows episodes (`include_action_suffix=False`, `0` QA failures, `63` duplicate WAITs removed, `exact_sha256=0`, `dhash_exact=25`, `dhash_near_val=76`).
- Trainable inventory: `40,339,154` params (`1.0631%` — heads `5,125,842` @ `lr=3e-4`, LoRA/pointer `35,213,312` @ `lr=1e-5`); `448` FP16 clamp hooks active; `NaN_skips=0`; `Peak VRAM=8.37 GiB`; `3.36 s/step`.
- **Best checkpoint:** Epoch 4 (`145` tensors, `sha256=851d1440cf030607dd5bf0a825df914b3d2a3688783852a08f0c91b5ffd5fef5`, `guard_score=28.23%`).
  - **Epoch 1–4 progression (checkpoint-selection noise caught):** Ep1 `Val Subpixel 55.5% / Val Loss 18.04`, Ep2 `60.5% / 16.91`, **Ep3 `62.0% / 16.61 / Val Strict 57.0% / Val Patch 49.0% / Win action_acc 41.85%`**, **Ep4 `60.0% / 16.81 / Val Strict 56.0% / Val Patch 46.5% / Win action_acc 41.21%`**. Ep4 only overwrote Ep3 because `guard_score = macro_recall` and a single `right_click` flip (`0/3 → 1/3`) adds `+3.33 pts`.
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
  - **Head-to-head vs untouched `GUI-Actor-3B` base on Showdown-100 (`1,003,520 px`):**
    - Base 3B: **`73/100` subpixel (`ms_region_point_from_attn`)**, `55/100` sharp, `42/100` soft (`|sub-sharp| P50=16.5 px, max=934.8 px`).
    - Ep4 Geom: **`69/100` subpixel (`argmax + PatchLocalOffsetHead`)**, **`64/100` sharp (`+9 pts`)**, **`47/100` soft (`+5 pts`)** (`|sub-sharp| P50=12.1 px, max=491.2 px`).
    - Outcome breakdown: `both_ok=63`, `improved=6`, `regressed=10` (**`5/10` near-misses `<=15 px`**, **`3/10` far jumps `399/524/1,044 px`**), `both_miss=21`.
    - **Decoding confound:** Base 3B runs `ms_region_point_from_attn` (connected-component peak region center) because `subpixel_offset_weights_loaded=False`; fine-tuned checkpoints switch to `argmax + offset`. `eval_gui_actor_showdown.py` now reports `ms_region_center` separately for apples-to-apples comparisons.
  - **Subpixel offset benefit (Windows 1920×1200, Ep4):** `left_click` `28/36` improved (`median -10.60 px`), `drag_start` `7/9` (`-11.73 px`), `double_click` `4/5` (`-7.64 px`), `right_click` `2/3` (`-9.97 px`).
  - **Rare-class & `stop` data audit (`runs/golden_corpus_119`, `102` train / `17` val episodes):**
    - `stop` is the last step in **`16/16 (100%)`** of episodes that include it, yet only **`10/102 (9.8%)`** training episodes have a `stop` row.
    - `right_click`: `22` rows (`14/102` eps) · `double_click`: `23` rows (`12/102` eps) · `drag_start`: `27` rows (`22/102` eps).
    - `hotkey` (`357` rows, `82/102` eps) is heavily skewed toward `win (105)`, `enter (69)`, `backspace (64)`, `ctrl+win (29)`, `ctrl+= (25)`, `esc (18)`, `ctrl+backspace (15)` while `ctrl+a/h/0/w/right` have `3` rows each and `ctrl+t/v/f` have `2` rows each.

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
8. **Mid-air `mouse_move` spatial-loss poisoning (ROOT CAUSE VERIFIED & GATED):**
   - Quantified on `runs/golden_corpus_119` (`102` train episodes, `move_cap=8`): `mouse_move` is **`806/1,289 (62.5%)`** of all Windows `spatial_loss_mask=1.0` rows (vs `483` real clicks+drags).
   - Across `3,515` train `mouse_move` rows with a subsequent click/drag, **`3,470/3,515 (98.7%)` are `>50 px` away** (`P50=507.7 px`, `P90=973.4 px`, only **`28/3,515 = 0.8%` `<=30 px`**), and each step is a **`36.2 px` median ballistic cursor hop** across blank background space.
   - This explains why `mouse_move` `P50` error collapses to screen center (`97.6 px`) and likely contributes to the 3 far-jump regressions on Showdown-100.
   - Added opt-in `--exclude-mouse-move-spatial-loss` (`AVCS_STEP4_EXCLUDE_MOUSE_MOVE_SPATIAL_LOSS=1`) in `kaggle/train_vla_gui_actor.py` + `kaggle/run_step4_windows_stage2.py`, keeping `action_loss_mask=1.0` for `mouse_move` classification while restricting Windows `spatial_loss_mask=1.0` strictly to visual UI targets `(0, 1, 2, 4)`.
9. **Showdown `ms_region_center` apples-to-apples diagnostic (`kaggle/eval_gui_actor_showdown.py`):**
   - Reports `ms_region_point_from_attn` alongside `subpixel_argmax` (unchanged primary metric), `sharpened_centroid`, and `soft_centroid` to separate checkpoint weight quality from decoding-head switches.
10. **Counterfactual Predictive Action Cortex (CPAC — `avcs/models/predictive_action_cortex.py`, opt-in research prototype, NOT wired into active Phase 1 training path):**
    - **`LatentOutcomeWorldModel`**: Action-conditioned latent transition predictor (no pixel video generation; `LayerNorm` applied *after* linear projection so brightness/magnitude shifts are preserved for surprise detection). Predicts latent screen delta `pred_delta_z`, post-action visual change probability `P(pixel_diff_{t+1} > 0.01)`, monotonic episode progress `p_t ∈ [0, 1]` (free `stop` prior), closed-loop Pure-RGB `surprise` score, and vectorized 10-action counterfactual residual (`cf_scorer` zero-initialized for exact step-0 baseline parity).
      - **Measured on real held-out `runs/golden_corpus_119` (`102` train / `17` pinned val episodes, `6,062` train / `804` val strictly causal `t → t+1` pairs, kinematics + causal `prev_pixel_diff` proxy, `34,251` params, zero DOM/OCR/future leakage):**
        - `next_change (>0.01)` AUROC: **`0.9116`** (vs `prev_diff`-only baseline `0.7067`, **`+0.2049`**)
        - Brier score: **`0.0532`** (vs constant base-rate `0.0866`)
        - Progress MAE (query-blind): **`0.2290`**
        - CPU latency (`batch=1`, eager, full 10-action counterfactual rollout): `2.926 ms` P50 (`2.291 ms` min).
      - **Caveat:** Measured with kinematics + `prev_pixel_diff` proxy vectors (no 3B visual embeddings attached yet) and **not** yet proven to lift live action accuracy.
    - **`TopologicalPointerConsensus`**: Differentiable 2D mode-mass, distant competing-mode ambiguity margin, and winning-mode local centroid gate (`kernel_size=3`, `sigma=1.0`, `suppression_radius=2`). Fixes raw `peak_probability` false refusal on large buttons (`3×3` button: `peak_prob=0.111` vs `mode_mass=0.5442`, `effective_confidence=0.9462`, exact center error `0.0 px`), flags duplicate/ambiguous icons (`is_ambiguous=True`, keeps centroid on one mode instead of empty midpoint), fails closed on blank/uniform/NaN maps, and runs in `2.875 ms` P50 (`2.346 ms` min) on CPU (`24×38` patches).
    - **`CPACSessionTracker`** (closed-loop dead-click / stagnation loop detector, bounded LRU sessions, max-discrepancy fusion `max(change_mismatch, latent_surprise)` so dead clicks aren't halved by a zero latent delta):
      - Measured via `benchmarks/bench_cpac_unique_abilities.py` on `17` unseen held-out episodes (`804` causal pairs, `surprise_threshold=0.50`):
        - `real_static_false_alarm_rate`: **`92/727 (12.7%)`** · `closed_loop_real_surprise_rate`: `156/804 (19.4%)`
        - `injected_dead_action_recall_all_mutating`: **`36/77 (46.8%)`**
        - `injected_dead_action_recall_expected_change` (when `P(change) >= 0.50`): **`36/36 (100.0%)`**
    - **`FastVLAInferenceEngine` opt-in hook (`avcs/runtime/vla_engine.py`):** added `enable_topological_consensus=False` and `reject_ambiguous_pointer=False` (default OFF — zero impact on existing serving payloads) exposing `topological_consensus` diagnostics and fail-closed `WAIT` on ambiguous/degenerate pointer distributions.
    - Unit tests: `tests/test_predictive_action_cortex.py` (`6/6` passed).
11. **Real Kaggle T4 A/B sweep v1 caught TWO `transformers v5` silent bugs (`avcs-t4-ab-resolution-guards-prefix-bench` v1, fixed locally):**
    - **`max_pixels` ignored (`vis=2967`, `prefill_len=3086` for both `752,640` and `501,760`):** `1920×1200` ran raw (`69×43 = 2,967` tokens, `4,585–5,064 ms` P50, `9,014 MiB` VRAM). Added deterministic `_smart_resize_for_qwen25vl()` (`factor=28`) in `prepare_qwen25vl_inputs()` (`752,640 → ≤960` tokens, `501,760 → 640` tokens).
    - **Static prefix KV cache hit `0/12` (100% miss, `+74–496 ms` overhead):** `transformers >= 5.x` `DynamicCache` removed `to_legacy_cache()`. Updated `_extract_legacy_kv()` and `_build_runtime_kv_cache()` to support `.layers` (`.keys`/`.values`), `.key_cache`/`.value_cache`, and `cache` attribute fallback.
    - **FP16 overflow guards:** `guards=0` achieved **`overflow_count=0`** and **`coord_delta_max_px=0.0`** across all 10 varying `1920×1200` frames even at `2,967` tokens (hook overhead masked at `2,967` tokens; re-testing at `640/936` tokens in v2).
    - Regression tests: `tests/test_gui_actor_replay_fixes.py` + `tests/test_gui_actor_singlepass.py` (`39/39` passed).
    - **Verified T4 A/B v2 (`avcs-t4-ab-resolution-guards-prefix-bench` v2, `COMPLETE`, `Tesla T4 FP16 SDPA`, `1920×1200` varying frames, `10` iters / `2` warmup):**
      - `752,640 px` (`936` vis tok, `prefill=1,055`):
        - `guards=1, pfx_kv=0`: **`1,031.18 ms`** P50 (`1,045.61` P90, `7,658.4 MiB`, `ovf=0`, baseline)
        - `guards=1, pfx_kv=1`: **`862.14 ms`** P50 (`869.54` P90, `7,609.1 MiB`, `ovf=0`, **`hits=11/misses=1`**, **`-169.04 ms / -16.4%`**, `coord_delta_max=0.04 px`, `action_match=100%`)
        - `guards=0, pfx_kv=0`: **`979.75 ms`** P50 (`987.51` P90, `7,658.3 MiB`, `ovf=0`, **`-51.43 ms / -5.0%`**, `coord_delta_max=0.0 px`)
        - `guards=0, pfx_kv=1`: **`813.75 ms`** P50 (`816.89` P90, `7,609.1 MiB`, `ovf=0`, **`hits=11/misses=1`**, **`-217.43 ms / -21.1%`** vs v2 baseline / **`5.63×`** vs v1 `4,584.70 ms`, `coord_delta_max=0.04 px`, `action_match=100%`)
      - `501,760 px` (`640` vis tok, `prefill=759`):
        - `guards=1, pfx_kv=0`: **`708.52 ms`** P50 (`711.41` P90, `7,559.1 MiB`, `ovf=0`)
        - `guards=1, pfx_kv=1`: **`627.88 ms`** P50 (`628.49` P90, `7,549.9 MiB`, `ovf=0`, `hits=11/misses=1`, `-80.64 ms / -11.4%`)
        - `guards=0, pfx_kv=0`: **`677.08 ms`** P50 (`683.53` P90, `7,559.8 MiB`, `ovf=0`, `-31.44 ms / -4.4%`)
        - `guards=0, pfx_kv=1`: **`598.47 ms`** P50 (`601.26` P90, `7,549.9 MiB`, `ovf=0`, **`hits=11/misses=1`**, **`-110.05 ms / -15.5%`**, **`8.46×`** vs v1 `5,063.70 ms`)
      - *Note:* `501,760 px` shifts synthetic probe coords (`mean=16.03 px, max=34.83 px`, `action_match=80%`) vs `752,640 px` (consistent with base 3B Showdown-100 drop `73% → 61%`). Re-verify `guards=0` and `pfx_kv=1` on a fine-tuned LoRA checkpoint before flipping defaults.
      - Artifact: `runs/kaggle_nkr1_t4_ab_bench/out_v2/t4_ab_resolution_guards_prefix.json`.
12. **Balanced Wilson checkpoint-selection guard (`--guard-score-mode balanced_wilson`):**
    - Opt-in (`AVCS_STEP4_GUARD_SCORE_MODE=balanced_wilson`; default `"macro_recall"` preserved) in `kaggle/train_vla_gui_actor.py` + `kaggle/run_step4_windows_stage2.py`: `0.5 * mean_wilson_lb(z=1.0, per_class) + 0.5 * val_subpixel_acc_pct`.
    - Tested retroactively on Ep3 vs Ep4 (`avcs-win11-action-geometry-train`): raw `macro_recall` picked overfit Ep4 (`28.23%` vs `25.36%`) due to a single `right_click` flip (`0/3 → 1/3`); `balanced_wilson` picks **Ep3 (`41.62%` > `41.16%`)**, matching Ep3's stronger `Val Loss (16.61 vs 16.81)` and `Val Subpixel (62.0% vs 60.0%)`.
13. **Pure-RGB `IncrementalVisualPatchCache` (`avcs/models/incremental_patch_cache.py`, opt-in research prototype):**
    - Tracks changed `28×28` patches (`mean/max` L1 thresholds + optional dilation ring + `max_stale_steps` refresh + `full_recompute_ratio` fallback) and scatters updated embeddings with exact static-frame parity (`tests/test_incremental_patch_cache.py`: `3/3` passed).
    - **Measured on ALL `17` real held-out Windows 11 MP4 episodes (`runs/golden_corpus_119`, `804` consecutive steps, `dilate_radius=0`, `full_recompute_ratio=0.70`):**
      - `752,640 px` (`936` patches): **mean changed `6.15%` (`P50=0.43%`, `P75=1.60%`, `P90=17.20%`)**, **`30.47%` zero-change static frames**, `3.23%` full fallback → **`93.85%` theoretical visual-patch savings**.
      - `501,760 px` (`640` patches): **mean changed `6.32%` (`P50=0.47%`, `P75=1.72%`, `P90=18.75%`)**, **`30.72%` zero-change static frames**, `3.23%` full fallback → **`93.68%` theoretical visual-patch savings**.
      - By action (`752,640 px` P50 changed): `stop 0.11%`, `mouse_move 0.32%`, `scroll 0.43%`, `hotkey 0.53%`, `type_text 0.64%`, `left_click 1.50%`, `drag_start 1.92%`, `wait 3.53%`, `double_click 4.27%`, `right_click 8.01%`.
    - **Realistic halo & `4×4` merged (`8×8` unmerged = `112×112 px` Qwen2.5-VL ViT window) benchmark** (`benchmarks/bench_patch_cache_vit_windows.py`, `752,640 px`, `804` steps):
      - `r0_nostale`: patch mean `6.15%` (`P50=0.43%`), ViT-window mean **`11.02%` (`P50=3.33%`, `P90=35.0%`)**, **`88.98%` theoretical ViT-window savings**.
      - `r1_stale16` (`dilate_radius=1`, `max_stale_steps=16`): patch mean **`12.75%` (`P50=2.03%`)**, ViT-window mean **`17.36%` (`P50=6.67%`, `P90=63.33%`)**, `static=29.35%`, `full=8.08%` (`3.61%` stale refresh) → **`82.64%` theoretical ViT-window savings**.
      - `r1_stale32` (`dilate_radius=1`, `max_stale_steps=32`): patch mean **`10.31%` (`P50=2.03%`)**, ViT-window mean **`15.00%` (`P50=5.00%`, `P90=51.67%`)**, `static=30.22%`, `full=5.60%` (`1.12%` stale refresh) → **`85.00%` theoretical ViT-window savings**.
    - **Honest caveat:** theoretical patch/window savings do not equal automatic `6–16×` end-to-end speedup directly — Qwen2.5-VL's ViT still has global attention layers (7, 15, 23, 31) and full LM prefill until paired with partial-window ViT recomputation, token pruning, or cross-frame KV reuse.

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
- **2025–2026 Frontier Refresh (checked 2026-12-25 — next-gen upgrade candidates):**
  - **`STP-GUI` (`arXiv:2607.24112`, Visual State Transition Pretraining):** Joint Inverse Dynamics `(s_t, s_{t+1}) → a_t` + Forward Dynamics `(s_t, a_t) → z_{t+1}` using cheap transition tuples without expensive subgoal labels. Strongest `₹0` upgrade path for our rare Windows action classes (pairs directly with `LatentOutcomeWorldModel`).
  - **`GUI-KV` (Salesforce AI Research):** Plug-and-play training-free KV compression built on the finding that GUI attention sparsity is uniformly `>0.99` across all transformer layers (spatial saliency via residual L2 norm + temporal redundancy key projection; paper reports `~38.9%` decoding FLOPs reduction on AgentNetBench). Key enabler for multi-frame `h264rgb` streaming KV.
  - **`StreamForest` (NeurIPS 2025):** Persistent Event Memory Forest (PEMF) + Fine-grained Spatiotemporal Window (FSTW) — upgrades flat `16`-step sliding memory (`RollingKVMemory`) to long-horizon streaming event memory without unbounded KV growth.
  - **`SE-GUI` (NeurIPS, `35.9%` 3B / `47.2–47.3%` 7B ScreenSpot-Pro) & `InfiGUI-R1` (`Actor2Reasoner`):** Continuous dense point reward in GRPO + attention-map self-evolutionary supervision + explicit failure-to-recovery training tuples (upgrade path for `VerifiableGUIRewardLoss`).
  - **Next-gen Backbone Candidates (`24 GB+` GPU tier):** `GUI-Actor-7B-Qwen2.5-VL` (`44.6%` ScreenSpot-Pro, preserves single-pass `<ACTOR>` pointer head, `~16–18 GB` FP16); `Qwen3-VL-4B` (`Interleaved-MRoPE` + `DeepStack`, `~9–10 GB` FP16 / `~3.5–4 GB` INT4); `Jedi-3B` (`xlangai/Jedi-3B-1080p`, Apache 2.0, `~8–10 GB` FP16, `~4M` UI dataset); `Holo1.5-7B` (Apache 2.0, `57.9%` ScreenSpot-Pro, `~16–18 GB` FP16 — coordinate-generation decode, not `<ACTOR>`). `GTA1-7B` reports `50.1%` ScreenSpot-Pro. Always verify provenance/held-out overlap before ingesting external data.
  - **Local opt-in prototypes implemented & measured (`2026-12-25`, `tests/test_frontier_prototypes.py`: `4/4` passed; NOT wired into active Phase 1 training yet):**
    - **`GUI-KV`** (`avcs/models/gui_kv.py`, `benchmarks/results/gui_kv_shape_bench.json`, *synthetic shape/compute only* on `36×2×128`, `936` tok/fr): `4f` **`-51.09%`** (`135.14 → 66.09 MiB`, `439 ms` CPU), `8f` **`-57.93%`** (`266.77 → 112.22 MiB`, `861 ms` CPU), `16f` **`-61.42%`** (`530.02 → 204.47 MiB`, `1,981 ms` CPU). GPU timing + live 3B accuracy parity pending.
    - **`EventMemoryForest`** (`avcs/models/event_memory.py`): `FSTW` (`window=16`) + `PEMF` bounded event tree (`max_events=32`); verified `120` idle steps collapse to `<=4` nodes while retrieving step-1 distinct event (`score > 0.99`).
    - **`STPTransitionModel`** (`avcs/models/stp_gui.py`, `benchmarks/results/stp_gui_real_ab.json`, *real decoded `119`-ep MP4 frames*, `6,062` train / `804` pinned val pairs, `12×16` gray + `cursor_pre`/`prev_action`, `seed=42`, strictly causal inference): causal policy `macro_recall` **`26.88% → 33.40% (+6.52 pts)`**, `interaction` **`14/97 (14.43%) → 17/97 (17.53%)`** (`right_click 0/3 → 2/3`, `hotkey 0/21 → 1/21`, `mouse_move 550 → 555/575`, `micro 79.48% → 78.23%`). Offline Inverse Dynamics `(s_t, s_{t+1}) → a_t` reached **`81.34%` micro / `53.26%` macro / `45/97 (46.39%)` interaction** (`left_click 18/36`, `right_click 3/3`, `double_click 3/5`, `hotkey 7/21`, `scroll 1/8`, `type_text 13/15`). *Caveat:* single seed, tiny rare counts (`right_click n=3`, `double_click n=5`, `stop` absent from `(t,t+1)` pairs), `12×16` gray proxy — multi-seed + 3B feature integration gate still pending.

---

## 6. Next Experiments (Strict Single-Variable Discipline)
1. **Action-geometry run (`avcs-win11-action-geometry-train`):** **DONE & AUDITED** (`49.09%` Win action acc, `drag_start` P50 `499 → 11.5 px`, `left_click` `24/36 <=15px`, Showdown-100 `69%` strict / `64%` sharp).
2. **Run full `557`-sample Showdown** on Ep4 (`851d1440...`) via `runs/kaggle_confirmatory_557_eval` (bugs in `run_eval_kernel.py` fixed locally: added `source_root/kaggle` to `sys.path` and graceful check for `remove_fp16_overflow_guards`). **BLOCKED on Kaggle weekly GPU quota (`30.00/30.00 h` reached on 2026-12-23)** — push immediately once quota resets. Hard bar: **beat `63.55%` untouched `GUI-Actor-3B` baseline**.
3. **Single-variable A/B: `--exclude-mouse-move-spatial-loss` (`AVCS_STEP4_EXCLUDE_MOUSE_MOVE_SPATIAL_LOSS=1`)** — **DONE & AUDITED (`avcs-win11-no-mouse-move-spatial-ab`, `af64ad2d`):** HUGE grounding win (`98.1%` Windows clicks+drag, `left_click 36/36`, Showdown-100 `72%` / soft `59%`), but action head shifted heavily to `mouse_move` (`macro_recall 28.97% → 21.41%`, `left_click 24/36 → 8/36`).
4. **Action-head calibration on frozen Job B pointer/LoRA weights (`af64ad2d`)** + fix `[VAL]` `sp_mask` denominator bugs in `kaggle/train_vla_gui_actor.py` (separate `val_sp_mask` metrics from `Val Loss` and include `exclude_mouse_move_spatial_loss` / `guard_score_mode` in `run_metadata` allow-list). Also run full `557`-sample Showdown on `af64ad2d` (alongside `851d1440`) — hard bar: **beat `63.55%` untouched `GUI-Actor-3B` baseline**.
5. **Re-measure L4 / RTX 4090 (and merged fine-tuned LoRA weights) with `AVCS_STATIC_PREFIX_CACHE=1`** (T4 v2 `COMPLETE`: `862.14 ms` `guards=1` / `813.75 ms` `guards=0` at `752,640 px`, `5.63×` vs v1; `598.47 ms` at `501,760 px`, `8.46×` vs v1).
6. **Wire `VerifiableGUIRewardLoss` as a controlled post-SFT stage** (or small auxiliary RL weight) once the frozen-pointer action-head calibration finishes.
7. **Close the data gap:** record targeted `stop` endings (currently only `10/102` train eps), `right_click`, `double_click`, `drag_start`, underrepresented hotkeys (`ctrl+a`/`v`/`w`/`s`/`t`/`f`), and at least one additional resolution/DPI (`1080p` / `1.25×`).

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
