# Active VLA audit — 2026-12-26

## Scope and provenance

Audit target: `f3550d1`, `option-a-p0-fixes`. Remote was also checked: it has
advanced to `d310a4e`, a documentation-only commit; production code is unchanged.
The user's working tree already contains unrelated modifications. No production
code was edited before this report. CPU repros use tiny tensors, stub models or
temporary files, never desktop actuation. They do not measure model quality.
`runs/golden_corpus_119` and secrets are excluded from this work.

Current training results are in `PHASE1_EVAL_STATUS.md` and
`VLA_FRONTIER_3B_RESEARCH.md`. Base-backbone grounding, trained action heads,
fine-tuned grounding, and WiSE-FT are different configurations. Full Showdown-557
is still a development split, not an independent confirmatory test.

Local environment: Python 3.14.7, torch 2.14.1+cpu, transformers 4.51.3,
pytest 9.2.0, numpy 2.5.4; CUDA unavailable. Kaggle CLI listing succeeded.
Real GPU results from this audit are pending, not inferred from older runs.

## Ranked findings before fixes

No P0 grant bypass is confirmed. `click` and `left_click` remain separate grants.
The active live wrapper checks finite confidence for non-point actions; generic
legacy kernel behavior must not be confused with that wrapper.

### P1-01 — clip history can include future frames and rewind

- Location: `avcs/runtime/vla_engine.py:771`, `:858-876`;
  `avcs/runtime/vla_server.py:1194-1200`.
- Decoder pushes independently of queued inference. `_act_unlocked` only compares
  the request's sequence against the last arrival, then appends an older frame.
- CPU repro: push frames 1, 2, 3, then infer request 2. Spy model sees
  `[1, 2, 3, 2]`, and `_session_clip_last_seq` becomes 2. This breaks causal
  conditioning and source-frame/motor-context association.
- Fix: store frame identities with arrival history; take a snapshot ending at the
  requested frame, never append an already-buffered stale request; reject a
  request whose source frame has expired. Preserve opaque sequence IDs.

### P1-02 — clip LRU can evict an active inference session

- Location: `avcs/runtime/vla_engine.py:788-792`, `:860-864`.
- Rolling-memory LRU skips pinned sessions, but the separate clip LRU does not.
- CPU repro: capacity 1, pin session `s`, push another session. `s` is evicted.
- Fix: apply the existing active-session pin rule to clip eviction. Do not block
  decode behind the entire model forward; protect snapshot/update operations.

### P1-03 — PLI does not consistently latch decoder recovery

- Location: `avcs/runtime/video_stream.py:262-264`, `:299-301`.
- Empty access units and empty decode results request PLI but leave IDR sync
  usable. A following P-frame can reach inference without a replacement IDR.
- CPU decoder-stub repro: IDR decode returns no frames, requests PLI, then next
  P-frame returns RGB and is accepted. Observed `True / True`.
- Fix: invalidate/reset decoder context whenever recovery is requested, retain
  the failed sequence as needed, and accept only an IDR for recovery. Cover
  exceptions, empty payload, empty output, sequence gaps and successful recovery.

### P1-04 — masked-loss normalization depends on microbatch partition

- Location: `kaggle/train_vla_gui_actor.py:4108-4120`, `:4201`, `:4365-4380`;
  `avcs/models/vla_cortex.py:2701-2709`.
- Criterion already averages over active rows. Multiplying that average by the
  dataset active fraction again is only appropriate for singleton sampling;
  it overweights mixed microbatches. Equal averaging of differently sized chunks
  also changes the objective.
- CPU repro using the real criterion and trainer scaling: identical two rows,
  masks `[1, 0]`, uniform ten-class logits, global scale 2. Batch size 2 gives
  `4.605170249938965`; two singleton chunks give `2.3025851249694824`.
- Fix: weight each masked mean by its active-row count and total example count
  before applying the declared dataset correction. Treat auxiliary terms
  separately; verify gradients across partitions including all-masked chunks.

### P1-05 — padding changes action geometry features

- Location: `avcs/models/gui_actor_singlepass.py:1661-1665`.
- Entropy is normalized using padded batch width. The same two-patch observation
  has different action features when batched with a larger image.
- CPU repro at `_decode_temporal_and_actions`: `[0.5, 0.5]` gives normalized
  entropy 1.0; padding with two zeros gives 0.5, despite identical evidence.
- Fix: derive each row's patch count from valid patch coordinates, excluding the
  `(-1, -1)` padding sentinel. Check both forward paths through their shared head.

### P1-06 — STP auxiliary parameters bypass distributed/optimizer safeguards

- Location: `kaggle/train_vla_gui_actor.py:3912`, `:4027`, `:4065-4072`,
  `:4312-4336`, `:4414-4427`.
- STP is created after DDP wrapping and added to the optimizer after
  `trainable_params`/scheduler construction. Its parameters are neither DDP
  synchronized nor included in finite-gradient checking/clipping. A single
  warning about unused parameters cannot justify disabling DDP discovery.
- Repro by construction: compare IDs in the added optimizer group with the
  earlier `trainable_params` and DDP module; intersection is empty. This is a
  source-confirmed wiring defect; a two-T4 divergence measurement is pending.
- Episode matching checks only `episode_id`, not consecutive step IDs; STP may
  also be enabled without sequential sampling (`sequential_mode` depends on
  rolling memory), creating false transition pairs. Earlier state vectors can
  span optimizer updates, so feature drift is mixed with state change.
- Fix: first fail closed for unsupported distributed/non-sequential STP modes;
  include auxiliary parameters in optimizer safeguards/scheduling. Do not
  promote Priority 5 to a clean single-variable experiment: it changes three
  controls. Full synchronized STP requires a separately verified integration.

### P1-07 — checkpoint replacement is non-atomic

- Location: `kaggle/train_vla_gui_actor.py:4895`, `:4902`.
- Rank zero writes directly to the final epoch and best paths. Serialization or
  disk failure destroys the previous best. A DDP barrier does not make I/O atomic.
- CPU repro: save valid checkpoint, inject a serialization exception on overwrite.
  Previous bytes preserved: `False`.
- Fix: serialize to a unique sibling temporary file, flush/fsync, then atomic
  replace; clean temporary file on failure; retain the old best on failure.

### P1-08 — local click retry reuses old grounding

- Location: `avcs_sdk/run_live_agent.py:705-737`.
- After two failed ripple checks, the local path reauthorizes old confidence,
  coordinate and `eye_frame` and repeats the click. New `retry_before` pixels are
  used only for subsequent verification. A moved target can receive a stale click.
- Repro coverage already in `tests/test_sdk_live_agent.py:524`: fixture expects
  two clicks from a single model proposal. No live cursor used in this audit.
- Fix: never issue an extra motor command from that evidence. Return to fresh
  observation/inference under the existing unverified-action limit. Preserve CLI
  compatibility and all grant checks.

### P2 — follow-up risks and evidence limitations

1. `kaggle/train_vla_gui_actor.py:2135`, `:2150`: ShowUI image failures silently
   skip; final print lacks unique-screen/rejection counts. Log counted rejection
   categories with bounded examples, not full dataset contents.
2. `avcs/models/gui_actor_singlepass.py:156-168`, `:199-206`: clamp hooks erase
   internal NaN/Inf before final `backbone_overflow` checks. An output overflow
   count of zero is not proof no hooks corrected internal overflow. Benchmark
   telemetry must make this distinction; keep guards enabled by default.
3. `avcs/models/gui_actor_singlepass.py:1435-1461`: LoRA merge is destructive and
   has no unmerge API. FP16 rounding drift needs real-weight measurement. Repeated
   merge cannot apply the same adapter twice because wrappers are removed.
4. `avcs/models/gui_actor_singlepass.py:778-815`, `:833-851`, `:976-1000`:
   budgets below one 28x28 patch cannot be honored; uncapped calls retain previous
   `min_pixels`, so tiny-image preprocessing can depend on call history. Validate
   impossible budgets and test real processor/mRoPE, not only processor stubs.
5. `avcs/models/gui_actor_singlepass.py:2426-2729`: clip path omits the single-frame
   token-pruner gate and static prefix cache. One-frame parity is conditional on
   configuration. Do not claim equivalence with pruning enabled.
6. Same file `:2602-2615`: KV compression occurs AFTER full prefill; the returned
   compressed cache is not reused by the next engine call. Saved cache bytes do
   not imply reduced prefill peak VRAM, faster inference, or persistent KV reuse.
7. `vla_server.py:1239-1253`: disconnect does not clear engine session state;
   storage is bounded by LRUs but stale caller-chosen session IDs can survive.
   Cleanup needs connection ownership semantics to avoid resetting another client.
8. `vla_server.py:1223-1235`: malformed JSON config values can terminate a socket
   instead of returning structured WAIT; no actuation bypass demonstrated.
9. `.github/workflows/ci.yml:26-28` runs four files only. Model, clip, H.264,
   motor-context and live-agent regression coverage is absent from CI.

## Baseline and GPU verification status

Full working-tree baseline started before code edits:
` .venv\Scripts\python.exe -m pytest tests/ -q --durations=20 --junitxml=runs/staff_audit/baseline.xml `
Log: `runs/staff_audit/baseline.log`. Result pending at initial report publication.
This is a working-tree baseline, not a clean-commit result; the tree already
contains user changes. Slow/flaky classification requires results or repetition.

`sp_mask` validation denominators are already corrected in current code
(`train_vla_gui_actor.py:4610-4669`); do not re-report the old denominator bug.
Training patch accuracy remains an average of microbatch accuracies. Keep
`find_unused_parameters=True` until all supported conditional branches have been
tested with DDP, especially payload heads and optional memory/pruning paths.

GPU plan: untouched base backbone, no trained checkpoint, recorded software/GPU
versions and source SHA; 1/2/4-frame clip cells with protected latest frame;
original/H.264RGB CRF18/H.264 CRF22/JPEG68 paired Showdown outcomes; repeated and
changing-query prefix cells; guarded/un-guarded latency cells; partial ViT-window
feasibility with global-attention caveat. P50/P90/P99 require synchronized timings;
Wilson intervals apply to accuracy, not latency. No GPU outcome claimed yet.

## Implementation ledger

### Full-duplex steering audit addendum (f25b4b9)

P1 motor cancellation gap: `avcs_sdk/hand_motor.py:682,709,745` checks the
hardware failsafe but does not consult `stream_guard` before keyboard dispatch.
Setting the callback false blocks streamed pointer actions but not `key`,
`hotkey`, or `type_text`. A partially entered chord also needs guaranteed key-up
cleanup if cancelled. `scroll` checks once before two separate axis events
(line 641); cancellation between them permits the second axis. Proposed fix:
share a non-positional stream-dispatch guard, check it before each keyboard
key-down and each wheel event, and release held keys in finally blocks.
Tests will mock Win32 injection and assert the event sequence; they must never
inject input into the user's desktop or be reported as live Windows evidence.

P1: `avcs/runtime/vla_server.py:1097` awaits inference while the receive loop
updates the instruction at line 1244. The old result is then emitted as an
action at line 1129 without checking whether its goal has been superseded.
Repro: block an inference handler, send a config with a different instruction,
wait for the configured acknowledgement, then release the handler. The old
authorized click is delivered after the acknowledgement. A -> B -> A also
requires a monotonic revision; comparing instruction strings is insufficient.
Proposed fix: revision-fence queued/in-flight H.264 proposals and add an explicit
STOP control message. This server boundary cannot retract an already-delivered
action: client-side invalidation and a local motor interruption boundary remain
required before claiming end-to-end full duplex. Native audio is not implemented
by this change.

Not started at initial report publication; subsequent work is isolated in
`C:/Users/nandk/AVCS-audit/` worktrees based on f25b4b9. The user's existing
uncommitted changes in the main checkout have not been incorporated into these
branches or overwritten.

| Fix | Before regression | After selected suites | Status |
| --- | --- | --- | --- |
| H.264 recovery latch | 1 failed, 3 passed | 13 passed | Local h264 worktree |
| Clip arrival order / active-session eviction | 4 failed | 20 passed | Local clip worktree |
| Padding-dependent action geometry | 1 failed | 45 passed | Local padding worktree; real GPU pending |
| Atomic training checkpoint replacement | 2 failed, 1 passed | 3 passed | Local checkpoint worktree |
| Suppress blind click retry | 1 failed | 64 passed, 1 failed | Retry worktree; authorization dependency remains |
| H.264 goal supersession and STOP latch | 2 failed | 12 passed | Pushed b5a545e, codex/audit-duplex-goal-fence |

Logs are under `runs/staff_audit/`, named `<fix>_before.log` and
`<fix>_after.log` (the geometry files use the `padding` prefix).
The retry-suite failure is the existing committed bridge's handling of an
explicit `authorized=False` response. The main working tree already contains
the user's refusal check in `avcs_sdk/local_vla_bridge.py`; preserve it rather
than claiming that existing change as a new fix.

The full baseline completed with **844 passed, 15 failed**, 46 warnings, in
1636.22 seconds; see `baseline.log` and `baseline.xml`. This is a working-tree
baseline, not a hermetic commit result: concurrent user edits occurred during
the run. Four failures were unsupported async tests with pytest-asyncio absent
(the dependency has since been installed); six were the OpenVINO wrapper's
missing `detach_action_from_backbone`; the remaining five were an HTTP fallback,
a timing assertion, legacy GUI configuration, an unbound overfit-check variable,
and an ingestion exclusion test. Do not claim the suite is green.

f25b4b9 already addresses ShowUI skip accounting, STP gradient synchronization,
optimizer/scheduler group order, auxiliary-loss normalization separation, and
malformed H.264 config handling. Earlier audit entries describe the original
snapshot and must not be read as all still open on this newer commit.

The full-duplex branch is remotely available and contains only the server fix,
its regression tests, and `docs/VLA_FULL_DUPLEX.md`. Its draft PR has **not** been
created: the available browser is signed out of GitHub and no authenticated
PR connector/CLI was available. Git push succeeded using existing Git access.
No merge or deployment was performed. Client-side revocation, local motor
interruption and voice integration remain open. No real T4 run has been launched
or measured in this audit session; CPU tests do not establish model accuracy,
GPU speed or end-to-end desktop latency.
# Follow-up cancellation race

The current `ContinuousVLAFrameStream` receiver checks the cancellation cutoff
before enqueueing a result. Cancellation can occur after that check or after a
consumer removes a result from the queue. `next_result()` currently checks only
frame age and motor completion, allowing a cancelled proposal through. Reproduce
by cancelling a sequence during queue delivery, then returning that already
dequeued item. Add a cutoff check under `_latest_lock` at the consumer boundary
and verify that it skips the old result and returns a subsequent valid result.

Implemented the consumer cutoff check under `_latest_lock` and added
`is_sequence_current()` for proposals that have already reached the live agent.
The live agent now checks it with the existing age checks before dispatch.
Regression evidence demonstrates the original failure (cancelled sequence 1 was
returned instead of sequence 2), skipping the revoked item after the fix, and
zero mocked motor clicks when cancellation occurs after consumption. Running
`python -m pytest tests/test_stream_cancel_delivery.py tests/test_sdk_live_agent.py
tests/test_corpus_cleaner_and_barge_in.py -q` passed 46 tests with one dependency
deprecation warning. The saved output is `runs/staff_audit/cancel_delivery_after.log`.
These changes are in the main working tree and have not been committed or
deployed. They establish cancellation checks at these boundaries. They do not
measure Windows interruption latency or retract input already dispatched.

Input-validation follow-up: `cancel_pending()` coerced the cutoff with `int()`.
Strings and fractions could silently mutate cancellation state, and infinity
raised an inconsistent exception. Eight invalid-input regression cases produced
five failures before correction. Match the server protocol by accepting only
non-negative Python integers or `None` before mutating any local state.
After that fix, the cancellation, live-agent and corpus/barge-in regression
suites passed 54 tests with one dependency deprecation warning. This supersedes
the earlier 46-test run for those selected files. A full `tests/` run has also
been started and remains unverified until its final summary is available in
`runs/staff_audit/current_suite.log` and `current_suite.xml`. The full run began
before the cutoff-validation edit, so the targeted 54-test run supplies evidence
for that later edit.

## Checkpoint layout compatibility (audit before correction)

P1: `kaggle/train_vla_gui_actor.py:2974-2979` strips only the DDP `module.`
prefix. Gate 3 Kaggle version 8 failed before evaluating its first sample because
the checkpoint contains `backbone.model.language_model.layers.*` LoRA keys while
the pinned evaluator exposes `backbone.model.layers.*`. The failure log is
`runs/kaggle_gate3_v8_error/avcs-step-4-windows-gate-3-sequential-evaluation.log`.
This is a checkpoint loading failure, not an accuracy regression or a GPU timing
measurement. Reproduce with a tiny module using one layout and a checkpoint
using the other; no downloaded model is needed for that regression test.

Proposed correction: map only those two exact layer prefixes, only when the
destination key exists in the target state. Reject duplicate destinations,
shape mismatches, unknown keys and missing required tensors before copying
weights. Do not drop incompatible weights or relax capability checks. Real T4
verification remains necessary after CPU regression checks pass.

Correction evidence: `tests/test_checkpoint_layout_compatibility.py` failed all
eight cases before the change. Both namespace directions (with and without DDP
prefixes) now restore exact tensor values; collisions, unknown keys, wrong shapes
and missing required weights reject without copying weights into the existing
test model. The combined command below passed **122 tests in 236.29 seconds**:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_checkpoint_layout_compatibility.py tests/test_train_vla_gui_actor_preflight.py tests/test_gui_actor_singlepass.py tests/test_kaggle_step4_runner.py -q
```

Before/after logs: `runs/staff_audit/checkpoint_layout_before.log` and
`checkpoint_layout_after.log`. These are CPU correctness checks. The paired
Kaggle diagnostic was submitted as kernel version **10** after the source
dataset reported ready and its downloaded `SOURCE_REVISION` matched the staged
digest. GPU inference and accuracy results remain pending.

