# Department: Eval (`avcs.eval`)

## 1. Responsibilities & Boundaries
- Evaluation runners, offline trajectory scoring, confidence intervals, and
  latency instrumentation for several separate model paths.
- Keep synthetic fixtures, lightweight policies, and production 3B checkpoint
  results explicitly separate. Record checkpoint hash, dataset/split, sample
  coverage, scoring rule, device, and timing scope.
- Showdown Dev is development evidence, not a locked confirmatory test. A gate
  cannot pass on incomplete sample coverage or a benchmark used for model or
  pointer-strategy selection. See `docs/PHASE1_EVAL_STATUS.md`.
- A model-call timer is not full capture-to-action latency; report the measured
  stages and end-to-end scope separately.

## 2. Allowed Imports
- Standard Library (`math`, `statistics`, `dataclasses`, `typing`, `time`, `json`, `pathlib`).
- `avcs.protocol` (for action and coordinate evaluations).
- `avcs.models`, `avcs.data`, `avcs.runtime` (for evaluating model accuracy and agent execution).

## 3. Forbidden Imports
- Unsandboxed physical OS clicks (all evaluation actuation must be mocked or executed in dry-run mode).
- Training loop logic (`avcs.train`).

## 4. Sub-Agent Contract
- Provides reproducible scoring and uncertainty estimates with explicit scope.
- Do not describe the `<350 ms` target as an achieved SLA: production 3B
  measurements currently exceed it substantially.
