# Department: Train (`avcs.train`)

## 1. Responsibilities & Boundaries
- Training routines, optimizers, validation, checkpointing, and metrics for
  multiple separately named model paths.
- Step 4 Windows Stage 2 training uses the single local VLA policy. Keep whole
  Windows episodes contiguous for recurrent summary state and split by episode.
- DAgger/GRPO and scaled multi-source runs are future/experimental stages; do
  not describe them as completed production training.
- Production launchers must fail closed on missing real data. Record sample
  provenance, checkpoint identity, and evaluation split; never use synthetic
  fallback as evidence of a real-data training run.
- Kaggle GPU runs consume user quota and must follow explicit authorization in
  the active task; no run is launched merely because a runner exists.

## 2. Allowed Imports
- Standard Library (`os`, `sys`, `time`, `pathlib`, `typing`, `json`).
- `torch`, `torch.optim`, `torch.cuda`.
- `avcs.protocol`, `avcs.models`, `avcs.data`.

## 3. Forbidden Imports
- STRICT LINUX/KAGGLE SAFE: NEVER eagerly import Windows-only modules (`win32gui`, `ctypes.windll`, `avcs.os_io`).
- NEVER import live Windows desktop runners (`avcs.runtime.runner`).

## 4. Sub-Agent Contract
- Names the exact architecture, base revision, data sources/splits, trainable
  modules, and checkpoint hash for each run.
- Separates training telemetry from held-out evaluation and serving latency.
- Runs headless where supported; GPU availability does not imply that any
  roadmap gate has passed.
