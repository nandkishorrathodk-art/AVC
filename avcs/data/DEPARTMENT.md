# Department: Data (`avcs.data`)

## 1. Responsibilities & Boundaries
- Dataset representations, loaders, collators, and LeRobot v3 serialization.
- Recorder QA and admission checks for frame/event synchronization, freshness,
  provenance, and episode integrity. See `docs/PHASE2_DATA_QUALITY.md`.
- Synthetic fixtures and multi-source builders are diagnostics or training
  utilities; synthetic passes do not count as human Golden episodes.
- Production training ingestion must fail closed when required real data or
  held-out manifests are absent. Report source counts and fingerprint-check
  scope; metadata filtering alone does not prove image-level isolation.

## 2. Allowed Imports
- Standard Library (`pathlib`, `json`, `dataclasses`, `time`, `typing`).
- `torch`, `torch.utils.data.Dataset`, `torch.utils.data.DataLoader`.
- `numpy`, `PIL.Image`.
- `pyarrow`, `pyarrow.parquet`.
- `avcs.protocol` (for action and coordinate schemas).

## 3. Forbidden Imports
- STRICT LINUX/KAGGLE SAFE: NEVER eagerly import Windows-only modules (`win32gui`, `win32api`, `ctypes.windll`, `avcs.os_io`).
- NEVER import runtime autopilot execution engines (`avcs.runtime.runner`).

## 4. Sub-Agent Contract
- Produces normalized, sanitized trajectory batches for model training (`avcs.train`) and evaluation (`avcs.eval`).
- Guarantees 100% clean imports on headless Linux and Kaggle GPU notebook instances.
