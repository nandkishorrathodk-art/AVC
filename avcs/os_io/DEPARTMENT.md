# Department: OS I/O (`avcs.os_io`)

## 1. Responsibilities & Boundaries
- Windows capture and input integration behind platform-specific adapters.
- This layer supplies pixels and dispatches authorized typed actions; it is not
  a perception model or a task-success oracle.
- The active VLA must use RGB pixels and must not read DOM, accessibility
  trees, OCR, or window titles as model observations. Window metadata used by
  diagnostics must not enter inference/control decisions.
- Keep Win32 details behind the implemented adapter interfaces; distinguish
  successful input dispatch from a visually verified outcome.

## 2. Allowed Imports
- `ctypes`, `ctypes.windll`, `ctypes.wintypes` (guarded or Windows-only).
- `win32gui`, `win32con`, `win32api`, `win32process` (Windows-only).
- `PIL.Image`, `PIL.ImageDraw`.
- `avcs.protocol` (for action and coordinate interpretations).

## 3. Forbidden Imports
- Direct reliance on training pipelines (`avcs.train`).
- Direct dependency on deep learning vision architectures (`avcs.models.vla_cortex`).
- Orchestration planning logic (`avcs.runtime.planner`).

## 4. Sub-Agent Contract
- OS I/O is strictly isolated to prevent breaking non-Windows environments (such as Linux CI or Kaggle GPU runners).
- `avcs.data`, `avcs.models`, and `avcs.train` MUST NEVER eagerly import `avcs.os_io`.
- All higher-level agents in `avcs.runtime` interact with OS actuation exclusively through the `WindowsComputer` / `WindowsComputerAdapter` interfaces.
