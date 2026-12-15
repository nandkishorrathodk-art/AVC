# Contributing to AVC

AVC is a research prototype with locked architecture contracts. We welcome focused bug fixes, tests, documentation, benchmark reproducibility, and small improvements that preserve the active design.

## Before you start

- Read `AGENTS.md` and `docs/architecture/ARCHITECTURE_DECISIONS.md`.
- Treat the active AVCS path as Pure-RGB: no DOM, accessibility trees, external OCR, Set-of-Marks overlays, or cloud fallback.
- Do not mix legacy prototype metrics with active 3B VLA measurements.
- Keep capability execution fail-closed. Never grant mouse or keyboard actuation without an explicit user-controlled path.

## Development setup

```bash
git clone https://github.com/nandkishorrathodk-art/AVC.git
cd AVC
python -m pip install -e ".[dev]"
python -m pytest tests/test_linux_import_safety.py tests/test_phase1_eval_harness.py -q
```

Optional desktop and VLA dependencies require the relevant extras:

```bash
python -m pip install -e ".[desktop]"
python -m pip install -e ".[vla]"
```

## Making a change

1. Open or reference an issue for behavioral changes.
2. Keep changes scoped and add or update the smallest relevant test set.
3. Run the targeted tests before opening a pull request.
4. For benchmark changes, document hardware, checkpoint SHA, input size, metric, sample count, and confidence interval.
5. Never commit credentials, private datasets, model artifacts, or restricted test data.

## Pull requests

Describe the problem, the implementation, and the validation performed. Include screenshots or a short recording for user-interface changes. If a result is still experimental or a gate remains unmet, state that clearly.

## Good first contributions

- Documentation accuracy and broken-link fixes
- Copy-pasteable setup examples
- Smoke-test and import-safety coverage
- Issue reproduction helpers
- Benchmark visualization and report formatting
- Non-executable demo improvements

Do not claim or imply full OSWorld, desktop latency, or production readiness until the corresponding repository gate passes.
