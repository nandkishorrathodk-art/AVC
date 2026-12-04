# Computer Vision Project Layout

This layout is a framework-neutral starting point for a computer-vision model
that needs research, repeatable training, evaluation, and deployment. It keeps
the model implementation, experiment configuration, data, and generated
artifacts in separate places so a framework can be selected later without
reshaping the whole repository.

```text
cv-model/
├── README.md                     # Scope, setup, quickstart, supported workflows
├── pyproject.toml                # Package metadata, tooling, optional dependencies
├── uv.lock                       # Reproducible Python dependency resolution
├── .gitignore                    # Ignore local environments, datasets and model outputs
├── .env.example                  # Names of required settings, without secrets
├── configs/
│   ├── data/                     # Dataset sources, splits and preprocessing
│   ├── model/                    # Architecture and pretrained-weight settings
│   ├── train/                    # Optimizer, schedule, batch size and seed
│   ├── eval/                     # Metrics, thresholds and evaluation splits
│   └── deploy/                   # Runtime, device and serving settings
├── src/cv_model/
│   ├── data/                     # Dataset readers, transforms and validation
│   ├── models/                   # Model definitions and framework-neutral contracts
│   ├── backends/                 # Framework-specific implementations, once selected
│   ├── training/                 # Training loop, checkpoint and resume logic
│   ├── evaluation/               # Metrics, evaluators and prediction reports
│   ├── inference/                # Pre/post-processing and prediction API
│   └── export/                   # ONNX or other serving artifact exporters
├── scripts/                      # Thin CLI entry points that call src/cv_model
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── export.py
├── data/
│   ├── raw/                       # Immutable source data; not committed
│   ├── interim/                   # Temporary normalized or filtered data
│   └── processed/                 # Versioned/validated training-ready data
├── experiments/<run-id>/         # Config snapshot, commit, metrics and notes per run
├── artifacts/
│   ├── checkpoints/              # Local or registry-managed model checkpoints
│   ├── exports/                  # Deployment packages and model cards
│   └── predictions/              # Machine-generated evaluation outputs
├── notebooks/                    # Exploration only; promote reusable code into src/
├── tests/
│   ├── unit/                     # Transforms, model contracts and metric calculations
│   ├── integration/              # Data-to-model and checkpoint round-trip checks
│   └── smoke/                    # Small train, evaluate and inference workflows
├── deploy/
│   ├── docker/                   # Container build definitions
│   ├── serving/                  # API or batch-serving adapters
│   └── examples/                 # Minimal local inference examples
└── docs/
    ├── architecture.md           # Model and data-flow decisions
    ├── dataset-card.md           # Dataset sources, splits, rights and known gaps
    ├── model-card.md             # Intended use, metrics, limits and provenance
    ├── training.md               # Reproducible training procedure
    └── deployment.md             # Packaging, hardware and rollback procedure
```

## Responsibilities

- **Root:** Keep only the project entry points, build/dependency metadata,
  repository policy files, and short launch commands. The README should point
  to the detailed workflow docs.
- **`configs/`:** Store declarative settings, not executable training code.
  Split data, model, training, evaluation, and deployment options so each run
  can record the exact files it used.
- **`src/cv_model/`:** Put reusable importable implementation here. Keep the
  public prediction contract stable; place framework-specific modules behind
  `backends/` only after choosing a framework.
- **`scripts/`:** Keep command-line wrappers thin. Training, evaluation and
  export behavior belongs in the package so it can also be called from tests
  and other tools.
- **`data/`:** Keep downloaded originals immutable and out of Git. Record source,
  license, version, split, and preprocessing lineage in a dataset manifest.
- **`experiments/`:** Save a run ID, config snapshot, code revision, data
  version, random seed, environment, metrics, and checkpoint reference for each
  experiment. Do not hand-edit generated run records.
- **`artifacts/`:** Keep large checkpoints and exports out of ordinary source
  control. Publish durable artifacts to an explicit model or artifact registry
  when one is selected.
- **`tests/`:** Cover shape/dtype contracts, deterministic transforms, metric
  calculations, checkpoint loading, and one small end-to-end inference path.
- **`deploy/`:** Package inference and serving separately from training so
  deployment dependencies stay small and the same exported artifact can be
  promoted between environments.
- **`docs/`:** Keep architecture decisions, dataset provenance, model limits,
  training instructions, and deployment procedures reviewable alongside code.

## Framework Choice

The repository can start with a small, stable model API (`forward`,
`predict`, and checkpoint metadata) while the framework is undecided. Keep
configuration and dataset contracts independent of tensor-library details.
When the framework is selected, put its implementation and optional
dependencies behind `backends/`; avoid introducing a plugin system until a
second backend is actually needed.

## Artifact and Run Rules

- Keep raw data, credentials, caches, checkpoints, and large prediction dumps
  out of Git. Add an explicit ignore rule before generating them.
- Every reported result should identify the config, code revision, dataset
  version/split, seed, metric definition, and checkpoint.
- Store a checkpoint with enough metadata to load it: model schema/version,
  preprocessing contract, label map, and framework/runtime version.
- Track small summaries and plots needed to review a result; keep large arrays
  and full predictions in the artifact store.
- Make inference input/output schemas explicit and test preprocessing and
  post-processing with representative fixtures.
