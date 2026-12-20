# Step 4 full-557 development evaluation

This isolated Kaggle script kernel evaluates one checkpoint only. It contains
no training entry point. The expected SHA-256 is pinned in `run_kernel.py`; it
can be overridden with `AVCS_EXPECTED_CHECKPOINT_SHA256` or
`--expected-checkpoint-sha256`. The checkpoint must be attached in the private dataset named
in `kernel-metadata.json`; the private source dataset must contain both
`kaggle/eval_gui_actor_showdown.py` and
`kaggle/eval_step4_checkpoint_full557.py`.

The wrapper requires exactly one checkpoint matching that digest, uses the
existing pinned-hash evaluator, and rejects any report other than complete
557/557 coverage with zero skipped rows, development role, and
`confirmatory=false` / `gate_eligible=false`. Results are Showdown Dev
development measurements, never a confirmatory Gate 1 pass.

Run locally from this folder with `python run_kernel.py --help`. Upload with
`kaggle kernels push -p kaggle/kernels/step4_full557_eval` after creating the
private checkpoint dataset. No cloud run is
performed by this change.
