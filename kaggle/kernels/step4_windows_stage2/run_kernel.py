"""Kaggle entry point for real Windows Stage 2 training (no synthetic fallback)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

def main() -> None:
    os.environ.update({
        "PYTHONUNBUFFERED": "1",
        "AVCS_SOURCE_BUNDLE_DIR": "/kaggle/input/avcs-step4-v9-source/avcs_source",
        "AVCS_STEP4_USE_TEACHER_FACTORY": "0",
        "AVCS_STEP4_ALLOW_TEACHER_FALLBACK": "0",
        "AVCS_STEP4_GROUNDING_REPLAY_SAMPLES": "1200",
        "AVCS_STEP4_WINDOWS_MIX_RATIO": "0.40",
        "AVCS_STEP4_EPOCHS": "3",
        "AVCS_STEP4_MAX_PIXELS": "752640",
        "AVCS_STEP4_LORA_LAYERS": "8",
        "AVCS_STEP4_LORA_R": "16",
        "AVCS_STEP4_LR": "3e-4",
        "AVCS_STEP4_BACKBONE_LR": "1e-5",
        "AVCS_STEP4_HEAD_WARMUP_STEPS": "50",
        "AVCS_STEP4_SUBGOAL_DROPOUT": "0.5",
        "AVCS_STEP4_CLASS_MAX_WEIGHT": "12.0",
        "AVCS_STEP4_ZIP_BEST_ONLY": "1",
    })
    os.chdir("/kaggle/input/avcs-step4-v9-source/avcs_source")
    subprocess.run([sys.executable, "-u", "kaggle/run_step4_windows_stage2.py"], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
