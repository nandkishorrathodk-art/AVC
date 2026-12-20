"""Kaggle entry point for real Windows Stage 2 training (no synthetic fallback)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import zipfile

def main() -> None:
    mounted_root = Path("/kaggle/input/avcs-step4-v9-source")
    mounted_source = mounted_root / "avcs_source"
    source_root = Path("/tmp/avcs_source")
    if not (mounted_source / "SOURCE_REVISION").is_file():
        source_archive = mounted_root / "avcs_source.zip"
        with zipfile.ZipFile(source_archive) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise RuntimeError(f"Corrupt AVCS source bundle member: {bad_member}")
            for member in archive.infolist():
                candidate = (source_root / member.filename).resolve()
                if not candidate.is_relative_to(source_root.resolve()):
                    raise RuntimeError(f"Unsafe path in AVCS source bundle: {member.filename}")
            archive.extractall(source_root)
    else:
        source_root = mounted_source
    os.environ.update({
        "PYTHONUNBUFFERED": "1",
        "AVCS_SOURCE_BUNDLE_DIR": str(source_root),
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
    os.chdir(source_root)
    subprocess.run([sys.executable, "-u", "kaggle/run_step4_windows_stage2.py"], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
