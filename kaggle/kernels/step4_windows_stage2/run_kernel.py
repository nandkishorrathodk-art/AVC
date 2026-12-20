"""Kaggle entry point for real Windows Stage 2 training (no synthetic fallback)."""
from __future__ import annotations

import base64
import os
from pathlib import Path
import subprocess
import sys

REPO_URL = "https://github.com/nandkishorrathodk-art/AVC.git"
BRANCH = "option-a-p0-fixes"
REPO_DIR = Path("/tmp/AVC")


def _private_git_environment() -> dict[str, str]:
    token = ""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = str(UserSecretsClient().get_secret("GITHUB_TOKEN") or "").strip()
    except Exception:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "Attach Kaggle Secret GITHUB_TOKEN with read-only access to the private AVCS repository."
        )
    basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    env = os.environ.copy()
    env.update({
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
    })
    return env


def main() -> None:
    env = _private_git_environment()
    os.environ.update({
        "PYTHONUNBUFFERED": "1",
        "AVCS_GIT_REPO": REPO_URL,
        "AVCS_GIT_BRANCH": BRANCH,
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
    if REPO_DIR.exists():
        subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH], check=True, env=env)
        subprocess.run(["git", "-C", str(REPO_DIR), "checkout", BRANCH], check=True, env=env)
        subprocess.run(["git", "-C", str(REPO_DIR), "pull", "origin", BRANCH], check=True, env=env)
    else:
        subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, str(REPO_DIR)], check=True, env=env)
    subprocess.run(["git", "-C", str(REPO_DIR), "log", "-1", "--format=%H%n%s"], check=True)
    os.chdir(REPO_DIR)
    subprocess.run([sys.executable, "-u", "kaggle/run_step4_windows_stage2.py"], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
