"""Measure a live Windows Notepad save through the production streaming client."""
from __future__ import annotations

import argparse
import codecs
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen


EXPECTED_TEXT = "Meeting moved to Friday."
ROOT = Path(__file__).resolve().parents[1]


def check_saved_file(target: Path) -> str:
    if not target.is_file():
        return "file_missing"
    data = target.read_bytes()
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    try:
        content = data.decode(encoding)
    except UnicodeDecodeError:
        return "content_mismatch"
    return "verified" if content == EXPECTED_TEXT else "content_mismatch"


def run_trial(base_url: str, checkpoint_sha256: str, trial_dir: Path) -> dict:
    if sys.platform != "win32":
        raise RuntimeError("This trial needs a Windows desktop.")
    with urlopen(base_url.rstrip("/") + "/health", timeout=10) as response:
        health = json.load(response)
    if (health.get("checkpoint_loaded") is not True
            or health.get("dry_run") is not False
            or health.get("checkpoint_sha256") != checkpoint_sha256
            or health.get("model_backend") != "gui_actor_3b"
            or health.get("max_pixels") != 752640
            or health.get("has_custom_handler") or health.get("has_cuda_graph")):
        raise RuntimeError("Serving configuration does not match the requested 752,640-pixel checkpoint.")

    trial_dir = trial_dir.resolve()
    trial_dir.mkdir(parents=True, exist_ok=False)
    draft = trial_dir / "untitled.txt"
    target = trial_dir / "minutes.txt"
    draft.touch(exist_ok=False)
    stream_path = trial_dir / "stream.json"
    goal = (f'In the open Notepad document, type exactly "{EXPECTED_TEXT}". '
            f'Save As "{target}" and stop.')
    subprocess.Popen(["notepad.exe", str(draft)], cwd=trial_dir)
    time.sleep(3)
    user32 = ctypes.windll.user32
    width, height = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    cursor = (width * 9 // 10, height * 8 // 10)
    if not user32.SetCursorPos(*cursor):
        raise OSError("Could not set the trial starting cursor.")
    command = [sys.executable, "-u", "-m", "avcs_sdk.run_live_agent", "--live",
               "--base-url", base_url, "--goal", goal, "--max-turns", "30",
               "--stream-report", str(stream_path), "--grant",
               "mouse_move", "click", "left_click", "double_click", "type_text", "hotkey", "press_key"]
    try:
        with (trial_dir / "agent.log").open("x", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        termination = "exited" if process.returncode == 0 else f"exit_{process.returncode}"
    except subprocess.TimeoutExpired:
        termination = "timeout"
    stream = json.loads(stream_path.read_bytes()) if stream_path.is_file() else {}
    model = stream.get("model") or {}
    stats = stream.get("stream") or {}
    valid = (termination == "exited" and stream.get("execution_error") is False
             and stream.get("dry_run") is False and stream.get("capture_source") == "desktop"
             and model.get("checkpoint_sha256") == checkpoint_sha256
             and stats.get("responses_matched", 0) > 0)
    outcome = check_saved_file(target)
    result = dict(goal=goal, checkpoint_sha256=checkpoint_sha256, screen_size=[width, height],
                  starting_cursor=cursor, termination=termination, file_check=outcome,
                  valid_live_trial=valid, task_completed=valid and outcome == "verified",
                  terminal_proposal=stream.get("terminal_proposal"),
                  capture_to_decision_p50_ms=stats.get("frame_age_p50_ms"),
                  capture_to_decision_p95_ms=stats.get("frame_age_p95_ms"),
                  capture_to_completion_p95_ms=stats.get("capture_to_completion_p95_ms"),
                  actions_completed=stats.get("actions_completed"),
                  stale_predictions=stats.get("predictions_stale_at_decision"))
    (trial_dir / "outcome.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--trial-dir", required=True, type=Path, help="Fresh directory for this trial")
    args = parser.parse_args()
    if len(args.checkpoint_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.checkpoint_sha256):
        parser.error("Expected a lowercase SHA-256 digest")
    result = run_trial(args.base_url, args.checkpoint_sha256, args.trial_dir)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["task_completed"] else 1)
