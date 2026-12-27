"""Checkpoint-only, all-sequential-step Windows Gate 3 evaluation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

EXPECTED_SHA256 = "44d569ee3f00b2d32a4b174e58d561e738943e4a6c6af35479e74f7f3d024392"
INPUT_ROOT = Path("/kaggle/input")
SOURCE_SHA256 = "BUILD_WITH_PREPARE_STEP4_RGB_EVAL"
MAX_PIXELS = 752640
# V14 checkpoint split, counted independently during the local RGB preflight.
EXPECTED_STEPS = {
    "ep_199e6bbfc6": 126, "ep_2130c0e2f9": 39, "ep_4732ba362c": 33, "ep_4add83337f": 95,
    "ep_520446186b": 49, "ep_6741371b15": 43, "ep_68fa664d43": 40, "ep_715639e533": 156,
    "ep_7964cf3ac7": 59, "ep_a816802af9": 20, "ep_b267803052": 48, "ep_b3de16b556": 88,
    "ep_d54aa3ea07": 67, "ep_dc4523a20b": 55, "ep_e98c82ada4": 73, "ep_ea7047d0d8": 51,
}
EXPECTED_ACTIONS = {
    "left_click": 52, "right_click": 6, "double_click": 9, "mouse_move": 827, "drag_start": 11,
    "scroll": 11, "hotkey": 9, "type_text": 20, "wait": 92, "stop": 5,
}


def source_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for name in sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()):
        if name != "SOURCE_REVISION":
            digest.update(f"{sha256(root / name)}  {name}\n".encode())
    return digest.hexdigest()


def verify_report(report: dict, prior_context: str = "motor") -> None:
    if prior_context not in ("recorded", "motor"):
        raise ValueError("Unsupported diagnostic prior context")
    expected = {
        "sampling_mode": "all_sequential_steps", "checkpoint_loaded": True,
        "training_performed": False, "dry_run": False, "model_backend": "gui_actor_3b",
        "held_out_validation_passed": True, "micro_batch_size": 1,
        "evaluation_action_suffix_enabled": False, "evaluation_prior_context": prior_context,
        "max_pixels": MAX_PIXELS, "evaluation_episode_ids": sorted(EXPECTED_STEPS),
        "episode_count": len(EXPECTED_STEPS), "evaluation_samples": sum(EXPECTED_STEPS.values()),
    }
    for key, value in expected.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise RuntimeError(f"Unexpected {key} in V14 evaluation")
    if (report.get("checkpoint_provenance") or {}).get("sha256") != EXPECTED_SHA256:
        raise RuntimeError("Unexpected checkpoint digest")
    counts = report.get("evaluated_rgb_by_episode") or {}
    if set(counts) != set(EXPECTED_STEPS):
        raise RuntimeError("Missing or extra RGB episodes")
    for episode, steps in EXPECTED_STEPS.items():
        if any(counts[episode].get(k) != steps for k in ("decoded_frames", "spatially_nonuniform_frames")):
            raise RuntimeError(f"Invalid RGB coverage for {episode}")
    recall = report.get("per_primitive_recall") or {}
    confusion = report.get("confusion_matrix") or {}
    if set(recall) != set(EXPECTED_ACTIONS) or set(confusion) != set(EXPECTED_ACTIONS):
        raise RuntimeError("Incomplete action coverage in V14 evaluation")
    for action, support in EXPECTED_ACTIONS.items():
        row = confusion[action]
        if (not isinstance(row, dict) or set(row) - set(EXPECTED_ACTIONS)
                or any(type(n) is not int or n < 0 for n in row.values())
                or sum(row.values()) != support):
            raise RuntimeError(f"Invalid action confusion counts for {action}")
        correct = row.get(action, 0)
        if recall[action] != {"total": support, "correct": correct,
                              "recall_pct": round(100 * correct / support, 2)}:
            raise RuntimeError(f"Invalid recall for {action}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source(input_root: Path, scratch: Path, expected_digest: str) -> Path:
    """Kaggle can expose the source dataset as an expanded tree or a ZIP."""
    found_revisions: list[str] = []
    matches = []
    for p in input_root.rglob("SOURCE_REVISION"):
        if p.is_file():
            rev = p.read_text(encoding="utf-8").strip()
            found_revisions.append(f"{p.parent}:{rev[:12]}")
            if rev == expected_digest:
                matches.append(p.parent)
    if len(matches) > 1:
        raise RuntimeError("Multiple mounted evaluator source trees match the expected digest")
    if matches:
        source = matches[0]
    else:
        archives = list(input_root.rglob("avcs_source.zip"))
        if len(archives) != 1:
            raise RuntimeError(
                f"Expected one pinned evaluator source archive matching {expected_digest[:12]}; "
                f"found archives={len(archives)}, source_trees={found_revisions}"
            )
        with zipfile.ZipFile(archives[0]) as archive:
            names = set()
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if (not path.parts or path.parts[0] != "avcs_source"
                        or ".." in path.parts or "\\" in member.filename
                        or ":" in member.filename or path in names):
                    raise RuntimeError(f"Invalid evaluator source entry {member.filename!r}")
                names.add(path)
            archive.extractall(scratch)
        source = scratch / "avcs_source"
    marker = source / "SOURCE_REVISION"
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != expected_digest:
        raise RuntimeError("Evaluator source revision mismatch")
    if source_digest(source) != expected_digest:
        raise RuntimeError("Evaluator source digest mismatch")
    return source


def find_unique_input_file(filename: str, expected_sha: str | None = None) -> Path:
    matches = [p for p in INPUT_ROOT.rglob(filename) if p.is_file()]
    if expected_sha is not None:
        matches = [p for p in matches if sha256(p) == expected_sha]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted {filename} matching requested identity; found {matches}")
    return matches[0]


def main(scratch: Path) -> None:
    if len(SOURCE_SHA256) != 64:
        raise RuntimeError("Stage the evaluator with python kaggle/prepare_step4_rgb_eval.py")
    source = resolve_source(INPUT_ROOT, scratch, SOURCE_SHA256)
    checkpoint = find_unique_input_file("checkpoint.pt", EXPECTED_SHA256)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.51.3", "accelerate", "qwen-vl-utils==0.0.8",
        "torchvision", "pyyaml", "pyarrow", "av", "Pillow", "opencv-python-headless"], check=True)
    model_cache = "/tmp/hf_model_cache"
    os.environ["HF_HOME"] = model_cache
    os.environ["HF_HUB_CACHE"] = str(Path(model_cache) / "hub")
    from huggingface_hub import snapshot_download
    print("[HF] Staging microsoft/GUI-Actor-3B-Qwen2.5-VL into the local cache", flush=True)
    snapshot_download(
        "microsoft/GUI-Actor-3B-Qwen2.5-VL",
        cache_dir=os.environ["HF_HUB_CACHE"],
    )
    manifests = [p for p in INPUT_ROOT.rglob("manifest.json") if p.is_file()]
    corpus_roots = [p.parent for p in manifests if (p.parent / "data").is_dir()]
    if len(corpus_roots) != 1:
        raise RuntimeError(f"Expected one LeRobot corpus root; found {corpus_roots}")
    import torch
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sys.path.insert(0, str(source))
    runner_path = source / "kaggle" / "run_step4_windows_stage2.py"
    runner_spec = importlib.util.spec_from_file_location("avcs_step4_runner", runner_path)
    if runner_spec is None or runner_spec.loader is None:
        raise RuntimeError(f"Cannot load split materializer from {runner_path}")
    runner_module = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner_module)
    materialize_validation_demo_dirs = runner_module.materialize_validation_demo_dirs
    demo_dirs = materialize_validation_demo_dirs(
        [str(corpus_roots[0])], checkpoint_data, out_root="/tmp/avcs_gate3_val_episodes"
    )
    if len(demo_dirs) != len(EXPECTED_STEPS):
        raise RuntimeError("Unexpected V14 checkpoint split size")
    del checkpoint_data
    env = os.environ.copy()
    gui_actor_root = Path("/tmp/GUI-Actor")
    modeling_file = gui_actor_root / "src" / "gui_actor" / "modeling_qwen25vl.py"
    if not modeling_file.is_file():
        subprocess.run(["git", "clone", "--depth", "1",
            "https://github.com/microsoft/GUI-Actor.git", str(gui_actor_root)], check=True)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(source), str(gui_actor_root / "src"), env.get("PYTHONPATH", "")]
    )
    # Fresh subprocess/model state for each arm, sharing identical source and inputs.
    for prior_context in ("recorded", "motor"):
        output = Path(f"/tmp/windows_gate3_{prior_context}_context.json")
        command = [sys.executable, "-u", "-m", "avcs.train.overfit_check",
            "--model-backend", "gui_actor_3b", "--checkpoint", str(checkpoint),
            "--dataset-paths", *demo_dirs, "--all-samples", "--steps", "0",
            "--micro-batch-size", "1", "--max-pixels", str(MAX_PIXELS), "--no-action-suffix",
            "--eval-prior-context", prior_context, "--seed", "42", "--output", str(output)]
        subprocess.run(command, cwd=source, env=env, check=True)
        report = json.loads(output.read_text(encoding="utf-8"))
        verify_report(report, prior_context=prior_context)
        report["evaluator_source_sha256"] = SOURCE_SHA256
        Path(f"/kaggle/working/windows_gate3_{prior_context}_context.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[GATE3] context={prior_context} source={SOURCE_SHA256} checkpoint_sha256={EXPECTED_SHA256} "
              f"episodes={report.get('episode_count')} samples={report.get('evaluation_samples')} "
              f"action_acc={report.get('action_type_acc_pct')}% "
              f"macro_recall={report.get('macro_action_recall_pct')}% "
              f"gate3_passed={report.get('gate3_passed')}", flush=True)
        for action, result in report["per_primitive_recall"].items():
            print(f"[RECALL] {action}: {result['correct']}/{result['total']}", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="avcs_v14_eval_") as path:
        main(Path(path))
