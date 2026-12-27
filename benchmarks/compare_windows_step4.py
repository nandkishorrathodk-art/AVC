"""Compare the downloaded Step 4 training archive to the corrected V14 baseline."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile


BASELINE_SHA256 = "f7c89ede7edbea35df834fa76e9cd77853782cffb99c578201a95e1505cfe104"


def scores(report: dict) -> dict:
    rows = report["confusion_matrix"]
    correct = sum(row.get(action, 0) for action, row in rows.items())
    interaction = [a for a in rows if a not in ("mouse_move", "wait")]
    clicks = ("left_click", "right_click", "double_click")
    spatial = report["spatial_sample_diagnostics"]
    return {
        "actions_correct": correct,
        "interactions_correct": sum(rows[a].get(a, 0) for a in interaction),
        "interactions_predicted_wait": sum(rows[a].get("wait", 0) for a in interaction),
        "click_and_sharp_box_correct": sum(
            r["action_correct"] and r["sharp_bbox_hit"] for r in spatial if r["action"] in clicks
        ),
        "left_click_correct": rows["left_click"].get("left_click", 0),
        "left_click_predicted_wait": rows["left_click"].get("wait", 0),
        "wait_correct": rows["wait"].get("wait", 0),
        "wait_predicted_click": sum(rows["wait"].get(a, 0) for a in clicks),
        "stop_correct": rows["stop"].get("stop", 0),
        "macro_recall_pct": report["macro_action_recall_pct"],
        "sharp_bbox_pct": report["sharp_bbox_acc_pct"],
        "subpixel_bbox_pct": report["subpixel_bbox_acc_pct"],
    }


def compare(baseline: Path, archive: Path) -> dict:
    data = baseline.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASELINE_SHA256:
        raise ValueError("Expected the corrected V14 kernel v6 baseline JSON")
    reference = json.loads(data)
    with zipfile.ZipFile(archive) as bundle:
        def member(filename: str) -> str:
            matches = [n for n in bundle.namelist() if Path(n).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected one {filename} in the training archive")
            return matches[0]
        report = json.loads(bundle.read(member("windows_step4_stage2.json")))
        sha = hashlib.sha256()
        with bundle.open(member("gui_actor_step6_2_best.pt")) as checkpoint:
            for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != report["checkpoint_provenance"]["sha256"]:
            raise ValueError("Evaluation checkpoint differs from the bundled weights")
    for key in ("dry_run", "training_performed", "checkpoint_loaded", "model_backend",
                "sampling_mode", "evaluation_mode", "evaluation_prior_context", "evaluation_action_suffix_enabled",
                "max_pixels", "micro_batch_size", "rolling_kv_enabled", "preserve_aspect",
                "evaluation_episode_ids", "evaluated_rgb_by_episode", "evaluation_samples",
                "held_out_validation_passed", "train_eval_episode_overlap", "spatial_bbox_samples"):
        if report[key] != reference[key]:
            raise ValueError(f"Unmatched evaluation field: {key}")
    classes = set(reference["confusion_matrix"])
    if set(report["confusion_matrix"]) != classes:
        raise ValueError("Missing or unexpected action class")
    for action, row in report["confusion_matrix"].items():
        if (set(row) - classes or any(type(n) is not int or n < 0 for n in row.values())
                or sum(row.values()) != sum(reference["confusion_matrix"][action].values())):
            raise ValueError(f"Invalid confusion counts for {action}")
    def spatial_labels(r: dict) -> Counter:
        return Counter((s["episode_id"], s["step_index"], s["action"], tuple(s["target_xy_norm"]))
                       for s in r["spatial_sample_diagnostics"])
    if spatial_labels(report) != spatial_labels(reference):
        raise ValueError("Spatial rows or recorded targets differ")
    return {"baseline_checkpoint": reference["checkpoint_provenance"]["sha256"],
            "candidate_checkpoint": sha.hexdigest(), "episodes": report["episode_count"],
            "steps": report["evaluation_samples"], "baseline": scores(reference), "candidate": scores(report),
            "candidate_confusion_matrix": report["confusion_matrix"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.archive), indent=2, allow_nan=False))
