"""Measure real 28x28 patch change rates across all 17 held-out Windows 11 MP4 episodes.

Evaluates IncrementalVisualPatchCache on consecutive recorded steps from
runs/golden_corpus_119 at exact Qwen2.5-VL resized grids:
  - 1092x672 (39x24 = 936 patches, max_pixels=752,640)
  - 896x560  (32x20 = 640 patches, max_pixels=501,760)
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avcs.models.incremental_patch_cache import IncrementalVisualPatchCache


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[idx]


def main() -> None:
    corpus = ROOT / "runs/golden_corpus_119"
    val_ids = set(json.loads((ROOT / "runs/kaggle_move_balance_results/locked_validation_ids.json").read_text()))
    names = {0: "left_click", 1: "right_click", 2: "double_click", 3: "mouse_move", 4: "drag_start", 5: "scroll", 6: "hotkey", 7: "type_text", 8: "wait", 9: "stop"}

    eps: dict[str, list[dict]] = defaultdict(list)
    for f in sorted((corpus / "data/chunk-000").glob("*.parquet")):
        cols = pq.read_table(f).to_pydict()
        for i in range(len(cols["episode_id"])):
            eid = str(cols["episode_id"][i])
            if eid in val_ids:
                eps[eid].append({k: cols[k][i] for k in cols})

    summary = {}
    for target_w, target_h, label in ((1092, 672, "752640px_936tok"), (896, 560, "501760px_640tok")):
        all_fracs: list[float] = []
        by_action: dict[str, list[float]] = defaultdict(list)
        full_fallbacks = 0
        static_hits = 0
        total_steps = 0

        for eid in sorted(eps.keys()):
            rows = sorted(eps[eid], key=lambda r: int(r["step_index"]))
            mp4 = corpus / rows[0]["video_relpath"]
            if not mp4.is_file():
                continue
            cap = cv2.VideoCapture(str(mp4))
            cache = IncrementalVisualPatchCache(
                patch_size=28,
                mean_diff_threshold=0.015,
                max_diff_threshold=0.08,
                dilate_radius=0,
                full_recompute_ratio=0.70,
                max_stale_steps=1000,  # measure pure visual change dynamics first
            )
            for idx_r, r in enumerate(rows):
                fi = int(r["video_frame_index"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
                t = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
                plan = cache.plan(t)
                if idx_r == 0:
                    continue  # skip initial frame (always 100%)
                total_steps += 1
                recomp_frac = 1.0 if plan.full_recompute else plan.changed_fraction
                all_fracs.append(recomp_frac)
                by_action[names.get(int(r["action_kind"]), "?")].append(recomp_frac)
                if plan.full_recompute:
                    full_fallbacks += 1
                elif plan.changed_indices.numel() == 0:
                    static_hits += 1
            cap.release()

        mean_frac = float(np.mean(all_fracs)) if all_fracs else 1.0
        summary[label] = {
            "steps_measured": total_steps,
            "mean_changed_pct": round(100.0 * mean_frac, 2),
            "p25_changed_pct": round(100.0 * pct(all_fracs, 0.25), 2),
            "p50_changed_pct": round(100.0 * pct(all_fracs, 0.50), 2),
            "p75_changed_pct": round(100.0 * pct(all_fracs, 0.75), 2),
            "p90_changed_pct": round(100.0 * pct(all_fracs, 0.90), 2),
            "static_zero_change_pct": round(100.0 * static_hits / max(1, total_steps), 2),
            "high_change_full_fallback_pct": round(100.0 * full_fallbacks / max(1, total_steps), 2),
            "theoretical_patch_compute_savings_pct": round(100.0 * (1.0 - mean_frac), 2),
            "by_action_p50_changed_pct": {
                k: round(100.0 * pct(v, 0.50), 2) for k, v in sorted(by_action.items())
            },
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
