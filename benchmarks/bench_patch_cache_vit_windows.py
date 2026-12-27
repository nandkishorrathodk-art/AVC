"""Realistic halo & ViT-window benchmark for IncrementalVisualPatchCache on 17 real MP4s.

Compares dilate_radius=0 vs dilate_radius=1 (1-patch halo for borders/cursor shadows),
max_stale_steps=16 periodic drift refresh, and 4x4 merged-patch (= 8x8 unmerged ViT
window = Qwen2.5-VL window_size=112px) dirty-window fraction across all 804 consecutive
steps in runs/golden_corpus_119's 17 pinned held-out Windows 11 episodes.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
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
    return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))]


def dirty_window_fraction(mask_2d: torch.Tensor, win_merged: int = 4) -> float:
    """Fraction of non-overlapping (win_merged x win_merged) ViT windows containing >=1 dirty patch."""
    gh, gw = mask_2d.shape
    dirty = 0
    total = 0
    for r0 in range(0, gh, win_merged):
        r1 = min(gh, r0 + win_merged)
        for c0 in range(0, gw, win_merged):
            c1 = min(gw, c0 + win_merged)
            total += 1
            if bool(mask_2d[r0:r1, c0:c1].any()):
                dirty += 1
    return dirty / float(max(1, total))


def main() -> None:
    corpus = ROOT / "runs/golden_corpus_119"
    val_ids = set(json.loads((ROOT / "runs/kaggle_move_balance_results/locked_validation_ids.json").read_text()))

    eps: dict[str, list[dict]] = defaultdict(list)
    for f in sorted((corpus / "data/chunk-000").glob("*.parquet")):
        cols = pq.read_table(f).to_pydict()
        for i in range(len(cols["episode_id"])):
            eid = str(cols["episode_id"][i])
            if eid in val_ids:
                eps[eid].append({k: cols[k][i] for k in cols})

    # Pre-decode frames once at 1092x672 (936 patches) to run all configs super fast
    decoded: dict[str, list[torch.Tensor]] = {}
    for eid in sorted(eps.keys()):
        rows = sorted(eps[eid], key=lambda r: int(r["step_index"]))
        mp4 = corpus / rows[0]["video_relpath"]
        if not mp4.is_file():
            continue
        cap = cv2.VideoCapture(str(mp4))
        frames = []
        for r in rows:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["video_frame_index"]))
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (1092, 672), interpolation=cv2.INTER_AREA)
            frames.append(torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0))
        cap.release()
        decoded[eid] = frames

    configs = [
        ("r0_nostale", 0, 10000),
        ("r1_stale16", 1, 16),
        ("r1_stale32", 1, 32),
    ]
    out = {}
    for name, dilate, stale in configs:
        patch_fracs: list[float] = []
        win_fracs: list[float] = []
        static_cnt = 0
        full_cnt = 0
        stale_cnt = 0
        total = 0
        for eid, frames in decoded.items():
            cache = IncrementalVisualPatchCache(
                patch_size=28,
                mean_diff_threshold=0.015,
                max_diff_threshold=0.08,
                dilate_radius=dilate,
                full_recompute_ratio=0.70,
                max_stale_steps=stale,
            )
            for idx_f, t in enumerate(frames):
                plan = cache.plan(t)
                if idx_f == 0:
                    continue
                total += 1
                patch_fracs.append(1.0 if plan.full_recompute else plan.changed_fraction)
                win_fracs.append(1.0 if plan.full_recompute else dirty_window_fraction(plan.changed_mask, win_merged=4))
                if plan.full_recompute:
                    full_cnt += 1
                    if plan.reason == "max_stale_refresh":
                        stale_cnt += 1
                elif plan.changed_indices.numel() == 0:
                    static_cnt += 1

        mp = float(np.mean(patch_fracs))
        mw = float(np.mean(win_fracs))
        out[name] = {
            "steps": total,
            "patch_mean_changed_pct": round(100.0 * mp, 2),
            "patch_p50_changed_pct": round(100.0 * pct(patch_fracs, 0.50), 2),
            "patch_p90_changed_pct": round(100.0 * pct(patch_fracs, 0.90), 2),
            "vit_win4x4_mean_dirty_pct": round(100.0 * mw, 2),
            "vit_win4x4_p50_dirty_pct": round(100.0 * pct(win_fracs, 0.50), 2),
            "vit_win4x4_p90_dirty_pct": round(100.0 * pct(win_fracs, 0.90), 2),
            "static_zero_pct": round(100.0 * static_cnt / max(1, total), 2),
            "full_fallback_pct": round(100.0 * full_cnt / max(1, total), 2),
            "stale_refresh_pct": round(100.0 * stale_cnt / max(1, total), 2),
            "theoretical_patch_savings_pct": round(100.0 * (1.0 - mp), 2),
            "theoretical_vit_window_savings_pct": round(100.0 * (1.0 - mw), 2),
        }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
