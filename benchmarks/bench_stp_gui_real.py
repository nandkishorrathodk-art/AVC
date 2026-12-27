"""Real-data controlled A/B benchmark for STP-GUI (arXiv:2607.24112) on golden_corpus_119.

Strictly uses:
- Disjoint episode split matching the exact 17 pinned held-out validation episodes.
- Real decoded consecutive RGB frames (frame_t, frame_{t+1}) via PyAV from MP4 shards.
- Pure-RGB visual descriptors (NO DOM, NO OCR, NO future-action leakage).

Measures apples-to-apples on the 17 UNSEEN episodes:
1. Causal policy baseline (state_t + causal cursor_pre only, NO STP auxiliary losses).
2. Causal policy WITH STP joint pretraining losses (Forward + Inverse + Change aux losses
   active during training ONLY; inference STILL reads strictly state_t + cursor_pre!).
3. Offline Inverse Dynamics upper-bound audit (reads state_t AND state_{t+1} — labeled
   clearly as offline transition labeling / self-supervision signal, NOT live policy!).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from avcs.models.stp_gui import STPTransitionModel

ACTION_NAMES = (
    "left_click", "right_click", "double_click", "mouse_move", "drag_start",
    "scroll", "hotkey", "type_text", "wait", "stop",
)


def downsample_gray_grid(rgb: np.ndarray, gh: int = 12, gw: int = 16) -> np.ndarray:
    t = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    gray = 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
    pooled = torch.nn.functional.adaptive_avg_pool2d(gray, (gh, gw)).squeeze(0).squeeze(0)
    return pooled.numpy()


def extract_episode_transitions(
    corpus_dir: Path,
    val_ids: set[str],
    *,
    max_eps: int = 119,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pq_files = sorted((corpus_dir / "data").rglob("*.parquet"))
    rows_by_ep: Dict[str, List[Dict[str, Any]]] = {}
    for pf in pq_files:
        table = pq.read_table(pf)
        cols = table.to_pydict()
        n = table.num_rows
        for i in range(n):
            ep = str(cols["episode_id"][i])
            rows_by_ep.setdefault(ep, []).append({
                "episode_id": ep,
                "step_index": int(cols["step_index"][i]),
                "video_frame_index": int(cols["video_frame_index"][i]),
                "action_kind": int(cols["action_kind"][i]),
                "cursor_pre_xy": cols["cursor_pre_xy"][i],
                "pixel_diff_ratio": float(cols["pixel_diff_ratio"][i] or 0.0),
                "video_relpath": str(cols["video_relpath"][i] or ""),
            })

    train_pairs: List[Dict[str, Any]] = []
    val_pairs: List[Dict[str, Any]] = []
    ep_names = sorted(rows_by_ep.keys())[:max_eps]
    for idx_ep, ep in enumerate(ep_names):
        steps = sorted(rows_by_ep[ep], key=lambda r: r["step_index"])
        if len(steps) < 2 or not steps[0]["video_relpath"]:
            continue
        vid_path = corpus_dir / steps[0]["video_relpath"]
        if not vid_path.is_file():
            continue
        needed = {s["video_frame_index"] for s in steps}
        grids: Dict[int, np.ndarray] = {}
        with av.open(str(vid_path)) as container:
            for f_idx, frame in enumerate(container.decode(video=0)):
                if f_idx in needed:
                    grids[f_idx] = downsample_gray_grid(frame.to_ndarray(format="rgb24"), 12, 16)
                    if len(grids) == len(needed):
                        break

        prev_action = 9  # unavailable sentinel mapped to 9 -> normalized
        prev_diff = 0.0
        for i in range(len(steps) - 1):
            s_t, s_n = steps[i], steps[i + 1]
            g_t = grids.get(s_t["video_frame_index"])
            g_n = grids.get(s_n["video_frame_index"])
            if g_t is None or g_n is None:
                continue
            cx_raw = s_t["cursor_pre_xy"] or [0.5, 0.5]
            cx, cy = float(cx_raw[0]), float(cx_raw[1])
            # Strictly causal state_t vector (12x16 gray = 192 + cursor xy + prev_diff = 195)
            # No future info enters state_t!
            feat_t = np.concatenate([g_t.reshape(-1), np.array([cx, cy, prev_diff], dtype=np.float32)])
            feat_n = np.concatenate([g_n.reshape(-1), np.array([cx, cy, float(np.mean(np.abs(g_n - g_t)))], dtype=np.float32)])
            # Strictly causal context: cursor + one-hot prev_action (12 dims)
            ctx = np.zeros(12, dtype=np.float32)
            ctx[0], ctx[1] = cx, cy
            if 0 <= prev_action < 10:
                ctx[2 + prev_action] = 1.0
            diff_val = float(np.mean(np.abs(g_n - g_t)))
            rec = {
                "s_t": feat_t.astype(np.float32),
                "s_n": feat_n.astype(np.float32),
                "ctx": ctx,
                "action": max(0, min(9, int(s_t["action_kind"]))),
                "changed": 1.0 if diff_val > 0.01 else 0.0,
            }
            (val_pairs if ep in val_ids else train_pairs).append(rec)
            prev_action = rec["action"] if rec["action"] != 8 else prev_action
            prev_diff = diff_val
        if (idx_ep + 1) % 30 == 0:
            print(f"Decoded {idx_ep + 1}/{len(ep_names)} real episodes (train={len(train_pairs)}, val={len(val_pairs)})", flush=True)
    return train_pairs, val_pairs


def compute_effective_weights(labels: torch.Tensor, num_classes: int = 10, beta: float = 0.99, cap: float = 8.0) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=num_classes).float()
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = (1.0 - beta) / (1.0 - beta ** counts[c].item())
    pos = weights > 0
    if pos.any():
        weights[pos] = weights[pos] / weights[pos].mean()
        weights[pos] = weights[pos].clamp(max=cap)
    return weights


def evaluate_arm(model: STPTransitionModel, val_tensors: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    model.eval()
    with torch.no_grad():
        out = model.forward(
            val_tensors["s_t"],
            state_next=val_tensors["s_n"],
            ctx_t=val_tensors["ctx"],
        )
        y = val_tensors["y"]
        pred_causal = out["policy_logits"].argmax(dim=-1)
        pred_inv = out["inverse_logits"].argmax(dim=-1)

        def metrics(pred: torch.Tensor) -> Dict[str, Any]:
            acc = float((pred == y).float().mean().item() * 100.0)
            recalls = []
            per_cls = {}
            for c, name in enumerate(ACTION_NAMES):
                mask = y == c
                tot = int(mask.sum().item())
                if tot > 0:
                    ok = int((pred[mask] == c).sum().item())
                    r = 100.0 * ok / tot
                    recalls.append(r)
                    per_cls[name] = f"{ok}/{tot}"
            inter_mask = (y != 3) & (y != 8)
            inter_tot = int(inter_mask.sum().item())
            inter_ok = int((pred[inter_mask] == y[inter_mask]).sum().item()) if inter_tot else 0
            return {
                "micro_acc_pct": round(acc, 2),
                "macro_recall_pct": round(sum(recalls) / max(1, len(recalls)), 2),
                "interaction_pct": round(100.0 * inter_ok / max(1, inter_tot), 2),
                "interaction_hits": f"{inter_ok}/{inter_tot}",
                "per_class": per_cls,
            }

        return {"causal_policy": metrics(pred_causal), "offline_inverse_dynamics": metrics(pred_inv)}


def train_arm(
    train_t: Dict[str, torch.Tensor],
    val_t: Dict[str, torch.Tensor],
    *,
    w_inverse: float,
    w_forward: float,
    w_change: float,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 128,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = STPTransitionModel(state_dim=train_t["s_t"].shape[1], ctx_dim=train_t["ctx"].shape[1])
    cw = compute_effective_weights(train_t["y"], cap=8.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    n = train_t["s_t"].shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i0 in range(0, n, batch_size):
            idx = perm[i0 : i0 + batch_size]
            opt.zero_grad(set_to_none=True)
            loss_out = model.compute_loss(
                train_t["s_t"][idx],
                train_t["s_n"][idx],
                train_t["y"][idx],
                train_t["chg"][idx],
                ctx_t=train_t["ctx"][idx],
                class_weights=cw,
                w_policy=1.0,
                w_inverse=w_inverse,
                w_forward=w_forward,
                w_change=w_change,
            )
            loss_out.total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return evaluate_arm(model, val_t)


def pack(rows: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    return {
        "s_t": torch.tensor(np.stack([r["s_t"] for r in rows]), dtype=torch.float32),
        "s_n": torch.tensor(np.stack([r["s_n"] for r in rows]), dtype=torch.float32),
        "ctx": torch.tensor(np.stack([r["ctx"] for r in rows]), dtype=torch.float32),
        "y": torch.tensor([r["action"] for r in rows], dtype=torch.long),
        "chg": torch.tensor([r["changed"] for r in rows], dtype=torch.float32),
    }


def main() -> None:
    meta_src = json.loads((REPO_ROOT / "runs/kaggle_nkr1_wiseft50_results/windows_wiseft50_821.json").read_text(encoding="utf-8"))
    val_ids = set(meta_src["checkpoint_provenance"]["run_metadata"]["windows_val_episode_ids"])
    corpus_dir = REPO_ROOT / "runs/golden_corpus_119"
    train_rows, val_rows = extract_episode_transitions(corpus_dir, val_ids)
    print(f"Real causal pairs: train={len(train_rows)}, held_out_val={len(val_rows)} ({len(val_ids)} pinned eps)", flush=True)
    tr, va = pack(train_rows), pack(val_rows)

    baseline = train_arm(tr, va, w_inverse=0.0, w_forward=0.0, w_change=0.0, seed=42)
    stp_joint = train_arm(tr, va, w_inverse=0.6, w_forward=0.5, w_change=0.5, seed=42)

    out = {
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "val_episodes": len(val_ids),
        "state_dim": int(tr["s_t"].shape[1]),
        "baseline_no_stp": baseline,
        "stp_joint_aux": stp_joint,
        "honest_scope": (
            "Causal policy reads ONLY state_t + cursor_pre/prev_action (no future pixels). "
            "Offline inverse dynamics reads (state_t, state_{t+1}) purely to measure transition "
            "signal strength and provide auxiliary representation supervision."
        ),
    }
    out_path = REPO_ROOT / "benchmarks/results/stp_gui_real_ab.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
