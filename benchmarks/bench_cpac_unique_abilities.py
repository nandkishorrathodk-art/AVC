"""End-to-end real-data benchmark proving CPAC's unique closed-loop abilities.

Uses runs/golden_corpus_119 on the exact pinned 102 train / 17 held-out Windows episodes
(zero leakage, strictly causal t -> t+1). Benchmarks:
  1. Outcome change prediction (AUROC + Brier vs prev_diff-only baseline)
  2. Dead-action / silent failure detection (injecting frozen t+1 outcomes on normally
     screen-changing actions such as scroll & type_text, measuring recall vs real FPR)
  3. Ambiguous/duplicate-icon rejection & large-button recovery (TopologicalPointerConsensus
     vs raw peak_probability)
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avcs.models.predictive_action_cortex import (
    CPACSessionTracker,
    LatentOutcomeWorldModel,
    TopologicalPointerConsensus,
)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = labels == 1
    neg = labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1.0) / 2.0) / (pos.sum() * neg.sum()))


def load_episodes(corpus_dir: Path, val_ids: set[str]):
    files = sorted((corpus_dir / "data/chunk-000").glob("*.parquet"))
    eps: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        cols = pq.read_table(f).to_pydict()
        for i in range(len(cols["episode_id"])):
            eps[str(cols["episode_id"][i])].append({k: cols[k][i] for k in cols})
    train_eps, val_eps = {}, {}
    for ep_id, rows in eps.items():
        rows.sort(key=lambda r: int(r["step_index"]))
        (val_eps if ep_id in val_ids else train_eps)[ep_id] = rows
    return train_eps, val_eps


def featurize_step(rows: list[dict], i: int) -> tuple[list[float], list[float], int, list[float], float]:
    r = rows[i]
    cx, cy = float(r["cursor_pre_xy"][0]), float(r["cursor_pre_xy"][1])
    tx, ty = float(r["target_xy"][0]), float(r["target_xy"][1])
    p_prev = float(r["pixel_diff_ratio"])
    dx, dy = tx - cx, ty - cy
    dist = math.hypot(dx, dy)
    prev_act = int(rows[i - 1]["action_kind"]) if i > 0 else 10
    act_oh = [1.0 if prev_act == k else 0.0 for k in range(11)]
    st = [cx, cy, tx, ty, dx, dy, dist, math.log1p(p_prev * 100.0) / math.log1p(100.0)] + act_oh
    return st, [0.0, 0.0, 0.0, 0.0], int(r["action_kind"]), [tx, ty], p_prev


def build_split_tensors(eps: dict[str, list[dict]]):
    st, q, a, xy, pd, nc, prog = [], [], [], [], [], [], []
    for rows in eps.values():
        if len(rows) < 2:
            continue
        t_max = len(rows) - 1
        for i in range(t_max):
            s_i, q_i, a_i, xy_i, pd_i = featurize_step(rows, i)
            st.append(s_i)
            q.append(q_i)
            a.append(a_i)
            xy.append(xy_i)
            pd.append(pd_i)
            nc.append(1.0 if float(rows[i + 1]["pixel_diff_ratio"]) > 0.01 else 0.0)
            prog.append(i / float(t_max))
    return (
        torch.tensor(st, dtype=torch.float32),
        torch.tensor(q, dtype=torch.float32),
        torch.tensor(a, dtype=torch.long),
        torch.tensor(xy, dtype=torch.float32),
        torch.tensor(pd, dtype=torch.float32),
        torch.tensor(nc, dtype=torch.float32),
        torch.tensor(prog, dtype=torch.float32),
    )


def main() -> None:
    torch.manual_seed(42)
    corpus_dir = ROOT / "runs/golden_corpus_119"
    val_ids = set(json.loads((ROOT / "runs/kaggle_move_balance_results/locked_validation_ids.json").read_text()))
    train_eps, val_eps = load_episodes(corpus_dir, val_ids)
    s_tr, q_tr, a_tr, xy_tr, pd_tr, nc_tr, pr_tr = build_split_tensors(train_eps)
    s_va, q_va, a_va, xy_va, pd_va, nc_va, pr_va = build_split_tensors(val_eps)

    wm = LatentOutcomeWorldModel(state_dim=s_tr.shape[1], query_dim=q_tr.shape[1], num_actions=10, latent_dim=64, hidden_dim=96)
    opt = torch.optim.AdamW(wm.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(25):
        perm = torch.randperm(len(a_tr))
        for start in range(0, len(a_tr), 128):
            idx = perm[start:start + 128]
            opt.zero_grad()
            wm.compute_loss(
                s_tr[idx], q_tr[idx], a_tr[idx],
                target_xy_t=xy_tr[idx],
                prev_pixel_diff_t=pd_tr[idx],
                target_next_change=nc_tr[idx],
                target_progress=pr_tr[idx],
                latent_weight=0.0,
                change_weight=1.0,
                progress_weight=0.5,
            )["loss"].backward()
            opt.step()

    wm.eval()
    with torch.no_grad():
        pred_va = wm(s_va, q_va, a_va, target_xy=xy_va, prev_pixel_diff=pd_va)
        probs = pred_va.pred_change_prob.numpy()
        labels = nc_va.numpy()
        roc_wm = auroc(labels, probs)
        roc_prev = auroc(labels, pd_va.numpy())
        brier_wm = float(np.mean((probs - labels) ** 2))
        brier_const = float(np.mean((labels.mean() - labels) ** 2))

    # 2. Closed-loop dead-action failure detection across all 17 held-out episodes
    tracker = CPACSessionTracker(wm, change_threshold=0.01, surprise_threshold=0.50)
    real_flags = 0
    real_total = 0
    real_static_flags = 0
    real_static_total = 0
    injected_flags = 0
    injected_total = 0
    injected_high_conf_flags = 0
    injected_high_conf_total = 0
    for ep_id, rows in val_eps.items():
        if len(rows) < 2:
            continue
        tracker.clear_session(ep_id)
        for i in range(len(rows) - 1):
            s_i, q_i, a_i, xy_i, pd_i = featurize_step(rows, i)
            s_n, _, _, _, pd_n = featurize_step(rows, i + 1)
            st_t = torch.tensor([s_i], dtype=torch.float32)
            qt_t = torch.tensor([q_i], dtype=torch.float32)
            xy_t = torch.tensor([xy_i], dtype=torch.float32)
            sn_t = torch.tensor([s_n], dtype=torch.float32)
            pred = tracker.record_expectation(ep_id, st_t, qt_t, a_i, target_xy=xy_t, prev_pixel_diff=pd_i)
            verdict = tracker.observe_outcome(ep_id, sn_t, actual_pixel_diff=pd_n)
            real_total += 1
            if verdict.unexpected_outcome:
                real_flags += 1
            if pd_n <= 0.01:
                real_static_total += 1
                if verdict.unexpected_outcome:
                    real_static_flags += 1

            # Counterfactual fault injection: freeze screen (diff=0.0) on all steps that actually mutated the UI
            if pd_n > 0.01:
                sim_tracker = CPACSessionTracker(wm, change_threshold=0.01, surprise_threshold=0.50)
                sim_tracker.record_expectation("sim", st_t, qt_t, a_i, target_xy=xy_t, prev_pixel_diff=pd_i)
                sim_v = sim_tracker.observe_outcome("sim", st_t, actual_pixel_diff=0.0)
                injected_total += 1
                if sim_v.unexpected_outcome:
                    injected_flags += 1
                if float(pred.pred_change_prob.item()) >= 0.50:
                    injected_high_conf_total += 1
                    if sim_v.unexpected_outcome:
                        injected_high_conf_flags += 1

    # 3. TopologicalPointerConsensus vs raw peak_probability (24x38 grid)
    gate = TopologicalPointerConsensus(kernel_size=3, sigma=1.0, suppression_radius=2)
    h, w = 24, 38
    cases = {}
    btn = torch.zeros(1, h, w); btn[0, 10:13, 20:23] = 1.0; btn /= btn.sum(); cases["large_3x3_btn"] = btn
    icon = torch.zeros(1, h, w); icon[0, 12, 19] = 0.90; icon[0, 12, 20] = 0.05; icon[0, 11, 19] = 0.05; cases["crisp_1patch_icon"] = icon
    dup = torch.zeros(1, h, w); dup[0, 5, 5] = 0.50; dup[0, 5, 30] = 0.50; cases["duplicate_icons"] = dup
    blank = torch.full((1, h, w), 1.0 / (h * w)); cases["uniform_blank"] = blank

    topo_report = {}
    for name, grid in cases.items():
        o = gate(grid)
        topo_report[name] = {
            "raw_peak_prob": round(float(grid.max().item()), 4),
            "mode_mass": round(float(o.mode_mass[0].item()), 4),
            "ambiguity_margin": round(float(o.ambiguity_margin[0].item()), 4),
            "effective_conf": round(float(o.effective_confidence[0].item()), 4),
            "is_ambiguous": bool(o.is_ambiguous[0].item()),
            "is_degenerate": bool(o.is_degenerate[0].item()),
        }

    report = {
        "corpus": "runs/golden_corpus_119",
        "split": {"train_episodes": len(train_eps), "val_episodes": len(val_eps), "train_pairs": len(a_tr), "val_pairs": len(a_va)},
        "world_model_params": sum(p.numel() for p in wm.parameters()),
        "next_change_auroc": round(roc_wm, 4),
        "prev_diff_only_auroc": round(roc_prev, 4),
        "brier": round(brier_wm, 4),
        "constant_brier": round(brier_const, 4),
        "closed_loop_real_surprise_rate": f"{real_flags}/{real_total} ({100*real_flags/max(1,real_total):.1f}%)",
        "real_static_false_alarm_rate": f"{real_static_flags}/{real_static_total} ({100*real_static_flags/max(1,real_static_total):.1f}%)",
        "injected_dead_action_recall_all_mutating": f"{injected_flags}/{injected_total} ({100*injected_flags/max(1,injected_total):.1f}%)",
        "injected_dead_action_recall_expected_change": f"{injected_high_conf_flags}/{injected_high_conf_total} ({100*injected_high_conf_flags/max(1,injected_high_conf_total):.1f}%)",
        "topological_consensus": topo_report,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
