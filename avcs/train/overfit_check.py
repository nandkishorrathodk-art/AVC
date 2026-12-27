"""Phase 3 Gate 3: Trajectory Overfit Verification on Golden LeRobot v3.0 Episodes.

Loads recorded pure-RGB LeRobot v3.0 (.parquet + .mp4) or Golden Diagnostic episodes,
audits 10-action primitive coverage + QADoctor integrity, and verifies that either
`QwenGUIActorModel` (with optional `--checkpoint` on GPU/CUDA or `--dry-run`) or
`PureRGBVLAPolicy` achieves >=98% click bbox accuracy and >=99% action-type accuracy
without hidden normalization, frame-index, or coordinate bugs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _sha256_file(path: Union[str, Path]) -> str:
    """Hash a checkpoint without loading its full contents into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from avcs.data.lerobot_v3 import (
    LeRobotV3TrajectoryEpisode,
    QADoctor,
    denoise_scroll_delta,
    load_lerobot_v3_shards,
    recorded_task_goal,
    resolve_pointer_target_xy,
)
from avcs.models.vla_cortex import (
    ACTION_VOCAB_10,
    UnifiedMultiTaskLoss,
)
from avcs.protocol.motor_context import next_motor_prior

SPATIAL_ACTION_IDS = frozenset(
    ACTION_VOCAB_10.index(name)
    for name in ("left_click", "right_click", "double_click", "mouse_move", "drag_start")
)


def audit_recorded_coverage(
    dataset_paths: Sequence[Union[str, Path]],
    min_dpi_scale: Optional[float] = None,
    *,
    require_decoded_frames: bool = False,
) -> Dict[str, Any]:
    """Loads LeRobot v3 episodes from `dataset_paths` and reports QA + 10-action coverage."""
    episodes: List[List[LeRobotV3TrajectoryEpisode]] = []
    counts: Counter[str] = Counter()
    qa_passed = 0
    per_dir_summary: List[Dict[str, Any]] = []
    episode_sources: Dict[str, str] = {}

    for p_raw in dataset_paths:
        p = Path(p_raw)
        if not p.exists():
            continue
        shard_roots: List[Path] = []
        if (p / "data").is_dir():
            shard_roots.append(p)
        else:
            for sub in sorted(p.iterdir()):
                if sub.is_dir() and (sub / "data").is_dir():
                    shard_roots.append(sub)

        for root in shard_roots:
            loaded = load_lerobot_v3_shards(
                root, decode_video_frames=True, require_decoded_frames=require_decoded_frames
            )
            for ep in loaded:
                if not ep:
                    continue
                episode_id = str(ep[0].episode_id or "").strip()
                if not episode_id:
                    raise RuntimeError(f"Fail-closed Gate 3: episode has no stable episode_id in {root}")
                if episode_id in episode_sources:
                    raise RuntimeError(
                        "Fail-closed Gate 3: duplicate episode_id makes provenance ambiguous: "
                        f"{episode_id!r} in {episode_sources[episode_id]} and {root}"
                    )
                episode_sources[episode_id] = str(root)
                if min_dpi_scale is not None and float(ep[0].dpi_scale) < float(min_dpi_scale):
                    continue
                qa = QADoctor.validate_episode(ep, max_p95_sync_error_ms=5.0)
                if not qa["valid"] or not qa.get("sync_within_5ms", False):
                    per_dir_summary.append({
                        "source": str(root),
                        "episode_id": ep[0].episode_id,
                        "steps": len(ep),
                        "dpi_scale": float(ep[0].dpi_scale),
                        "qa_valid": False,
                        "qa_errors": list(qa.get("issues", [])) + (
                            [] if qa.get("sync_within_5ms", False) else [
                                f"P95 sync {qa.get('p95_sync_error_ms', float('inf')):.3f}ms must be <5ms"
                            ]
                        ),
                        "actions": {},
                        "included_in_gate3": False,
                    })
                    continue
                qa_passed += 1
                ep_cnt = Counter(ACTION_VOCAB_10[s.action_kind] for s in ep if 0 <= s.action_kind < len(ACTION_VOCAB_10))
                counts.update(ep_cnt)
                episodes.append(ep)
                per_dir_summary.append({
                    "source": str(root),
                    "episode_id": ep[0].episode_id,
                    "steps": len(ep),
                    "dpi_scale": float(ep[0].dpi_scale),
                    "qa_valid": bool(qa["valid"]),
                    "qa_errors": [],
                    "actions": dict(ep_cnt),
                    "included_in_gate3": True,
                })

    missing_primitives = [name for name in ACTION_VOCAB_10 if counts.get(name, 0) == 0]
    return {
        "episode_count": len(episodes),
        "qa_passed_episodes": qa_passed,
        "qa_rejected_episodes": len(per_dir_summary) - qa_passed,
        "total_steps": sum(len(ep) for ep in episodes),
        "action_counts": dict(counts),
        "missing_primitives": missing_primitives,
        "episodes_detail": per_dir_summary,
        "episodes": episodes,
    }


def _decode_sample_rgb(encoded: bytes, canvas_hw: Tuple[int, int], preserve_aspect: bool) -> Image.Image:
    from avcs.models.gui_actor_singlepass import preserve_aspect_resize

    with Image.open(io.BytesIO(encoded)) as im:
        rgb = im.convert("RGB")
    if preserve_aspect:
        return preserve_aspect_resize(rgb, max_w=1280, max_h=800)
    size = (canvas_hw[1], canvas_hw[0])
    return rgb.resize(size, Image.Resampling.BILINEAR) if rgb.size != size else rgb


def _extract_training_samples(
    episodes: Sequence[Sequence[LeRobotV3TrajectoryEpisode]],
    max_samples: int = 24,
    bbox_half_width: float = 0.035,
    canvas_hw: Tuple[int, int] = (400, 640),
    balance_classes: bool = True,
    preserve_aspect: bool = False,
    sequential_order: bool = False,
    require_episode_coverage: bool = False,
    all_samples: bool = False,
    include_action_suffix: bool = True,
    keep_encoded_rgb: bool = False,
    motor_prior: bool = False,
) -> List[Dict[str, Any]]:
    """Extracts stratified pure-RGB training samples across all present primitives."""
    if motor_prior and not all_samples:
        raise ValueError("Motor context replay requires all sequential steps")
    h_tgt, w_tgt = int(canvas_hw[0]), int(canvas_hw[1])

    def _resample_drag(traj_xy: Sequence[Tuple[float, float]], start_xy: Tuple[float, float], end_xy: Tuple[float, float]) -> List[List[float]]:
        if traj_xy and len(traj_xy) >= 2:
            pts = [[min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1])))] for p in traj_xy]
            idxs = [min(len(pts) - 1, int(round(i * (len(pts) - 1) / 15.0))) for i in range(16)]
            return [pts[i] for i in idxs]
        sx, sy = min(1.0, max(0.0, float(start_xy[0]))), min(1.0, max(0.0, float(start_xy[1])))
        ex, ey = min(1.0, max(0.0, float(end_xy[0]))), min(1.0, max(0.0, float(end_xy[1])))
        return [[sx + (ex - sx) * (i / 15.0), sy + (ey - sy) * (i / 15.0)] for i in range(16)]

    def _pack_step(s: LeRobotV3TrajectoryEpisode, prev_act: int) -> Dict[str, Any]:
        if keep_encoded_rgb:
            if not s.image_bytes:
                raise ValueError(f"Missing RGB bytes for {s.episode_id} step {s.step_index}")
            image = s.image_bytes
        elif s.image_bytes:
            rgb = _decode_sample_rgb(s.image_bytes, canvas_hw, preserve_aspect)
            arr = np.array(rgb, dtype=np.uint8).transpose(2, 0, 1)
            image = torch.from_numpy(np.ascontiguousarray(arr)).float().div_(255.0)
        elif s.image_tensor is not None:
            image = s.image_tensor.detach().clone().float()
        else:
            image = torch.full((3, h_tgt, w_tgt), 0.5, dtype=torch.float32)

        end_tx = min(1.0, max(0.0, float(s.target_xy[0])))
        end_ty = min(1.0, max(0.0, float(s.target_xy[1])))
        cpx = min(1.0, max(0.0, float(s.cursor_pre_xy[0])))
        cpy = min(1.0, max(0.0, float(s.cursor_pre_xy[1])))
        tx, ty = resolve_pointer_target_xy(
            int(s.action_kind),
            (end_tx, end_ty),
            (cpx, cpy),
            getattr(s, "drag_trajectory_xy", ()),
        )
        hw = float(bbox_half_width)
        bbox = [max(0.0, tx - hw), max(0.0, ty - hw), min(1.0, tx + hw), min(1.0, ty + hw)]

        base_instr = recorded_task_goal(s.task_instruction or "") or "Desktop step"
        if include_action_suffix and s.action_kind == 7 and s.typed_text:
            instr = f"{base_instr} [type: {s.typed_text}]"
        elif include_action_suffix and s.action_kind == 6 and s.typed_text:
            instr = f"{base_instr} [hotkey: {s.typed_text}]"
        else:
            instr = base_instr

        sd = denoise_scroll_delta(getattr(s, "scroll_delta", (0.0, 0.0)))
        scroll_tgt = [max(-1.0, min(1.0, float(sd[0]) / 10.0)), max(-1.0, min(1.0, float(sd[1]) / 10.0))]
        drag_tgt = _resample_drag(getattr(s, "drag_trajectory_xy", ()), (cpx, cpy), (end_tx, end_ty))
        txt_l = (s.typed_text or "").lower()
        mod_tgt = [
            1.0 if "shift" in txt_l else 0.0,
            1.0 if "ctrl" in txt_l else 0.0,
            1.0 if "alt" in txt_l else 0.0,
            1.0 if ("cmd" in txt_l or "win" in txt_l or "meta" in txt_l) else 0.0,
        ]
        from avcs.protocol.motor_context import vk_to_model_hid

        raw_hids = getattr(s, "hotkey_ids", ())
        hid_tgt = vk_to_model_hid(int(raw_hids[0])) if (int(s.action_kind) == 6 and raw_hids) else -1

        return {
            "episode_id": s.episode_id,
            "step_index": s.step_index,
            "screen_width": int(s.screen_width),
            "screen_height": int(s.screen_height),
            "image": image,
            "instruction": instr,
            "action_idx": int(s.action_kind),
            "prev_action_idx": int(prev_act),
            "cursor_pre_xy": [cpx, cpy],
            "scroll_target": scroll_tgt,
            "drag_target": drag_tgt,
            "hid_target": hid_tgt,
            "modifier_target": mod_tgt,
            "target_xy": [tx, ty],
            "target_bbox": bbox,
        }

    annotated_steps: List[Tuple[LeRobotV3TrajectoryEpisode, int]] = []
    for ep in episodes:
        prev_act = len(ACTION_VOCAB_10)
        for s in ep:
            annotated_steps.append((s, prev_act))
            prev_act = int(s.action_kind) if 0 <= int(s.action_kind) < len(ACTION_VOCAB_10) else len(ACTION_VOCAB_10)

    if all_samples:
        ordered_steps = sorted(
            (step for ep in episodes for step in ep),
            key=lambda step: (str(step.episode_id), int(step.step_index)),
        )
        previous_by_episode: Dict[str, int] = {}
        out: List[Dict[str, Any]] = []
        for step in ordered_steps:
            episode_id = str(step.episode_id)
            previous_action = previous_by_episode.get(episode_id, len(ACTION_VOCAB_10))
            out.append(_pack_step(step, previous_action))
            action = int(step.action_kind)
            if motor_prior:
                previous_by_episode[episode_id] = next_motor_prior(previous_action, action)
            else:
                previous_by_episode[episode_id] = (
                    action if 0 <= action < len(ACTION_VOCAB_10) else len(ACTION_VOCAB_10)
                )
        return out

    if not balance_classes:
        out: List[Dict[str, Any]] = []
        covered_episode_ids: set[str] = set()
        if require_episode_coverage:
            eligible_episode_pairs: List[Tuple[LeRobotV3TrajectoryEpisode, int]] = []
            for ep in episodes:
                prev_act = len(ACTION_VOCAB_10)
                candidates: List[Tuple[LeRobotV3TrajectoryEpisode, int]] = []
                for step in ep:
                    if step.action_kind in (0, 1, 2, 4, 5, 6, 7, 9):
                        candidates.append((step, prev_act))
                    prev_act = int(step.action_kind) if 0 <= int(step.action_kind) < len(ACTION_VOCAB_10) else len(ACTION_VOCAB_10)
                if not candidates and ep:
                    candidates = [(step, len(ACTION_VOCAB_10)) for step in ep[:4]]
                if candidates:
                    eligible_episode_pairs.append(candidates[0])
            if len(eligible_episode_pairs) > max_samples:
                raise ValueError(
                    f"max_samples={max_samples} cannot cover all {len(eligible_episode_pairs)} evaluation episodes"
                )
            for step, previous_action in eligible_episode_pairs:
                out.append(_pack_step(step, previous_action))
                covered_episode_ids.add(str(step.episode_id))
        for ep in episodes:
            chosen_pairs: List[Tuple[LeRobotV3TrajectoryEpisode, int]] = []
            prev_act = len(ACTION_VOCAB_10)
            for s in ep:
                if s.action_kind in (0, 1, 2, 4, 5, 6, 7, 9):
                    chosen_pairs.append((s, prev_act))
                prev_act = int(s.action_kind) if 0 <= int(s.action_kind) < len(ACTION_VOCAB_10) else len(ACTION_VOCAB_10)
            if not chosen_pairs and ep:
                p_a = len(ACTION_VOCAB_10)
                for s in ep[:4]:
                    chosen_pairs.append((s, p_a))
                    p_a = int(s.action_kind)
            for s, prev_act in chosen_pairs:
                if str(s.episode_id) in covered_episode_ids and require_episode_coverage:
                    continue
                if len(out) >= max_samples:
                    break
                out.append(_pack_step(s, prev_act))
                covered_episode_ids.add(str(s.episode_id))
            if len(out) >= max_samples:
                break
        return out

    # Stratified round-robin selection across ALL 10 primitives so rare ops
    # (double_click, right_click, drag_start, stop, scroll) are guaranteed
    # representation while mouse_move/wait cannot crowd them out.
    by_kind: Dict[int, List[Tuple[LeRobotV3TrajectoryEpisode, int]]] = {}
    for s, prev_act in annotated_steps:
        k = int(s.action_kind)
        if 0 <= k < len(ACTION_VOCAB_10):
            by_kind.setdefault(k, []).append((s, prev_act))

    priority_order = [1, 2, 4, 9, 5, 6, 7, 0, 8, 3]
    selected: List[Tuple[LeRobotV3TrajectoryEpisode, int]] = []
    cursors = {k: 0 for k in by_kind}
    idle_cap = max(2, max_samples // 6)
    idle_counts = {3: 0, 8: 0}

    while len(selected) < max_samples:
        progressed = False
        for k in priority_order:
            pool = by_kind.get(k)
            if not pool or cursors[k] >= len(pool):
                continue
            if k in idle_counts and idle_counts[k] >= idle_cap:
                # Only allow more idle frames if non-idle pools are all exhausted
                has_non_idle = any(
                    ok not in idle_counts and cursors[ok] < len(by_kind[ok])
                    for ok in by_kind
                )
                if has_non_idle:
                    continue
            selected.append(pool[cursors[k]])
            cursors[k] += 1
            if k in idle_counts:
                idle_counts[k] += 1
            progressed = True
            if len(selected) >= max_samples:
                break
        if not progressed:
            break

    if require_episode_coverage:
        counts_by_episode: Dict[str, int] = {}
        for step, _ in selected:
            episode_id = str(step.episode_id)
            counts_by_episode[episode_id] = counts_by_episode.get(episode_id, 0) + 1
        episode_candidates: Dict[str, Tuple[LeRobotV3TrajectoryEpisode, int]] = {}
        for step, previous_action in annotated_steps:
            if int(step.action_kind) in (0, 1, 2, 4, 5, 6, 7, 9):
                episode_candidates.setdefault(str(step.episode_id), (step, previous_action))
        if len(episode_candidates) > max_samples:
            raise ValueError(
                f"max_samples={max_samples} cannot cover all {len(episode_candidates)} evaluation episodes"
            )
        for episode_id, candidate in episode_candidates.items():
            if counts_by_episode.get(episode_id, 0):
                continue
            replace_at = next(
                (i for i in range(len(selected) - 1, -1, -1)
                 if counts_by_episode.get(str(selected[i][0].episode_id), 0) > 1),
                None,
            )
            if len(selected) < max_samples:
                selected.append(candidate)
            elif replace_at is not None:
                removed_id = str(selected[replace_at][0].episode_id)
                counts_by_episode[removed_id] -= 1
                selected[replace_at] = candidate
            else:
                raise ValueError(
                    f"max_samples={max_samples} cannot preserve balanced actions and cover all evaluation episodes"
                )
            counts_by_episode[episode_id] = 1

    if sequential_order:
        selected.sort(key=lambda pair: (str(pair[0].episode_id), int(pair[0].step_index)))

    return [_pack_step(s, prev_act) for s, prev_act in selected]


def _load_train_vla_module() -> Any:
    """Loads kaggle/train_vla_gui_actor.py by path (avoids PyPI `kaggle` package name collision)."""
    import importlib.util

    train_path = Path(__file__).resolve().parent.parent.parent / "kaggle" / "train_vla_gui_actor.py"
    spec = importlib.util.spec_from_file_location("avcs_kaggle_train_vla_gui_actor", train_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load training module from {train_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_dry_run_diagnostic_checkpoint(
    model: nn.Module,
    checkpoint_path: Union[str, Path],
    *,
    model_backend: str,
) -> Optional[Dict[str, Any]]:
    """Restore only a checkpoint explicitly saved from the matching dry-run backend."""
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        return None
    payload = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    if not (
        isinstance(payload, dict)
        and bool(payload.get("dry_run", False))
        and str(payload.get("model_backend", "")) == model_backend
    ):
        return None
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Diagnostic checkpoint has no model_state_dict: {checkpoint_file}")
    incompatible = model.load_state_dict(state, strict=False)
    allowed_missing = {key for key in incompatible.missing_keys if key.startswith("subpixel_offset_head.")}
    other_missing = set(incompatible.missing_keys) - allowed_missing
    if other_missing or incompatible.unexpected_keys:
        raise ValueError(
            "Diagnostic dry-run checkpoint architecture mismatch: "
            f"missing={sorted(other_missing)[:8]} unexpected={incompatible.unexpected_keys[:8]}"
        )
    expected_offset_keys = {
        key for key in model.state_dict() if key.startswith("subpixel_offset_head.")
    }
    if hasattr(model, "subpixel_offset_weights_loaded"):
        model.subpixel_offset_weights_loaded = bool(
            payload.get("subpixel_offset_weights_loaded", False)
            and expected_offset_keys
            and expected_offset_keys.issubset(state.keys())
        )
    return {
        "checkpoint_path": str(checkpoint_file),
        "training_episode_ids": [str(episode_id) for episode_id in payload.get("training_episode_ids", [])],
        "subpixel_offset_weights_loaded": bool(getattr(model, "subpixel_offset_weights_loaded", False)),
        "seed": payload.get("seed"),
        "steps": int(payload.get("steps", 0)),
    }


def run_phase3_overfit_check(
    dataset_paths: Sequence[Union[str, Path]],
    *,
    checkpoint_path: Optional[str] = None,
    model_backend: str = "custom",
    dry_run: bool = False,
    steps: int = 80,
    lr: float = 1e-3,
    max_samples: int = 24,
    min_dpi_scale: Optional[float] = None,
    bbox_half_width: float = 0.035,
    canvas_hw: Tuple[int, int] = (400, 640),
    class_balanced: bool = True,
    micro_batch_size: Optional[int] = None,
    preserve_aspect: Optional[bool] = None,
    output_path: Optional[str] = "benchmarks/results/phase3_gate3_overfit.json",
    export_overlays_dir: Optional[str] = None,
    export_overlays_count: int = 15,
    seed: Optional[int] = None,
    save_model_path: Optional[str] = None,
    include_action_suffix: bool = False,
    all_samples: bool = False,
    eval_prior_context: Optional[str] = None,
    max_pixels: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs Phase 3 Gate 3 mini-batch trajectory overfit on Golden LeRobot v3 episodes."""
    if eval_prior_context is None:
        eval_prior_context = (
            "motor"
            if (all_samples and checkpoint_path and model_backend == "gui_actor_3b")
            else "recorded"
        )
    if eval_prior_context not in ("recorded", "motor", "missing"):
        raise ValueError("eval_prior_context must be 'recorded', 'motor' or 'missing'")
    if max_pixels is not None and max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    if eval_prior_context != "recorded" and (not all_samples or not checkpoint_path or model_backend != "gui_actor_3b"):
        raise ValueError(f"{eval_prior_context} prior context requires --all-samples and a GUI-Actor checkpoint")
    train_mod = _load_train_vla_module()
    QwenGUIActorModel = train_mod.QwenGUIActorModel
    load_checkpoint_into_model = train_mod.load_checkpoint_into_model
    from avcs.models.gui_actor_singlepass import MSGUIActorSinglePassVLA
    from avcs.models.vla_cortex import RollingMemoryState

    coverage = audit_recorded_coverage(
        dataset_paths, min_dpi_scale=min_dpi_scale,
        require_decoded_frames=bool(checkpoint_path and not dry_run and torch.cuda.is_available()),
    )
    episodes = coverage["episodes"]
    if not episodes:
        raise RuntimeError(f"Fail-closed Gate 3: No valid LeRobot v3 episodes found in {list(dataset_paths)}")
    if all_samples and int(steps) != 0:
        raise ValueError("all_samples is evaluation-only; use steps=0")

    use_preserve_aspect = (model_backend == "gui_actor_3b") if preserve_aspect is None else bool(preserve_aspect)
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
    use_dry = bool(dry_run or not torch.cuda.is_available())
    device = torch.device("cuda" if (torch.cuda.is_available() and not use_dry) else "cpu")

    ckpt_rolling_kv = False
    ckpt_action_ctx_fusion = False
    ckpt_memory_recency_decay = 1.0
    ckpt_temporal_residual_decay = 1.0
    ckpt_flow_drag = False
    ckpt_scroll = False
    ckpt_key_payload = False
    checkpoint_loaded = False
    loaded_dry_run_checkpoint = False
    checkpoint_training_episode_ids: List[str] = []
    checkpoint_validation_episode_ids: List[str] = []
    checkpoint_metadata: Dict[str, Any] = {}
    checkpoint_sha256: Optional[str] = None
    if checkpoint_path and not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Requested Phase 3 checkpoint does not exist: {checkpoint_path}")
    if checkpoint_path and Path(checkpoint_path).is_file():
        checkpoint_sha256 = _sha256_file(checkpoint_path)
        try:
            raw_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if not isinstance(raw_meta, dict):
                raise ValueError("checkpoint payload must be a metadata dictionary")
            checkpoint_metadata = {
                key: raw_meta.get(key)
                for key in (
                    "run_id", "training_run_id", "epoch", "global_step", "created_at", "git_commit",
                    "windows_split_disjoint", "windows_episode_split_disjoint",
                    "windows_train_episode_ids", "windows_val_episode_ids",
                    "training_max_pixels", "windows_prior_context",
                    "exclude_mouse_move_spatial_loss", "guard_score_mode",
                    "guard_windows_wilson_lb_pct", "freeze_spatial_keep_lora",
                    "pointer_frozen", "subpixel_offset_weights_loaded",
                    "temporal_residual_decay", "normalize_masked_loss",
                )
                if raw_meta.get(key) is not None
            }
            sd_keys = raw_meta.get("model_state_dict", raw_meta)
            raw_episode_ids = raw_meta.get("windows_train_episode_ids") or raw_meta.get("training_episode_ids") or []
            raw_val_ids = raw_meta.get("windows_val_episode_ids") or raw_meta.get("validation_episode_ids") or []
            for split_name, raw_ids in (("training", raw_episode_ids), ("validation", raw_val_ids)):
                if not isinstance(raw_ids, (list, tuple)):
                    raise ValueError(f"checkpoint {split_name} episode IDs must be an explicit list")
                normalized_ids = [str(value).strip() for value in raw_ids]
                if any(not value or value == "None" for value in normalized_ids):
                    raise ValueError(f"checkpoint {split_name} episode IDs contain an empty value")
                if len(normalized_ids) != len(set(normalized_ids)):
                    raise ValueError(f"checkpoint {split_name} episode IDs contain duplicates")
            checkpoint_training_episode_ids = sorted(str(value).strip() for value in raw_episode_ids)
            checkpoint_validation_episode_ids = sorted(str(value).strip() for value in raw_val_ids)
            ckpt_rolling_kv = bool(
                raw_meta.get("rolling_kv_enabled")
                or (isinstance(sd_keys, dict) and any(str(k).startswith("rolling_memory.") for k in sd_keys))
            )
            ckpt_action_ctx_fusion = bool(
                raw_meta.get("action_context_fusion_enabled")
                or (isinstance(sd_keys, dict) and any(str(k).startswith("action_context_fusion.") for k in sd_keys))
            )
            ckpt_memory_recency_decay = float(raw_meta.get("memory_recency_decay", 1.0))
            ckpt_temporal_residual_decay = float(raw_meta.get("temporal_residual_decay", 1.0))
            ckpt_flow_drag = bool(
                raw_meta.get("flow_drag_trained")
                or (isinstance(sd_keys, dict) and any(str(k).startswith("drag_expert.") for k in sd_keys))
            )
            ckpt_scroll = bool(raw_meta.get("scroll_head_trained"))
            ckpt_key_payload = bool(raw_meta.get("key_payload_trained"))
        except Exception as exc:
            raise ValueError(
                f"Could not verify requested checkpoint metadata: {checkpoint_path}: {exc}"
            ) from exc

    if eval_prior_context != "recorded" and not ckpt_rolling_kv:
        raise ValueError(f"{eval_prior_context} prior context requires a checkpoint with rolling memory enabled")

    # The real GUI-Actor processor takes PIL images. Keep the episode corpus
    # compressed on the host and expand only the current inference batch.
    keep_encoded_rgb = bool(checkpoint_path and not use_dry and model_backend == "gui_actor_3b" and int(steps) == 0)
    samples = _extract_training_samples(
        episodes,
        max_samples=max_samples,
        bbox_half_width=bbox_half_width,
        canvas_hw=canvas_hw,
        balance_classes=class_balanced,
        preserve_aspect=use_preserve_aspect,
        sequential_order=ckpt_rolling_kv,
        require_episode_coverage=bool(checkpoint_path and int(steps) == 0),
        all_samples=all_samples,
        include_action_suffix=include_action_suffix,
        keep_encoded_rgb=keep_encoded_rgb,
        motor_prior=eval_prior_context == "motor",
    )
    if not samples:
        raise RuntimeError("Fail-closed Gate 3: Extracted 0 interactive steps from episodes.")

    has_drag_samples = any(int(s["action_idx"]) == 4 for s in samples)
    has_scroll_samples = any(int(s["action_idx"]) == 5 for s in samples)
    has_key_samples = any(int(s["action_idx"]) == 6 and int(s.get("hid_target", -1)) >= 0 for s in samples)
    eff_enable_drag = bool(ckpt_flow_drag or (int(steps) > 0 and has_drag_samples))
    eff_enable_scroll = bool(ckpt_scroll or (int(steps) > 0 and has_scroll_samples))
    eff_enable_key = bool(ckpt_key_payload or (int(steps) > 0 and has_key_samples))
    checkpoint_pixels = checkpoint_metadata.get("training_max_pixels")
    if checkpoint_pixels is not None and (
        type(checkpoint_pixels) is not int or checkpoint_pixels <= 0
    ):
        raise ValueError("Checkpoint training_max_pixels must be a positive integer")
    effective_max_pixels = max_pixels if max_pixels is not None else (checkpoint_pixels or 1_003_520)

    if model_backend == "gui_actor_3b":
        inferred_qdim: Optional[int] = None
        inferred_bdim: Optional[int] = None
        if checkpoint_path:
            try:
                _hdr = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                _sd = _hdr.get("model_state_dict") if isinstance(_hdr, dict) else None
                if isinstance(_sd, dict):
                    _qp = _sd.get("query_proj.0.weight")
                    if _qp is None:
                        _qp = _sd.get("query_proj.weight")
                    _pp = _sd.get("patch_proj.0.weight")
                    if _pp is None:
                        _pp = _sd.get("patch_proj.weight")
                    if hasattr(_qp, "ndim") and _qp.ndim == 2:
                        inferred_qdim = int(_qp.shape[0])
                        inferred_bdim = int(_qp.shape[1])
                    if hasattr(_pp, "ndim") and _pp.ndim == 2:
                        inferred_bdim = int(_pp.shape[1])
            except Exception:
                pass
        extra_dim_kwargs: Dict[str, Any] = {}
        if use_dry and inferred_qdim is not None:
            extra_dim_kwargs["query_dim"] = inferred_qdim
        if use_dry and inferred_bdim is not None:
            extra_dim_kwargs["backbone_hidden_dim"] = inferred_bdim
        model = MSGUIActorSinglePassVLA(
            dry_run=use_dry,
            max_pixels=effective_max_pixels,
            lora_layers=0,
            train_pointer_head=True,
            enable_rolling_kv=ckpt_rolling_kv,
            enable_flow_drag=eff_enable_drag,
            enable_token_pruning=False,
            enable_action_context_fusion=ckpt_action_ctx_fusion,
            memory_recency_decay=ckpt_memory_recency_decay,
            temporal_residual_decay=ckpt_temporal_residual_decay,
            detach_action_from_backbone=bool(checkpoint_metadata.get("detach_action_from_backbone", True)),
            **extra_dim_kwargs,
        )
        if checkpoint_path and not use_dry:
            load_checkpoint_into_model(model, checkpoint_path)
            checkpoint_loaded = True
        elif checkpoint_path and use_dry:
            # Never load a real Step 4 checkpoint into the synthetic dry-run architecture.
            restored = load_dry_run_diagnostic_checkpoint(
                model, checkpoint_path, model_backend=model_backend
            )
            if restored is not None:
                restored_episode_ids = restored.get("training_episode_ids", [])
                if restored_episode_ids:
                    checkpoint_training_episode_ids = sorted({str(value) for value in restored_episode_ids if str(value)})
                checkpoint_loaded = True
                loaded_dry_run_checkpoint = True
            else:
                raise ValueError(
                    "Requested checkpoint was not loaded: dry-run evaluation only accepts a matching "
                    "diagnostic checkpoint (dry_run=true and matching model_backend)."
                )
    elif use_dry:
        model = QwenGUIActorModel(
            dry_run=True,
            backbone_hidden_dim=512,
            pointer_hidden_dim=512,
            query_dim=512,
        )
    else:
        model = QwenGUIActorModel(
            dry_run=False,
            pointer_hidden_dim=512,
            query_dim=512,
            lora_layers=0,
        )
        if checkpoint_path:
            load_checkpoint_into_model(model, checkpoint_path)
            checkpoint_loaded = True

    if checkpoint_path and not checkpoint_loaded:
        raise ValueError(f"Requested checkpoint was not loaded by backend={model_backend!r} dry_run={use_dry}.")

    model.to(device)
    if int(steps) > 0:
        model.train()
    else:
        model.eval()

    # Compute inverse-frequency class weights so rare actions (double_click,
    # right_click, drag_start, stop, scroll) are weighted equally with mouse_move.
    sampled_counts: Counter[int] = Counter(int(s["action_idx"]) for s in samples)
    action_class_weights: Optional[torch.Tensor] = None
    if class_balanced and len(sampled_counts) > 1:
        num_classes = len(ACTION_VOCAB_10)
        weights = torch.ones(num_classes, dtype=torch.float32, device=device)
        total_n = float(len(samples))
        n_present = float(len(sampled_counts))
        for cls_idx, cnt in sampled_counts.items():
            raw_w = total_n / (n_present * float(max(1, cnt)))
            weights[cls_idx] = min(10.0, max(0.25, raw_w))
        present_mean = float(sum(weights[c].item() for c in sampled_counts) / n_present)
        if present_mean > 0:
            for c in sampled_counts:
                weights[c] = weights[c] / present_mean
        action_class_weights = weights

    criterion = UnifiedMultiTaskLoss(
        weight_action=5.0,
        weight_coord_l1=10.0,
        weight_coord_l2=10.0,
        weight_patch_ce=5.0,
        enable_scroll=eff_enable_scroll,
        enable_flow_drag=eff_enable_drag,
        enable_key_payload=eff_enable_key,
    )
    if int(steps) > 0:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for p in trainable:
            if p.dtype != torch.float32:
                p.data = p.data.float()
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    else:
        trainable = []
        optimizer = None
    subpixel_gate_positive = 0.0
    subpixel_gate_candidates = 0
    subpixel_local_supervision = 0.0

    imgs_list = [s["image"] for s in samples]
    uniform_shapes = not keep_encoded_rgb and len({tuple(im.shape) for im in imgs_list}) == 1
    imgs = torch.stack(imgs_list, dim=0).to(device) if uniform_shapes else None
    queries = [s["instruction"] for s in samples]
    target_actions = torch.tensor([s["action_idx"] for s in samples], dtype=torch.long, device=device)
    spatial_loss_mask_all = torch.zeros_like(target_actions, dtype=torch.bool)
    for action_id in SPATIAL_ACTION_IDS:
        spatial_loss_mask_all |= target_actions.eq(action_id)
    target_coords = torch.tensor([s["target_xy"] for s in samples], dtype=torch.float32, device=device)
    target_bboxes = torch.tensor([s["target_bbox"] for s in samples], dtype=torch.float32, device=device)
    target_scroll = torch.tensor([s["scroll_target"] for s in samples], dtype=torch.float32, device=device)
    target_drag = torch.tensor([s["drag_target"] for s in samples], dtype=torch.float32, device=device)
    target_hid = torch.tensor([s["hid_target"] for s in samples], dtype=torch.long, device=device)
    target_modifiers = torch.tensor([s["modifier_target"] for s in samples], dtype=torch.float32, device=device)
    prev_actions_all = torch.tensor([s["prev_action_idx"] for s in samples], dtype=torch.long, device=device)
    cursor_pre_all = torch.tensor([s["cursor_pre_xy"] for s in samples], dtype=torch.float32, device=device)

    n_samples = len(samples)
    evaluated_episode_ids = sorted({str(s.get("episode_id") or "") for s in samples})
    if (not uniform_shapes) or ckpt_rolling_kv:
        mb = 1
    elif micro_batch_size is not None and micro_batch_size > 0:
        mb = min(n_samples, int(micro_batch_size))
    elif use_dry:
        mb = n_samples
    else:
        has_lora = bool(getattr(model, "lora_config", None))
        mb = 1 if has_lora else 2

    rgb_checked: Counter[str] = Counter()
    rgb_nonuniform: Counter[str] = Counter()

    def _slice_imgs(s_idx: int, e_idx: int) -> Any:
        if keep_encoded_rgb:
            batch = []
            for idx in range(s_idx, e_idx):
                rgb = _decode_sample_rgb(imgs_list[idx], canvas_hw, use_preserve_aspect)
                episode_id = samples[idx]["episode_id"]
                rgb_checked[episode_id] += 1
                rgb_nonuniform[episode_id] += int(any(lo != hi for lo, hi in rgb.getextrema()))
                batch.append(rgb)
            return batch
        if imgs is not None:
            return imgs[s_idx:e_idx]
        if e_idx - s_idx == 1:
            return imgs_list[s_idx].unsqueeze(0).to(device)
        return [imgs_list[i].to(device) for i in range(s_idx, e_idx)]

    t0 = time.perf_counter()
    losses: List[float] = []
    for step_idx in range(int(steps)):
        optimizer.zero_grad()
        step_loss_acc = 0.0
        n_chunks = max(1, math.ceil(n_samples / mb))
        train_ep_memories: Dict[str, RollingMemoryState] = {}
        for s_idx in range(0, n_samples, mb):
            e_idx = min(n_samples, s_idx + mb)
            chunk_weight = float(e_idx - s_idx) / float(n_samples)
            sub_act = target_actions[s_idx:e_idx]
            sub_drag = target_drag[s_idx:e_idx]
            sub_cpre = cursor_pre_all[s_idx:e_idx]
            sub_prev = prev_actions_all[s_idx:e_idx]
            if model_backend == "gui_actor_3b" and (ckpt_rolling_kv or eff_enable_drag):
                sub_ms = None
                if ckpt_rolling_kv and (e_idx - s_idx == 1):
                    eid = str(samples[s_idx].get("episode_id") or "ep")
                    sub_ms = train_ep_memories.setdefault(eid, RollingMemoryState(max_history_steps=16))
                out = model(
                    _slice_imgs(s_idx, e_idx),
                    queries=queries[s_idx:e_idx],
                    memory_state=sub_ms,
                    prev_actions=sub_prev,
                    cursor_pre_xy=sub_cpre,
                    target_drag=(sub_drag if eff_enable_drag else None),
                    drag_mask=((sub_act == 4) if eff_enable_drag else None),
                )
            else:
                out = model(_slice_imgs(s_idx, e_idx), queries=queries[s_idx:e_idx])
            loss_dict = criterion(
                model_out=out,
                target_actions=sub_act,
                target_coords=target_coords[s_idx:e_idx],
                target_scroll=target_scroll[s_idx:e_idx],
                target_drag=sub_drag,
                raw_policy=model,
                cursor_pre_xy=sub_cpre,
                target_bboxes=target_bboxes[s_idx:e_idx],
                action_class_weights=action_class_weights,
                spatial_loss_mask=spatial_loss_mask_all[s_idx:e_idx],
                scroll_mask=(sub_act == 5),
                drag_mask=(sub_act == 4),
                target_hid=target_hid[s_idx:e_idx],
                target_modifiers=target_modifiers[s_idx:e_idx],
                key_mask=(sub_act == 6),
            )
            loss = loss_dict["loss"]
            if "subpixel_pos_frac" in loss_dict:
                spatial_n = int(spatial_loss_mask_all[s_idx:e_idx].sum().item())
                if spatial_n:
                    subpixel_gate_positive += float(loss_dict["subpixel_pos_frac"].detach().item()) * spatial_n
                    subpixel_gate_candidates += spatial_n
                    local_frac = loss_dict.get("subpixel_local_supervision_frac")
                    if torch.is_tensor(local_frac):
                        subpixel_local_supervision += float(local_frac.detach().item()) * spatial_n
            if not torch.isfinite(loss):
                batch_actions = [
                    ACTION_VOCAB_10[int(a)] if 0 <= int(a) < len(ACTION_VOCAB_10) else str(int(a))
                    for a in target_actions[s_idx:e_idx].tolist()
                ]
                finite_flags = {
                    k: bool(torch.isfinite(out[k]).all().item())
                    for k in ("action_logits", "attn_logits", "attn_probs", "target_coords", "subpixel_coords")
                    if k in out and torch.is_tensor(out[k])
                }
                term_vals = {
                    k: float(v.item()) if torch.is_tensor(v) else v
                    for k, v in loss_dict.items()
                }
                diag = (
                    f"step={step_idx}/{steps} slice=[{s_idx}:{e_idx}] actions={batch_actions} "
                    f"backbone_overflow={out.get('backbone_overflow')} "
                    f"finite_flags={finite_flags} terms={term_vals}"
                )
                print(f"[Gate3][NON-FINITE] {diag}", flush=True)
                raise RuntimeError(f"Non-finite loss during Gate 3 overfit check: {loss.item()} | {diag}")
            (loss * chunk_weight).backward()
            step_loss_acc += float(loss.item()) * chunk_weight
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(step_loss_acc)
        if step_idx == 0 or (step_idx + 1) % 5 == 0 or (step_idx + 1) == int(steps):
            print(
                f"[Gate3] step {step_idx + 1}/{int(steps)} | loss={step_loss_acc:.4f}",
                flush=True,
            )

    if (
        model_backend == "gui_actor_3b"
        and int(steps) > 0
        and subpixel_local_supervision > 0.0
        and hasattr(model, "subpixel_offset_weights_loaded")
    ):
        model.subpixel_offset_weights_loaded = True
    model.eval()
    all_preds: List[torch.Tensor] = []
    all_sharp_xy: List[torch.Tensor] = []
    all_sub_xy: List[torch.Tensor] = []
    all_peak_probs: List[torch.Tensor] = []
    all_scroll_preds: List[torch.Tensor] = []
    all_drag_preds: List[Optional[torch.Tensor]] = []
    all_hid_preds: List[Optional[torch.Tensor]] = []
    all_mod_preds: List[Optional[torch.Tensor]] = []
    eval_ep_memories: Dict[str, RollingMemoryState] = {}
    with torch.no_grad():
        for s_idx in range(0, n_samples, mb):
            e_idx = min(n_samples, s_idx + mb)
            if model_backend == "gui_actor_3b" and ckpt_rolling_kv and (e_idx - s_idx == 1):
                sample_i = samples[s_idx]
                eid = str(sample_i.get("episode_id") or "ep")
                ms = eval_ep_memories.setdefault(eid, RollingMemoryState(max_history_steps=16))
                if eval_prior_context == "missing":
                    prev_action, cursor_pre = len(ACTION_VOCAB_10), [0.5, 0.5]
                else:
                    prev_action = int(sample_i.get("prev_action_idx", len(ACTION_VOCAB_10)))
                    cursor_pre = sample_i.get("cursor_pre_xy", [0.5, 0.5])
                eval_out = model(
                    _slice_imgs(s_idx, e_idx),
                    queries=queries[s_idx:e_idx],
                    memory_state=ms,
                    prev_actions=torch.tensor([prev_action], dtype=torch.long, device=device),
                    cursor_pre_xy=torch.tensor([cursor_pre], dtype=torch.float32, device=device),
                )
            else:
                eval_out = model(_slice_imgs(s_idx, e_idx), queries=queries[s_idx:e_idx])
            all_preds.append(eval_out["action_logits"].argmax(dim=-1))
            if "scroll_delta" in eval_out and torch.is_tensor(eval_out["scroll_delta"]):
                all_scroll_preds.append(eval_out["scroll_delta"].detach().cpu().float())
            else:
                all_scroll_preds.append(torch.zeros((e_idx - s_idx, 2), dtype=torch.float32))
            dt_pred = eval_out.get("drag_trajectory")
            if torch.is_tensor(dt_pred):
                all_drag_preds.extend([dt_pred[j].detach().cpu().float() for j in range(e_idx - s_idx)])
            else:
                all_drag_preds.extend([None] * (e_idx - s_idx))
            hk_pred = eval_out.get("hid_logits")
            if torch.is_tensor(hk_pred):
                all_hid_preds.extend([hk_pred[j].argmax(dim=-1).detach().cpu() for j in range(e_idx - s_idx)])
            else:
                all_hid_preds.extend([None] * (e_idx - s_idx))
            md_pred = eval_out.get("modifier_probs")
            if torch.is_tensor(md_pred):
                all_mod_preds.extend([(md_pred[j] > 0.5).float().detach().cpu() for j in range(e_idx - s_idx)])
            else:
                all_mod_preds.extend([None] * (e_idx - s_idx))

            logits = eval_out["attn_logits"]
            pcoords = eval_out["patch_coords"]
            if pcoords.dim() == 2:
                pcoords = pcoords.unsqueeze(0).expand(logits.shape[0], -1, -1)
            sharp_w = torch.softmax(logits / 0.05, dim=-1)
            if sharp_w.dim() == 2:
                sharp_w = sharp_w.unsqueeze(1)
            all_sharp_xy.append(torch.bmm(sharp_w, pcoords).squeeze(1))
            all_sub_xy.append(eval_out["subpixel_coords"])
            probs = eval_out.get("attn_probs")
            if probs is None:
                probs = torch.softmax(logits.reshape(logits.shape[0], -1), dim=-1)
            else:
                probs = probs.reshape(probs.shape[0], -1)
            all_peak_probs.append(probs.max(dim=-1).values)

        action_preds = torch.cat(all_preds, dim=0)
        sharp_xy = torch.cat(all_sharp_xy, dim=0)
        sub_xy = torch.cat(all_sub_xy, dim=0)
        peak_probs = torch.cat(all_peak_probs, dim=0)
        action_acc = float((action_preds == target_actions).float().mean().item()) * 100.0

        sharp_hits = 0
        sub_hits = 0
        spatial_samples = 0
        spatial_sharp_hits = 0
        spatial_sub_hits = 0
        per_prim_total: Counter[int] = Counter()
        per_prim_ok: Counter[int] = Counter()
        confusion_counts: Dict[str, Counter[str]] = {}
        spatial_sample_diagnostics: List[Dict[str, Any]] = []
        for i in range(n_samples):
            tgt_cls = int(target_actions[i].item())
            pred_cls = int(action_preds[i].item())
            tgt_name = ACTION_VOCAB_10[tgt_cls] if 0 <= tgt_cls < len(ACTION_VOCAB_10) else str(tgt_cls)
            pred_name = ACTION_VOCAB_10[pred_cls] if 0 <= pred_cls < len(ACTION_VOCAB_10) else str(pred_cls)
            per_prim_total[tgt_cls] += 1
            confusion_counts.setdefault(tgt_name, Counter())[pred_name] += 1
            if pred_cls == tgt_cls:
                per_prim_ok[tgt_cls] += 1

            bx1, by1, bx2, by2 = target_bboxes[i].tolist()
            sx, sy = sharp_xy[i, 0].item(), sharp_xy[i, 1].item()
            in_sharp = bool(bx1 <= sx <= bx2 and by1 <= sy <= by2)
            px, py = sub_xy[i, 0].item(), sub_xy[i, 1].item()
            in_sub = bool(bx1 <= px <= bx2 and by1 <= py <= by2)
            if in_sharp:
                sharp_hits += 1
            if in_sub:
                sub_hits += 1
            if tgt_cls in SPATIAL_ACTION_IDS:
                spatial_samples += 1
                target_x = float(target_coords[i, 0].item())
                target_y = float(target_coords[i, 1].item())
                width = int(samples[i].get("screen_width", canvas_hw[1]))
                height = int(samples[i].get("screen_height", canvas_hw[0]))
                sharp_error_norm = math.hypot(sx - target_x, sy - target_y)
                sub_error_norm = math.hypot(px - target_x, py - target_y)
                spatial_sample_diagnostics.append({
                    "episode_id": str(samples[i].get("episode_id", "")),
                    "step_index": int(samples[i].get("step_index", -1)),
                    "action": ACTION_VOCAB_10[tgt_cls],
                    "predicted_action": ACTION_VOCAB_10[pred_cls],
                    "action_correct": pred_cls == tgt_cls,
                    "target_xy_norm": [round(target_x, 6), round(target_y, 6)],
                    "sharp_xy_norm": [round(sx, 6), round(sy, 6)],
                    "subpixel_xy_norm": [round(px, 6), round(py, 6)],
                    "sharp_error_px": round(math.hypot((sx - target_x) * width, (sy - target_y) * height), 3),
                    "subpixel_error_px": round(math.hypot((px - target_x) * width, (py - target_y) * height), 3),
                    "sharp_bbox_hit": in_sharp,
                    "subpixel_bbox_hit": in_sub,
                })
                if in_sharp:
                    spatial_sharp_hits += 1
                if in_sub:
                    spatial_sub_hits += 1

    per_primitive_recall: Dict[str, Dict[str, Any]] = {}
    for cls_idx in sorted(per_prim_total):
        name = ACTION_VOCAB_10[cls_idx] if 0 <= cls_idx < len(ACTION_VOCAB_10) else str(cls_idx)
        tot = per_prim_total[cls_idx]
        ok = per_prim_ok[cls_idx]
        per_primitive_recall[name] = {
            "correct": ok,
            "total": tot,
            "recall_pct": round((ok / max(1, tot)) * 100.0, 2),
        }
    macro_recall = (
        sum(v["recall_pct"] for v in per_primitive_recall.values()) / max(1, len(per_primitive_recall))
    )
    macro_recall_10 = sum(
        per_primitive_recall.get(name, {}).get("recall_pct", 0.0) for name in ACTION_VOCAB_10
    ) / float(len(ACTION_VOCAB_10))
    sub_px_errs = sorted(d["subpixel_error_px"] for d in spatial_sample_diagnostics)
    sharp_px_errs = sorted(d["sharp_error_px"] for d in spatial_sample_diagnostics)
    click_drag_errs = sorted(
        d["subpixel_error_px"] for d in spatial_sample_diagnostics if d["action"] != "mouse_move"
    )
    move_errs = sorted(
        d["subpixel_error_px"] for d in spatial_sample_diagnostics if d["action"] == "mouse_move"
    )

    def _pct(vals: List[float], q: float) -> Optional[float]:
        if not vals:
            return None
        idx = min(len(vals) - 1, max(0, math.ceil(len(vals) * q) - 1))
        return round(float(vals[idx]), 3)

    spatial_error_summary = {
        "subpixel_p50_px": _pct(sub_px_errs, 0.50),
        "subpixel_p90_px": _pct(sub_px_errs, 0.90),
        "subpixel_p95_px": _pct(sub_px_errs, 0.95),
        "sharp_p50_px": _pct(sharp_px_errs, 0.50),
        "sharp_p90_px": _pct(sharp_px_errs, 0.90),
        "sharp_p95_px": _pct(sharp_px_errs, 0.95),
        "subpixel_hit_10px_pct": round(100.0 * sum(1 for e in sub_px_errs if e <= 10.0) / len(sub_px_errs), 2) if sub_px_errs else None,
        "subpixel_hit_15px_pct": round(100.0 * sum(1 for e in sub_px_errs if e <= 15.0) / len(sub_px_errs), 2) if sub_px_errs else None,
        "subpixel_hit_25px_pct": round(100.0 * sum(1 for e in sub_px_errs if e <= 25.0) / len(sub_px_errs), 2) if sub_px_errs else None,
        "click_drag_p50_px": _pct(click_drag_errs, 0.50),
        "click_drag_samples": len(click_drag_errs),
        "mouse_move_p50_px": _pct(move_errs, 0.50),
        "mouse_move_samples": len(move_errs),
    }

    elapsed_s = time.perf_counter() - t0
    overall_sharp_acc = (sharp_hits / n_samples) * 100.0
    overall_sub_acc = (sub_hits / n_samples) * 100.0
    if spatial_samples > 0:
        sharp_acc = (spatial_sharp_hits / spatial_samples) * 100.0
        sub_acc = (spatial_sub_hits / spatial_samples) * 100.0
    else:
        sharp_acc = overall_sharp_acc
        sub_acc = overall_sub_acc
    best_bbox_acc = max(sharp_acc, sub_acc)
    # Inference-only reports are useful for checkpoint evaluation, but they do
    # not establish that this balanced set can be overfit. Require real optimizer
    # steps before allowing this specific gate to pass.
    training_performed = int(steps) > 0 and bool(losses)
    gate3_passed = bool(training_performed and best_bbox_acc >= 98.0 and action_acc >= 99.0)
    report_training_episode_ids = (
        evaluated_episode_ids if training_performed else checkpoint_training_episode_ids
    )
    episode_overlap = sorted(set(report_training_episode_ids) & set(evaluated_episode_ids))
    if training_performed:
        evaluation_independence = "same_samples_as_overfit_training"
        metric_scope = "memorization_diagnostic_not_held_out_validation"
    elif checkpoint_loaded and report_training_episode_ids:
        evaluation_independence = "checkpoint_training_episode_overlap" if episode_overlap else "held_out_episodes"
        metric_scope = "checkpoint_training_episode_overlap" if episode_overlap else "held_out_episode_checkpoint_evaluation"
    elif checkpoint_loaded:
        evaluation_independence = "checkpoint_inference_only"
        metric_scope = "checkpoint_inference_only_not_held_out_validation"
    else:
        evaluation_independence = "dry_run_initialization_inference_only"
        metric_scope = "inference_only_not_overfit"

    checkpoint_train_validation_overlap = sorted(
        set(checkpoint_training_episode_ids) & set(checkpoint_validation_episode_ids)
    )
    declared_split_disjoint = bool(
        checkpoint_training_episode_ids
        and checkpoint_validation_episode_ids
        and not checkpoint_train_validation_overlap
        and (
            checkpoint_metadata.get("windows_split_disjoint") is True
            or checkpoint_metadata.get("windows_episode_split_disjoint") is True
        )
    )
    held_out_validation_passed = bool(
        checkpoint_loaded
        and not training_performed
        and not include_action_suffix
        and bool(report_training_episode_ids)
        and not episode_overlap
        and declared_split_disjoint
        and bool(evaluated_episode_ids)
        and set(evaluated_episode_ids) == set(checkpoint_validation_episode_ids)
    )
    checkpoint_file = Path(checkpoint_path) if checkpoint_path else None
    checkpoint_hash_after_eval = _sha256_file(checkpoint_file) if checkpoint_file and checkpoint_file.is_file() else None
    if checkpoint_sha256 is not None and checkpoint_hash_after_eval != checkpoint_sha256:
        raise RuntimeError("Checkpoint contents changed during evaluation; refusing to emit provenance report.")
    checkpoint_provenance = {
        "path": str(checkpoint_file.resolve()) if checkpoint_file else None,
        "sha256": checkpoint_sha256,
        "loaded": bool(checkpoint_loaded),
        "run_metadata": checkpoint_metadata,
        "freshness_status": "unverified",
        "latest_status": "not_asserted",
        # A directory or filename containing "latest" is a mutable alias, not run provenance.
        "run_label": str(checkpoint_metadata.get("run_id") or checkpoint_metadata.get("training_run_id") or "unspecified_run"),
    }
    split_provenance = {
        "split_name": "checkpoint_recorded_windows_train_vs_evaluation_episodes",
        "checkpoint_training_episode_ids": checkpoint_training_episode_ids,
        "checkpoint_validation_episode_ids": checkpoint_validation_episode_ids,
        "checkpoint_train_validation_overlap": checkpoint_train_validation_overlap,
        "checkpoint_split_disjoint": declared_split_disjoint,
        "evaluation_episode_ids": evaluated_episode_ids,
        "evaluation_train_overlap": episode_overlap,
        "evaluation_validation_overlap": sorted(set(evaluated_episode_ids) & set(checkpoint_validation_episode_ids)),
        "held_out_from_checkpoint_training": bool(checkpoint_loaded and checkpoint_training_episode_ids and not episode_overlap),
        "checkpoint_split_claim": checkpoint_metadata.get(
            "windows_split_disjoint", checkpoint_metadata.get("windows_episode_split_disjoint")
        ),
        "held_out_validation_verified": held_out_validation_passed,
    }

    sampled_action_counts = {
        ACTION_VOCAB_10[k]: int(v) for k, v in sorted(sampled_counts.items()) if 0 <= k < len(ACTION_VOCAB_10)
    }

    overlays_saved = 0
    if export_overlays_dir and int(export_overlays_count) > 0:
        from PIL import Image, ImageDraw
        from avcs.control.capability import CapabilityKernel, GroundingEvidence, MUTATING_OPS as KERNEL_MUTATING_OPS

        ov_root = Path(export_overlays_dir)
        ov_root.mkdir(parents=True, exist_ok=True)
        kernel = CapabilityKernel(granted_ops=tuple(KERNEL_MUTATING_OPS), min_peak_probability=0.75)

        by_gt: Dict[int, List[int]] = {}
        for idx in range(n_samples):
            by_gt.setdefault(int(target_actions[idx].item()), []).append(idx)
        chosen_indices: List[int] = []
        cls_order = sorted(by_gt.keys())
        cursors_ov = {c: 0 for c in cls_order}
        while len(chosen_indices) < min(int(export_overlays_count), n_samples):
            added = False
            for c in cls_order:
                pool = by_gt[c]
                if cursors_ov[c] < len(pool):
                    chosen_indices.append(pool[cursors_ov[c]])
                    cursors_ov[c] += 1
                    added = True
                    if len(chosen_indices) >= min(int(export_overlays_count), n_samples):
                        break
            if not added:
                break

        for rank_i, idx in enumerate(chosen_indices):
            tgt_cls = int(target_actions[idx].item())
            pred_cls = int(action_preds[idx].item())
            gt_name = ACTION_VOCAB_10[tgt_cls] if 0 <= tgt_cls < len(ACTION_VOCAB_10) else str(tgt_cls)
            pred_name = ACTION_VOCAB_10[pred_cls] if 0 <= pred_cls < len(ACTION_VOCAB_10) else str(pred_cls)
            pk = float(peak_probs[idx].item())
            px_norm = float(sub_xy[idx, 0].item())
            py_norm = float(sub_xy[idx, 1].item())

            if keep_encoded_rgb:
                pil_img = _decode_sample_rgb(imgs_list[idx], canvas_hw, use_preserve_aspect)
                rgb_np = np.asarray(pil_img)
            else:
                rgb_np = (imgs_list[idx].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                pil_img = Image.fromarray(rgb_np, mode="RGB")
            ih, iw = rgb_np.shape[0], rgb_np.shape[1]

            dec = kernel.authorize(
                op=pred_name,
                query=queries[idx],
                evidence=GroundingEvidence(
                    candidate_point_norm=(px_norm, py_norm),
                    peak_probability=pk,
                    target_present=pk >= kernel.min_peak_probability,
                    authorized=True,
                    active_query=queries[idx],
                ),
                frame=rgb_np,
            )

            draw = ImageDraw.Draw(pil_img)
            bx1, by1, bx2, by2 = target_bboxes[idx].tolist()
            if tgt_cls in SPATIAL_ACTION_IDS:
                draw.rectangle(
                    (int(bx1 * iw), int(by1 * ih), int(bx2 * iw), int(by2 * ih)),
                    outline=(70, 235, 110),
                    width=2,
                )
            cx = max(0, min(iw - 1, int(round(px_norm * iw))))
            cy = max(0, min(ih - 1, int(round(py_norm * ih))))
            r = 11
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 50, 50), width=3)
            draw.line((cx - r - 5, cy, cx + r + 5, cy), fill=(255, 50, 50), width=2)
            draw.line((cx, cy - r - 5, cx, cy + r + 5), fill=(255, 50, 50), width=2)
            draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 255, 0))

            badge = "ALLOW" if dec.allowed else "BLOCK"
            hud = f"pred={pred_name} vs gt={gt_name} | peak={pk:.3f} | {badge}"
            draw.rectangle((0, 0, iw, 24), fill=(15, 18, 24))
            draw.text((6, 5), hud, fill=(90, 245, 140) if dec.allowed else (255, 110, 110))
            pil_img.save(ov_root / f"win_{rank_i:02d}_gt_{gt_name}_pred_{pred_name}.png", format="PNG")
            overlays_saved += 1

    scroll_preds_all = torch.cat(all_scroll_preds, dim=0) if all_scroll_preds else torch.zeros((n_samples, 2))
    scroll_l1_vals: List[float] = []
    drag_wp_l1_vals: List[float] = []
    drag_ep_l1_vals: List[float] = []
    hid_hits = 0
    mod_hits = 0
    key_eval_samples = 0
    mod_eval_samples = 0
    for i, s_item in enumerate(samples):
        tgt_cls = int(s_item["action_idx"])
        if tgt_cls == 5:
            tgt_s = torch.tensor(s_item.get("scroll_target", [0.0, 0.0]), dtype=torch.float32)
            scroll_l1_vals.append(float(torch.abs(scroll_preds_all[i] - tgt_s).mean().item()))
        elif tgt_cls == 4 and all_drag_preds[i] is not None:
            tgt_d = torch.tensor(s_item.get("drag_target"), dtype=torch.float32)
            pred_d = all_drag_preds[i]
            assert pred_d is not None
            drag_wp_l1_vals.append(float(torch.abs(pred_d - tgt_d).mean().item()))
            drag_ep_l1_vals.append(float(torch.abs(pred_d[-1] - tgt_d[-1]).mean().item()))
        elif tgt_cls == 6:
            if int(s_item.get("hid_target", -1)) >= 0:
                key_eval_samples += 1
                if all_hid_preds[i] is not None and int(all_hid_preds[i].item()) == int(s_item["hid_target"]):
                    hid_hits += 1
            if all_mod_preds[i] is not None:
                mod_eval_samples += 1
                tgt_m = torch.tensor(s_item.get("modifier_target", [0.0, 0.0, 0.0, 0.0]), dtype=torch.float32)
                if torch.equal(all_mod_preds[i], tgt_m):
                    mod_hits += 1

    payload_metrics = {
        "scroll_eval_samples": len(scroll_l1_vals),
        "scroll_delta_l1": round(sum(scroll_l1_vals) / max(1, len(scroll_l1_vals)), 4) if scroll_l1_vals else None,
        "drag_eval_samples": len(drag_wp_l1_vals),
        "drag_waypoint_l1": round(sum(drag_wp_l1_vals) / max(1, len(drag_wp_l1_vals)), 4) if drag_wp_l1_vals else None,
        "drag_endpoint_l1": round(sum(drag_ep_l1_vals) / max(1, len(drag_ep_l1_vals)), 4) if drag_ep_l1_vals else None,
        "key_eval_samples": key_eval_samples,
        "modifier_eval_samples": mod_eval_samples,
        "hid_acc_pct": round((hid_hits / max(1, key_eval_samples)) * 100.0, 2) if key_eval_samples else None,
        "modifier_acc_pct": round((mod_hits / max(1, mod_eval_samples)) * 100.0, 2) if mod_eval_samples else None,
    }

    interaction_actions = set(ACTION_VOCAB_10) - {"wait", "mouse_move"}
    interaction_count = sum(sum(confusion_counts.get(name, {}).values()) for name in interaction_actions)
    interaction_correct = sum(confusion_counts.get(name, {}).get(name, 0) for name in interaction_actions)
    interaction_waits = sum(confusion_counts.get(name, {}).get("wait", 0) for name in interaction_actions)
    report = {
        "phase": "phase3_gate3_overfit_check",
        "model_backend": model_backend,
        "dry_run": use_dry,
        "checkpoint": checkpoint_path,
        "checkpoint_provenance": checkpoint_provenance,
        "split_provenance": split_provenance,
        "checkpoint_loaded": checkpoint_loaded,
        "seed": int(seed) if seed is not None else None,
        "saved_model_path": None,
        "model_initialization": (
            "dry_run_checkpoint" if loaded_dry_run_checkpoint
            else ("checkpoint" if checkpoint_loaded else "dry_run_initialization")
        ),
        "class_balanced": bool(class_balanced),
        "sampling_mode": "all_sequential_steps" if all_samples else (
            "class_balanced" if class_balanced else "sequential_prefix"
        ),
        "preserve_aspect": bool(use_preserve_aspect),
        "max_pixels": effective_max_pixels if model_backend == "gui_actor_3b" else None,
        "rolling_kv_enabled": bool(ckpt_rolling_kv),
        "evaluation_prior_context": eval_prior_context if ckpt_rolling_kv and mb == 1 else "unused",
        "evaluation_action_suffix_enabled": include_action_suffix,
        "flow_drag_enabled": bool(ckpt_flow_drag),
        "micro_batch_size": mb,
        "episode_count": coverage["episode_count"],
        "qa_eligible_episode_ids": sorted({str(ep[0].episode_id) for ep in episodes if ep}),
        "qa_passed_episodes": coverage["qa_passed_episodes"],
        "action_counts": coverage["action_counts"],
        "sampled_action_counts": sampled_action_counts,
        "missing_primitives": coverage["missing_primitives"],
        "overfit_samples": n_samples,
        "training_samples": n_samples if int(steps) > 0 else 0,
        "evaluation_samples": n_samples,
        "evaluated_rgb_by_episode": {
            eid: {"decoded_frames": count, "spatially_nonuniform_frames": rgb_nonuniform[eid]}
            for eid, count in sorted(rgb_checked.items())
        } if keep_encoded_rgb else None,
        "training_episode_ids": report_training_episode_ids,
        "evaluation_episode_ids": evaluated_episode_ids,
        "train_eval_episode_overlap": episode_overlap,
        "evaluation_independence": evaluation_independence,
        "held_out_validation_passed": held_out_validation_passed,
        "held_out_validation_blockers": [
            reason for condition, reason in (
                (not checkpoint_loaded, "checkpoint_not_loaded"),
                (training_performed, "evaluation_dataset_also_used_for_training"),
                (include_action_suffix, "action_suffix_label_leak_enabled"),
                (not bool(report_training_episode_ids), "checkpoint_training_episode_ids_missing"),
                (bool(episode_overlap), "training_evaluation_episode_overlap"),
                (not declared_split_disjoint, "checkpoint_train_validation_split_not_verified_disjoint"),
                (
                    not bool(evaluated_episode_ids)
                    or set(evaluated_episode_ids) != set(checkpoint_validation_episode_ids),
                    "evaluation_episodes_not_in_checkpoint_validation_split",
                ),
            ) if condition
        ],
        "metric_scope": metric_scope,
        "spatial_bbox_samples": spatial_samples,
        "spatial_supervision_samples": int(spatial_loss_mask_all.sum().item()),
        "subpixel_gate_positive_samples_per_forward": round(subpixel_gate_positive / max(1, int(steps)), 3),
        "subpixel_gate_candidate_samples_per_forward": round(subpixel_gate_candidates / max(1, int(steps)), 3),
        "subpixel_gate_positive_fraction": round(
            subpixel_gate_positive / max(1.0, float(subpixel_gate_candidates)), 4
        ),
        "subpixel_local_supervision_fraction": round(
            subpixel_local_supervision / max(1.0, float(subpixel_gate_candidates)), 4
        ),
        "spatial_sample_diagnostics": spatial_sample_diagnostics,
        "overlays_exported": overlays_saved,
        "overlays_dir": export_overlays_dir if overlays_saved > 0 else None,
        "steps": int(steps),
        "training_performed": training_performed,
        "evaluation_mode": "overfit" if training_performed else "inference_only",
        "initial_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(losses[-1], 4) if losses else 0.0,
        "action_type_acc_pct": round(action_acc, 2),
        "interaction_action_accuracy": {
            "samples": interaction_count,
            "correct": interaction_correct,
            "predicted_wait": interaction_waits,
            "accuracy_pct": round(100.0 * interaction_correct / interaction_count, 2) if interaction_count else None,
        },
        "macro_action_recall_pct": round(macro_recall, 2),
        "macro_action_recall_10_pct": round(macro_recall_10, 2),
        "spatial_error_summary": spatial_error_summary,
        "per_primitive_recall": per_primitive_recall,
        "confusion_matrix": {gt: dict(sorted(preds.items())) for gt, preds in sorted(confusion_counts.items())},
        "payload_metrics": payload_metrics,
        "sharp_bbox_acc_pct": round(sharp_acc, 2),
        "subpixel_bbox_acc_pct": round(sub_acc, 2),
        "overall_sharp_bbox_acc_pct": round(overall_sharp_acc, 2),
        "overall_subpixel_bbox_acc_pct": round(overall_sub_acc, 2),
        "elapsed_s": round(elapsed_s, 2),
        "gate3_passed": gate3_passed,
    }

    if save_model_path:
        saved_path = Path(save_model_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "model_backend": model_backend,
            "dry_run": use_dry,
            "checkpoint_loaded": checkpoint_loaded,
            "subpixel_offset_weights_loaded": bool(getattr(model, "subpixel_offset_weights_loaded", False)),
            "seed": int(seed) if seed is not None else None,
            "steps": int(steps),
            "metric_scope": report["metric_scope"],
            "training_episode_ids": report["training_episode_ids"],
        }, saved_path)
        report["saved_model_path"] = str(saved_path)

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Gate 3: Trajectory Overfit Verification")
    parser.add_argument(
        "--dataset-paths",
        nargs="+",
        default=[
            "runs/recordings/demo_10",
            "runs/recordings/demo_11",
            "runs/recordings/demo_12",
            "runs/recordings/demo_13",
            "runs/recordings/demo_14",
            "runs/recordings/demo_15",
            "runs/recordings/demo_16",
            "runs/recordings/demo_17",
            "runs/recordings/demo_18",
            "runs/recordings/demo_19",
        ],
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint for CUDA Gate 3")
    parser.add_argument("--model-backend", type=str, default="custom", choices=["custom", "gui_actor_3b"])
    parser.add_argument("--dry-run", action="store_true", help="Run CPU dry-run verification using mock backbone")
    parser.add_argument("--steps", type=int, default=80, help="Optimizer steps; zero runs inference-only and cannot pass Gate 3")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument(
        "--all-samples", action="store_true",
        help="Evaluate every action step in chronological episode order (inference-only; preserves rolling context)",
    )
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--no-class-balanced", action="store_true", help="Disable stratified/class-weighted action loss")
    parser.add_argument("--no-action-suffix", action="store_true", help="No-op compatibility flag (action suffixes are now disabled by default)")
    parser.add_argument("--include-action-suffix", action="store_true", help="Debug only: append [type: ...]/[hotkey: ...] prompt suffixes (disqualifies held-out validation)")
    parser.add_argument("--eval-prior-context", choices=["recorded", "motor", "missing"], default=None,
                        help="Defaults to 'motor' for full-sequence gui_actor_3b checkpoint evals and 'recorded' otherwise.")
    parser.add_argument("--max-pixels", type=int, default=None,
                        help="GUI-Actor pixel budget. Defaults to the checkpoint's recorded training budget when available.")
    parser.add_argument("--min-dpi-scale", type=float, default=None)
    parser.add_argument("--export-overlays-dir", type=str, default=None, help="Optional directory to export annotated PNG overlays")
    parser.add_argument("--export-overlays-count", type=int, default=15, help="Maximum overlay PNGs to export (default: 15)")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic CPU/CUDA diagnostic seed")
    parser.add_argument("--save-model", type=str, default=None, help="Optional path to save post-diagnostic weights and provenance")
    parser.add_argument("--output", type=str, default="benchmarks/results/phase3_gate3_overfit.json")
    args = parser.parse_args()

    res = run_phase3_overfit_check(
        args.dataset_paths,
        checkpoint_path=args.checkpoint,
        model_backend=args.model_backend,
        dry_run=args.dry_run,
        steps=args.steps,
        lr=args.lr,
        max_samples=args.max_samples,
        min_dpi_scale=args.min_dpi_scale,
        class_balanced=not args.no_class_balanced,
        micro_batch_size=args.micro_batch_size,
        output_path=args.output,
        export_overlays_dir=args.export_overlays_dir,
        export_overlays_count=args.export_overlays_count,
        seed=args.seed,
        save_model_path=args.save_model,
        include_action_suffix=bool(args.include_action_suffix),
        all_samples=args.all_samples,
        eval_prior_context=args.eval_prior_context,
        max_pixels=args.max_pixels,
    )
    status = "PASS" if res["gate3_passed"] else "FAIL"
    loss_str = (
        f"loss={res['initial_loss']:.2f}->{res['final_loss']:.2f}"
        if res.get("training_performed")
        else "loss=eval-only (steps=0)"
    )
    print(
        f"PHASE3-GATE3-OVERFIT: {status} | action_acc={res['action_type_acc_pct']:.2f}% "
        f"(macro={res['macro_action_recall_pct']:.2f}%) | "
        f"sharp_bbox={res['sharp_bbox_acc_pct']:.2f}% | subpixel_bbox={res['subpixel_bbox_acc_pct']:.2f}% | "
        f"{loss_str}"
    )
    for name, info in res.get("per_primitive_recall", {}).items():
        print(f"  - {name:12s}: {info['correct']}/{info['total']} ({info['recall_pct']:.1f}%)")
    pm = res.get("payload_metrics") or {}
    if any(pm.get(k) is not None for k in ("scroll_delta_l1", "drag_waypoint_l1", "hid_acc_pct")):
        print(
            f"  Payloads -> scroll_l1={pm.get('scroll_delta_l1')} (n={pm.get('scroll_eval_samples')}), "
            f"drag_wp_l1={pm.get('drag_waypoint_l1')} / ep_l1={pm.get('drag_endpoint_l1')} (n={pm.get('drag_eval_samples')}), "
            f"hid_acc={pm.get('hid_acc_pct')}% / mod_acc={pm.get('modifier_acc_pct')}% (n={pm.get('key_eval_samples')})"
        )


if __name__ == "__main__":
    main()
