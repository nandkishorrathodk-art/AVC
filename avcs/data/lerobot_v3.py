"""High-throughput PyTorch DataLoader and Dataset for UI Grounding."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

MAX_QUERY_BYTES = 128

_RECORDING_STOP_SUFFIX = re.compile(
    r"(?:^|[.,;!]\s+)(?:then\s+)?press\s+ctrl\s*\+\s*(?:alt\s*\+\s*x|shift\s*\+\s*f12)[.!]?\s*$",
    re.IGNORECASE,
)


def recorded_task_goal(instruction: str) -> str:
    """Remove a trailing recorder stop instruction from a model prompt."""
    return _RECORDING_STOP_SUFFIX.sub("", instruction.strip()).strip()


def encode_queries(queries: Sequence[str], max_length: int = MAX_QUERY_BYTES) -> torch.Tensor:
    tensors = []
    for q in queries:
        b = (q or "").encode("utf-8")[:max_length]
        arr = np.frombuffer(b, dtype=np.uint8)
        padded = np.zeros(max_length, dtype=np.uint8)
        padded[: len(arr)] = arr
        tensors.append(torch.from_numpy(padded).long())
    return torch.stack(tensors, dim=0)


class GroundingSample(dict):
    """Dictionary representing a single grounding sample, supporting 6-tuple unpacking:
    
    (image_tensor, query_str, centroid_norm, bbox_norm, label, is_negative) = sample
    """

    def __iter__(self) -> Iterator[Any]:
        yield self["image"]
        yield self["query_str"]
        yield self["target_centroid"]
        yield self["target_bbox"]
        yield self["label"]
        yield self["is_negative"]

    @property
    def image(self) -> torch.Tensor:
        return self["image"]

    @property
    def query_str(self) -> str:
        return self["query_str"]

    @property
    def target_centroid(self) -> torch.Tensor:
        return self["target_centroid"]

    @property
    def target_bbox(self) -> torch.Tensor:
        return self["target_bbox"]

    @property
    def label(self) -> torch.Tensor:
        return self["label"]

    @property
    def is_negative(self) -> bool:
        return bool(self["is_negative"])

    def __getitem__(self, key: str) -> Any:
        if key == "target_heatmap" and "target_heatmap" not in self:
            c = self["target_centroid"]
            cx, cy = float(c[0]), float(c[1])
            has_t = bool(self["has_target"].item() > 0.5)
            hm_h, hm_w = self.get("_heatmap_size", (64, 64))
            if not has_t:
                self["target_heatmap"] = torch.zeros((hm_h, hm_w), dtype=torch.float32)
            else:
                yy, xx = torch.meshgrid(
                    (torch.arange(hm_h, dtype=torch.float32) + 0.5) / hm_h,
                    (torch.arange(hm_w, dtype=torch.float32) + 0.5) / hm_w,
                    indexing="ij",
                )
                dist = (xx - cx).square() * (hm_w**2) + (yy - cy).square() * (hm_h**2)
                raw_heat = torch.exp(-dist / (2.0 * 1.5**2))
                self["target_heatmap"] = raw_heat / raw_heat.sum().clamp_min(1e-7)
        return super().__getitem__(key)

    @property
    def target_heatmap(self) -> torch.Tensor:
        return self["target_heatmap"]


class UIGroundingDataset(Dataset):
    """High-throughput PyTorch Dataset for UI Visual Grounding & Affordance detection.
    
    Features:
    - Preloaded in-memory image frame cache (270 frames is ~53 MB in RAM).
    - Pre-encoded query tokens and target geometries.
    - Deferred / SIMD vectorized batch Gaussian heatmap generation in collate_fn.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path] = "datasets/ui_grounding/manifest.json",
        data_dir: Optional[Union[str, Path]] = None,
        split: Optional[str] = None,
        image_size: Tuple[int, int] = (256, 256),
        heatmap_size: Tuple[int, int] = (64, 64),
        heatmap_sigma: float = 1.5,
        expand_element_queries: bool = False,
        include_negative_queries: bool = False,
        preload_frames: bool = True,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.data_dir = Path(data_dir) if data_dir else self.manifest_path.parent
        self.split = split
        self.image_size = image_size
        self.heatmap_size = heatmap_size
        self.heatmap_sigma = heatmap_sigma
        self.expand_element_queries = expand_element_queries
        self.include_negative_queries = include_negative_queries
        self.preload_frames = preload_frames

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest_data = json.load(f)

        raw_frames = self.manifest_data.get("frames", [])
        if self.split:
            raw_frames = [fr for fr in raw_frames if fr.get("split") == self.split]
        self.frames = raw_frames

        # In-memory image frame cache: file_path -> torch.Tensor [3, H, W] float32 in [0, 1]
        self._frame_cache: Dict[str, torch.Tensor] = {}
        if self.preload_frames:
            for fr in self.frames:
                img_rel = fr["file_path"]
                if img_rel not in self._frame_cache:
                    self._frame_cache[img_rel] = self._load_image_tensor(img_rel)

        # Build indexed sample records with pre-parsed tensors
        self._sample_records: List[GroundingSample] = []
        for fr in self.frames:
            is_neg = fr.get("is_negative", False)
            pts = fr.get("interactive_points", [])
            neg_queries = fr.get("negative_queries", ["blank desktop", "search bar"])
            img_rel = fr["file_path"]
            img_t = self._frame_cache.get(img_rel) if self.preload_frames else None

            if is_neg or not pts:
                # Negative sample
                if self.include_negative_queries and neg_queries:
                    for nq in neg_queries:
                        self._sample_records.append(self._create_grounding_sample(fr, None, nq, True, img_rel, img_t))
                else:
                    q = neg_queries[0] if neg_queries else "blank background"
                    self._sample_records.append(self._create_grounding_sample(fr, None, q, True, img_rel, img_t))
            else:
                if self.expand_element_queries:
                    # Every interactive point is an independent query sample
                    for pt in pts:
                        q = pt.get("target_query", f"click {pt.get('element_kind', 'button')}")
                        self._sample_records.append(self._create_grounding_sample(fr, pt, q, False, img_rel, img_t))
                    if self.include_negative_queries and neg_queries:
                        for nq in neg_queries:
                            self._sample_records.append(self._create_grounding_sample(fr, None, nq, True, img_rel, img_t))
                else:
                    # Canonical frame sample using primary element
                    pt = pts[0]
                    q = pt.get("target_query", f"click {pt.get('element_kind', 'button')}")
                    self._sample_records.append(self._create_grounding_sample(fr, pt, q, False, img_rel, img_t))

    def _load_image_tensor(self, img_rel: str) -> torch.Tensor:
        """Reads and normalizes single frame to [3, H, W] float32 in [0, 1]."""
        img_full = self.data_dir / img_rel
        with Image.open(img_full) as pil_img:
            if pil_img.size != self.image_size:
                pil_img = pil_img.resize(self.image_size, Image.BILINEAR)
            img_arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        # CHW uint8 -> float32 [0.0, 1.0]
        return torch.from_numpy(np.ascontiguousarray(img_arr.transpose(2, 0, 1))).float().div_(255.0)

    def _create_grounding_sample(
        self,
        fr: Dict[str, Any],
        pt: Optional[Dict[str, Any]],
        query_str: str,
        is_neg: bool,
        img_rel: str,
        img_tensor: Optional[torch.Tensor],
    ) -> GroundingSample:
        """Pre-computes coordinate tensors and query tokens at init time."""
        if is_neg or pt is None:
            centroid_norm = torch.tensor([-1.0, -1.0], dtype=torch.float32)
            bbox_norm = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
            label = torch.tensor(0, dtype=torch.long)
            has_target = torch.tensor(0.0, dtype=torch.float32)
        else:
            cx = float(pt.get("x", 0.5))
            cy = float(pt.get("y", 0.5))
            centroid_norm = torch.tensor([cx, cy], dtype=torch.float32)

            bb = pt.get("bbox", [cx - 0.05, cy - 0.05, cx + 0.05, cy + 0.05])
            bbox_norm = torch.tensor(bb, dtype=torch.float32)

            act = pt.get("action_type", "clickable")
            label_val = 2 if act == "typeable" else 1
            label = torch.tensor(label_val, dtype=torch.long)
            has_target = torch.tensor(1.0, dtype=torch.float32)

        try:
            query_tokens = encode_queries([query_str or "action"])[0]
        except Exception:
            query_tokens = torch.zeros(MAX_QUERY_BYTES, dtype=torch.long)

        data: Dict[str, Any] = {
            "_img_rel": img_rel,
            "_heatmap_size": self.heatmap_size,
            "query_str": query_str,
            "target_centroid": centroid_norm,
            "target_bbox": bbox_norm,
            "label": label,
            "is_negative": is_neg,
            "has_target": has_target,
            "query_tokens": query_tokens,
            "frame_id": fr.get("frame_id", ""),
            "category": fr.get("category", ""),
        }
        if img_tensor is not None:
            data["image"] = img_tensor

        return GroundingSample(data)

    def __len__(self) -> int:
        return len(self._sample_records)

    def __getitem__(self, idx: int) -> GroundingSample:
        sample = self._sample_records[idx]
        if "image" not in sample:
            img_rel = sample["_img_rel"]
            if self.preload_frames and img_rel in self._frame_cache:
                sample["image"] = self._frame_cache[img_rel]
            else:
                img_t = self._load_image_tensor(img_rel)
                if self.preload_frames:
                    self._frame_cache[img_rel] = img_t
                sample["image"] = img_t
        return sample


# Module-level coordinate meshgrid cache for SIMD batch collation
_GRID_CACHE: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_coordinate_grid(hm_h: int, hm_w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Retrieves or caches 1xHmXWm coordinate grids."""
    key = (hm_h, hm_w)
    if key not in _GRID_CACHE:
        yy, xx = torch.meshgrid(
            (torch.arange(hm_h, dtype=torch.float32) + 0.5) / hm_h,
            (torch.arange(hm_w, dtype=torch.float32) + 0.5) / hm_w,
            indexing="ij",
        )
        _GRID_CACHE[key] = (xx.unsqueeze(0), yy.unsqueeze(0))
    return _GRID_CACHE[key]


def ui_grounding_collate_fn(
    batch: List[GroundingSample],
    heatmap_size: Tuple[int, int] = (64, 64),
    sigma_cells: float = 1.5,
) -> Dict[str, Any]:
    """Vectorized SIMD batch collation for high-throughput CPU training."""
    B = len(batch)
    image_tensor = torch.stack([item["image"] for item in batch], dim=0)
    query_strs = [item["query_str"] for item in batch]
    target_centroid = torch.stack([item["target_centroid"] for item in batch], dim=0)
    target_bbox = torch.stack([item["target_bbox"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    is_negatives = torch.tensor([item["is_negative"] for item in batch], dtype=torch.bool)
    has_target = torch.stack([item["has_target"] for item in batch], dim=0)
    query_tokens = torch.stack([item["query_tokens"] for item in batch], dim=0)

    # SIMD Vectorized batch Gaussian heatmap generation
    Hm, Wm = heatmap_size
    grid_x, grid_y = _get_coordinate_grid(Hm, Wm)

    px = target_centroid[:, 0].view(B, 1, 1)
    py = target_centroid[:, 1].view(B, 1, 1)
    inv_2_sigma_sq = 1.0 / (2.0 * sigma_cells**2)

    dx = (grid_x - px).mul(float(Wm))
    dy = (grid_y - py).mul(float(Hm))
    dx.square_()
    dy.square_()
    dx.add_(dy).mul_(-inv_2_sigma_sq)
    target_heatmap = dx.exp_()
    sums = target_heatmap.sum(dim=(-2, -1), keepdim=True).clamp_min_(1e-7)
    target_heatmap.div_(sums).mul_(has_target.view(B, 1, 1))

    return {
        "image": image_tensor,
        "query_str": query_strs,
        "target_centroid": target_centroid,
        "target_bbox": target_bbox,
        "label": labels,
        "is_negative": is_negatives,
        "has_target": has_target,
        "query_tokens": query_tokens,
        "target_heatmap": target_heatmap,
    }


def make_ui_grounding_dataloader(
    dataset: UIGroundingDataset,
    batch_size: int = 16,
    shuffle: bool = True,
    heatmap_size: Tuple[int, int] = (64, 64),
    sigma_cells: float = 1.5,
) -> DataLoader:
    """Instantiates a tuned CPU DataLoader with zero-copy vectorized collation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda b: ui_grounding_collate_fn(b, heatmap_size, sigma_cells),
    )


# Backward-compatibility aliases
FastUIGroundingDataset = UIGroundingDataset
fast_ui_grounding_collate_fn = ui_grounding_collate_fn
make_fast_ui_grounding_dataloader = make_ui_grounding_dataloader


# ============================================================================
# Phase 2: LeRobot v3.0 Pure-RGB Canonical Schemas, Cleaner & QA Doctor
# ============================================================================

@dataclass
class LeRobotV3TrajectoryEpisode:
    """Canonical Parquet episode schema for pure-RGB VLA desktop control.

    Stores dense multi-modal steps with zero-B-frame synchronization
    and strict pre-action frame binding timestamps.
    """
    episode_id: str
    step_index: int
    video_frame_index: int
    frame_present_ns: int
    action_event_ns: int
    screen_width: int
    screen_height: int
    dpi_scale: float = 1.0
    os_platform: str = "windows"
    task_instruction: str = ""
    subgoal_instruction: Optional[str] = None
    cursor_pre_xy: Tuple[float, float] = (0.5, 0.5)
    action_kind: int = 0  # 0:left_click, 1:right_click, 2:double_click, 3:move, 4:drag, 5:scroll, 6:hotkey, 7:type, 8:wait, 9:stop
    target_xy: Tuple[float, float] = (0.5, 0.5)
    drag_trajectory_xy: List[Tuple[float, float]] = field(default_factory=list)
    scroll_delta: Tuple[float, float] = (0.0, 0.0)
    hotkey_ids: List[int] = field(default_factory=list)
    typed_text: str = ""
    pixel_diff_ratio: float = 0.0
    image_bytes: bytes = b""
    image_tensor: Optional[torch.Tensor] = None
    is_recovery_step: bool = False
    task_success: bool = True
    frame_verified_ns: int = 0

    @property
    def effective_verified_ns(self) -> int:
        return max(self.frame_present_ns, self.frame_verified_ns) if self.frame_verified_ns > 0 else self.frame_present_ns

    @property
    def latency_ns(self) -> int:
        return max(0, self.action_event_ns - self.effective_verified_ns)

    @property
    def latency_ms(self) -> float:
        return self.latency_ns / 1_000_000.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "video_frame_index": self.video_frame_index,
            "frame_present_ns": self.frame_present_ns,
            "frame_verified_ns": self.frame_verified_ns,
            "action_event_ns": self.action_event_ns,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "dpi_scale": self.dpi_scale,
            "os_platform": self.os_platform,
            "task_instruction": self.task_instruction,
            "subgoal_instruction": self.subgoal_instruction,
            "cursor_pre_xy": list(self.cursor_pre_xy),
            "action_kind": self.action_kind,
            "target_xy": list(self.target_xy),
            "drag_trajectory_xy": [list(pt) for pt in self.drag_trajectory_xy],
            "scroll_delta": list(self.scroll_delta),
            "hotkey_ids": list(self.hotkey_ids),
            "typed_text": self.typed_text,
            "pixel_diff_ratio": self.pixel_diff_ratio,
            "image_bytes": self.image_bytes,
            "is_recovery_step": self.is_recovery_step,
            "task_success": self.task_success,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LeRobotV3TrajectoryEpisode:
        return cls(
            episode_id=str(data.get("episode_id", "")),
            step_index=int(data.get("step_index", 0)),
            video_frame_index=int(data.get("video_frame_index", 0)),
            frame_present_ns=int(data.get("frame_present_ns", 0)),
            frame_verified_ns=int(data.get("frame_verified_ns") or 0),
            action_event_ns=int(data.get("action_event_ns", 0)),
            screen_width=int(data.get("screen_width", 1280)),
            screen_height=int(data.get("screen_height", 800)),
            dpi_scale=float(data.get("dpi_scale", 1.0)),
            os_platform=str(data.get("os_platform", "windows")),
            task_instruction=str(data.get("task_instruction", "")),
            subgoal_instruction=data.get("subgoal_instruction"),
            cursor_pre_xy=tuple(data.get("cursor_pre_xy", (0.5, 0.5))),
            action_kind=int(data.get("action_kind", 0)),
            target_xy=tuple(data.get("target_xy", (0.5, 0.5))),
            drag_trajectory_xy=[tuple(pt) for pt in data.get("drag_trajectory_xy", [])],
            scroll_delta=tuple(data.get("scroll_delta", (0.0, 0.0))),
            hotkey_ids=list(data.get("hotkey_ids", [])),
            typed_text=str(data.get("typed_text", "")),
            pixel_diff_ratio=float(data.get("pixel_diff_ratio", 0.0)),
            image_bytes=bytes(data.get("image_bytes", b"")),
            is_recovery_step=bool(data.get("is_recovery_step", False)),
            task_success=bool(data.get("task_success", True)),
        )


class TrajectoryCleaner:
    """Curation engine for desktop demonstrations: idle collapse, jitter smoothing, typing coalescing, misclick quarantine."""

    @staticmethod
    def collapse_idle_frames(
        steps: List[LeRobotV3TrajectoryEpisode],
        min_pixel_diff: float = 0.005,
        max_idle_wait_steps: int = 3,
    ) -> List[LeRobotV3TrajectoryEpisode]:
        """Drops consecutive idle wait frames where screen did not change (L1 delta < min_pixel_diff)."""
        if not steps:
            return []
        cleaned: List[LeRobotV3TrajectoryEpisode] = []
        idle_wait_count = 0
        for step in steps:
            # Action kind 8 is WAIT
            if step.action_kind == 8 and step.pixel_diff_ratio < min_pixel_diff:
                idle_wait_count += 1
                if idle_wait_count <= max_idle_wait_steps:
                    cleaned.append(step)
            else:
                idle_wait_count = 0
                cleaned.append(step)
        return cleaned

    @staticmethod
    def smooth_jitter(
        steps: List[LeRobotV3TrajectoryEpisode],
        min_distance_px: float = 4.0,
        screen_w: int = 1920,
        screen_h: int = 1080,
    ) -> List[LeRobotV3TrajectoryEpisode]:
        """Filters out sub-4px mouse micro-jitter movements unless followed by click or drag."""
        if not steps:
            return []
        cleaned: List[LeRobotV3TrajectoryEpisode] = []
        min_dist_px_sq = float(min_distance_px) ** 2
        for i, step in enumerate(steps):
            if step.action_kind == 3:  # MOVE
                next_is_click = (i + 1 < len(steps)) and steps[i + 1].action_kind in (0, 1, 2, 4, 5)
                if not next_is_click:
                    eff_w = max(1, int(getattr(step, "screen_width", 0) or screen_w))
                    eff_h = max(1, int(getattr(step, "screen_height", 0) or screen_h))
                    dx_px = (step.target_xy[0] - step.cursor_pre_xy[0]) * eff_w
                    dy_px = (step.target_xy[1] - step.cursor_pre_xy[1]) * eff_h
                    if (dx_px * dx_px + dy_px * dy_px) < min_dist_px_sq:
                        continue
            cleaned.append(step)
        return cleaned

    @staticmethod
    def coalesce_typing(
        steps: List[LeRobotV3TrajectoryEpisode],
        max_keystroke_gap_ns: int = 300_000_000,  # 300ms
    ) -> List[LeRobotV3TrajectoryEpisode]:
        """Coalesces rapid consecutive single-character keystrokes into unified typed_text actions."""
        if not steps:
            return []
        cleaned: List[LeRobotV3TrajectoryEpisode] = []
        last_burst_key_ns: Optional[int] = None
        for step in steps:
            if (
                step.action_kind == 7
                and cleaned
                and cleaned[-1].action_kind == 7
                and step.episode_id == cleaned[-1].episode_id
            ):  # TYPE
                prev = cleaned[-1]
                ref_ns = last_burst_key_ns if last_burst_key_ns is not None else prev.action_event_ns
                time_delta = step.action_event_ns - ref_ns
                if 0 <= time_delta <= max_keystroke_gap_ns:
                    merged_text = prev.typed_text + step.typed_text
                    last_burst_key_ns = step.action_event_ns
                    cleaned[-1] = LeRobotV3TrajectoryEpisode(
                        episode_id=prev.episode_id,
                        step_index=prev.step_index,
                        video_frame_index=prev.video_frame_index,
                        frame_present_ns=prev.frame_present_ns,
                        # Preserve burst onset so pre-action frame sync stays aligned to when typing began
                        action_event_ns=prev.action_event_ns,
                        screen_width=prev.screen_width,
                        screen_height=prev.screen_height,
                        dpi_scale=prev.dpi_scale,
                        os_platform=prev.os_platform,
                        task_instruction=prev.task_instruction,
                        subgoal_instruction=prev.subgoal_instruction,
                        cursor_pre_xy=prev.cursor_pre_xy,
                        action_kind=7,
                        target_xy=prev.target_xy,
                        drag_trajectory_xy=prev.drag_trajectory_xy,
                        scroll_delta=prev.scroll_delta,
                        hotkey_ids=prev.hotkey_ids,
                        typed_text=merged_text,
                        pixel_diff_ratio=max(prev.pixel_diff_ratio, step.pixel_diff_ratio),
                        image_bytes=prev.image_bytes,
                        image_tensor=prev.image_tensor,
                        is_recovery_step=bool(prev.is_recovery_step or step.is_recovery_step),
                        task_success=bool(prev.task_success and step.task_success),
                        frame_verified_ns=prev.frame_verified_ns,
                    )
                    continue
            last_burst_key_ns = step.action_event_ns if step.action_kind == 7 else None
            cleaned.append(step)
        return cleaned

    @staticmethod
    def quarantine_misclicks(
        steps: List[LeRobotV3TrajectoryEpisode],
        undo_window_ns: int = 1_500_000_000,  # 1.5s
        retain_recovery_fraction: float = 0.0,
    ) -> Tuple[List[LeRobotV3TrajectoryEpisode], int]:
        """Quarantines pointer actions followed by an explicit undo within 1.5s.

        Optionally retains a bounded fraction (e.g. 0.12) of clean undo-recovery pairs
        tagged with `is_recovery_step=True` per Roadmap Stage 3 recovery preservation.
        """
        if not steps:
            return [], 0
        pairs: List[Tuple[int, int]] = []
        for i, step in enumerate(steps):
            # Escape routinely closes a deliberately opened context menu. A
            # numeric key alone also lacks the modifier needed to identify undo.
            label = step.typed_text.strip().lower()
            is_undo = step.action_kind == 6 and (
                label in ("ctrl+z", "cmd+z", "undo")
                or (step.is_recovery_step and label in ("esc", "escape"))
            )
            if is_undo and i > 0:
                for j in range(i - 1, -1, -1):
                    prior = steps[j]
                    if prior.episode_id != step.episode_id or prior.action_kind not in (0, 1, 2, 3, 4, 8):
                        break
                    if step.action_event_ns - prior.action_event_ns <= undo_window_ns:
                        if prior.action_kind in (0, 1, 2, 4):
                            pairs.append((j, i))
                            break
                    else:
                        break

        retain_count = int(round(len(pairs) * max(0.0, min(1.0, retain_recovery_fraction))))
        retained_indices = set()
        quarantine_indices = set()
        for pair_idx, (j, i) in enumerate(pairs):
            if pair_idx < retain_count:
                retained_indices.update((j, i))
            else:
                quarantine_indices.update((j, i))

        cleaned: List[LeRobotV3TrajectoryEpisode] = []
        for idx, step in enumerate(steps):
            if idx in quarantine_indices:
                continue
            if idx in retained_indices:
                step.is_recovery_step = True
            cleaned.append(step)
        return cleaned, len(quarantine_indices)

    @staticmethod
    def coalesce_scrolling(
        steps: List[LeRobotV3TrajectoryEpisode],
        max_scroll_gap_ns: int = 250_000_000,  # 250ms
    ) -> List[LeRobotV3TrajectoryEpisode]:
        """Aggregates rapid consecutive scroll bursts (within 250ms) into single deltas."""
        if not steps:
            return []
        cleaned: List[LeRobotV3TrajectoryEpisode] = []
        last_burst_scroll_ns: Optional[int] = None
        for step in steps:
            if (
                step.action_kind == 5
                and cleaned
                and cleaned[-1].action_kind == 5
                and step.episode_id == cleaned[-1].episode_id
            ):
                prev = cleaned[-1]
                same_dir = (
                    (prev.scroll_delta[0] * step.scroll_delta[0] >= 0)
                    and (prev.scroll_delta[1] * step.scroll_delta[1] >= 0)
                )
                ref_ns = last_burst_scroll_ns if last_burst_scroll_ns is not None else prev.action_event_ns
                time_delta = step.action_event_ns - ref_ns
                if same_dir and 0 <= time_delta <= max_scroll_gap_ns:
                    dx = prev.scroll_delta[0] + step.scroll_delta[0]
                    dy = prev.scroll_delta[1] + step.scroll_delta[1]
                    last_burst_scroll_ns = step.action_event_ns
                    cleaned[-1] = LeRobotV3TrajectoryEpisode(
                        episode_id=prev.episode_id,
                        step_index=prev.step_index,
                        video_frame_index=prev.video_frame_index,
                        frame_present_ns=prev.frame_present_ns,
                        # Preserve burst onset so pre-action frame sync matches scroll initiation
                        action_event_ns=prev.action_event_ns,
                        screen_width=prev.screen_width,
                        screen_height=prev.screen_height,
                        dpi_scale=prev.dpi_scale,
                        os_platform=prev.os_platform,
                        task_instruction=prev.task_instruction,
                        subgoal_instruction=prev.subgoal_instruction,
                        cursor_pre_xy=prev.cursor_pre_xy,
                        action_kind=5,
                        target_xy=prev.target_xy,
                        drag_trajectory_xy=prev.drag_trajectory_xy,
                        scroll_delta=(dx, dy),
                        hotkey_ids=prev.hotkey_ids,
                        typed_text=prev.typed_text,
                        pixel_diff_ratio=max(prev.pixel_diff_ratio, step.pixel_diff_ratio),
                        image_bytes=prev.image_bytes,
                        image_tensor=prev.image_tensor,
                        is_recovery_step=prev.is_recovery_step or step.is_recovery_step,
                        task_success=prev.task_success and step.task_success,
                        frame_verified_ns=prev.frame_verified_ns,
                    )
                    continue
            last_burst_scroll_ns = step.action_event_ns if step.action_kind == 5 else None
            cleaned.append(step)
        return cleaned

    @staticmethod
    def quarantine_dead_clicks(
        steps: List[LeRobotV3TrajectoryEpisode],
        min_pixel_diff: float = 1e-4,
    ) -> Tuple[List[LeRobotV3TrajectoryEpisode], int]:
        """Drops non-recovery clicks whose post-action frame shows zero visual change."""
        cleaned: List[LeRobotV3TrajectoryEpisode] = []
        dropped = 0
        for step in steps:
            if step.action_kind in (0, 1, 2) and not step.is_recovery_step and step.pixel_diff_ratio <= min_pixel_diff:
                dropped += 1
                continue
            cleaned.append(step)
        return cleaned, dropped

    @staticmethod
    def redact_pii_regions(
        steps: List[LeRobotV3TrajectoryEpisode],
        redact_boxes_norm: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> List[LeRobotV3TrajectoryEpisode]:
        """Blacks out normalized credential/PII bounding boxes in RGB image_bytes before archival."""
        if not steps or not redact_boxes_norm:
            return steps
        import io
        from PIL import ImageDraw

        for step in steps:
            if not step.image_bytes:
                continue
            with Image.open(io.BytesIO(step.image_bytes)) as pil_img:
                rgb = pil_img.convert("RGB")
                w, h = rgb.size
                draw = ImageDraw.Draw(rgb)
                for bx1, by1, bx2, by2 in redact_boxes_norm:
                    x1 = max(0, min(w, int(round(min(bx1, bx2) * w))))
                    y1 = max(0, min(h, int(round(min(by1, by2) * h))))
                    x2 = max(0, min(w, int(round(max(bx1, bx2) * w))))
                    y2 = max(0, min(h, int(round(max(by1, by2) * h))))
                    if x2 > x1 and y2 > y1:
                        draw.rectangle([(x1, y1), (x2, y2)], fill=(0, 0, 0))
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=90)
                step.image_bytes = buf.getvalue()
        return steps

    @staticmethod
    def segment_episodes(
        steps: List[LeRobotV3TrajectoryEpisode],
        idle_split_ns: int = 5_000_000_000,
    ) -> List[List[LeRobotV3TrajectoryEpisode]]:
        """Segments continuous streams into atomic episodes on STOP (9) or >5s pause gaps."""
        if not steps:
            return []
        segments: List[List[LeRobotV3TrajectoryEpisode]] = []
        cur: List[LeRobotV3TrajectoryEpisode] = []
        for step in steps:
            if cur and (step.action_event_ns - cur[-1].action_event_ns) > idle_split_ns:
                for idx, s in enumerate(cur):
                    s.step_index = idx
                segments.append(cur)
                cur = []
            cur.append(step)
            if step.action_kind == 9:
                for idx, s in enumerate(cur):
                    s.step_index = idx
                segments.append(cur)
                cur = []
        if cur:
            for idx, s in enumerate(cur):
                s.step_index = idx
            segments.append(cur)

        # Guardrail (D-011): disambiguate duplicate episode_ids across split segments so
        # downstream shard writers/loaders never collide on the same .mp4 filename or episode key.
        from collections import Counter

        base_counts = Counter(seg[0].episode_id for seg in segments if seg)
        seen_counts: Dict[str, int] = {}
        for seg in segments:
            if not seg:
                continue
            orig_id = seg[0].episode_id
            if base_counts[orig_id] > 1:
                seen_counts[orig_id] = seen_counts.get(orig_id, 0) + 1
                new_id = f"{orig_id}__seg{seen_counts[orig_id]:02d}"
                for s in seg:
                    s.episode_id = new_id
        return segments

    @classmethod
    def clean_trajectory(
        cls,
        steps: List[LeRobotV3TrajectoryEpisode],
        retain_recovery_fraction: float = 0.0,
    ) -> List[LeRobotV3TrajectoryEpisode]:
        """Runs full curation pipeline on an episode trajectory."""
        s1 = cls.collapse_idle_frames(steps)
        s2 = cls.smooth_jitter(s1)
        s3 = cls.coalesce_typing(s2)
        s4 = cls.coalesce_scrolling(s3)
        s5, _ = cls.quarantine_misclicks(s4, retain_recovery_fraction=retain_recovery_fraction)
        for i, step in enumerate(s5):
            step.step_index = i
        return s5


class QADoctor:
    """Automated Quality Assurance Doctor for LeRobot v3.0 pure-RGB episodes.

    Enforces strict 2ms pre-action causality (`frame_present_ns <= action_event_ns - 2ms`),
    60 Hz calibrated observation freshness (<=25ms P95 via `last_verified_ns`),
    monotonic clocks, coordinate validity, and LeRobot v3.0 bug patches (#3513, #3080).
    """

    @staticmethod
    def _nearest_rank_p95(values_ns: Sequence[int]) -> float:
        """Return conservative nearest-rank P95 in milliseconds.

        For short episodes this intentionally selects the maximum: interpolation
        or floor-indexing can hide a slow tail in a small sample.
        """
        if not values_ns:
            return 0.0
        ordered = sorted(int(value) for value in values_ns)
        rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), 1-based
        return ordered[rank - 1] / 1_000_000.0

    @staticmethod
    def _step_sync_pair_ns(step: LeRobotV3TrajectoryEpisode, min_margin_ns: int = 2_000_000) -> Tuple[int, int]:
        """Returns (freshness_staleness_ns, raw_frame_age_ns) for one step."""
        frame_age_ns = max(0, int(step.action_event_ns) - int(step.frame_present_ns))
        deadline_ns = int(step.action_event_ns) - int(min_margin_ns)
        raw_verified_ns = step.effective_verified_ns
        clamped_verified_ns = min(raw_verified_ns, deadline_ns) if int(step.frame_present_ns) <= deadline_ns else int(step.frame_present_ns)
        staleness_ns = max(0, int(step.action_event_ns) - clamped_verified_ns)
        return staleness_ns, frame_age_ns

    @staticmethod
    def validate_episode(
        steps: List[LeRobotV3TrajectoryEpisode],
        *,
        sync_target_ms: float = 25.0,
        max_p95_sync_error_ms: Optional[float] = 25.0,
    ) -> Dict[str, Any]:
        """Audits an episode against the Phase 2 contract."""
        eff_budget = float(max_p95_sync_error_ms if max_p95_sync_error_ms is not None else sync_target_ms)
        issues: List[str] = []
        if not steps:
            return {
                "valid": False,
                "issues": ["Empty episode"],
                "p95_sync_error_ms": 0.0,
                "all_p95_sync_ms": 0.0,
                "non_wait_p95_sync_error_ms": 0.0,
                "frame_age_p95_ms": 0.0,
                "sync_target_ms": eff_budget,
                "sync_within_target": False,
                "sync_within_25ms": False,
                "sync_within_5ms": False,
            }

        sync_errors_ns: List[int] = []
        non_wait_sync_errors_ns: List[int] = []
        frame_ages_ns: List[int] = []
        prev_present_ns = 0
        prev_event_ns = 0

        for idx, step in enumerate(steps):
            # 1. Strict pre-action causality check: frame_present_ns <= action_event_ns - 2ms (zero tolerance)
            min_margin = 2_000_000
            diff = step.action_event_ns - step.frame_present_ns
            if diff < min_margin:
                issues.append(f"Step {idx}: frame-to-event margin violation: {diff}ns < {min_margin}ns (post-action leakage risk)")
            staleness_ns, frame_age_ns = QADoctor._step_sync_pair_ns(step, min_margin_ns=min_margin)
            sync_errors_ns.append(staleness_ns)
            frame_ages_ns.append(frame_age_ns)
            if step.action_kind != 8:
                non_wait_sync_errors_ns.append(staleness_ns)

            # 2. Monotonic clock check
            if idx > 0:
                if step.frame_present_ns < prev_present_ns:
                    issues.append(f"Step {idx}: frame_present_ns non-monotonic ({step.frame_present_ns} < {prev_present_ns})")
                if step.action_event_ns < prev_event_ns:
                    issues.append(f"Step {idx}: action_event_ns non-monotonic ({step.action_event_ns} < {prev_event_ns})")

            prev_present_ns = step.frame_present_ns
            prev_event_ns = step.action_event_ns

            # 3. Coordinate bounds check [0.0, 1.0]
            for coord_name, (cx, cy) in [("cursor_pre_xy", step.cursor_pre_xy), ("target_xy", step.target_xy)]:
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                    issues.append(f"Step {idx}: {coord_name} coordinates ({cx}, {cy}) outside [0, 1] unit square")

            # 4. Action kind validity (0..9)
            if not (0 <= step.action_kind <= 9):
                issues.append(f"Step {idx}: invalid action_kind {step.action_kind} (must be 0..9)")

        p95_sync_error_ms = QADoctor._nearest_rank_p95(sync_errors_ns)
        non_wait_p95_sync_error_ms = QADoctor._nearest_rank_p95(non_wait_sync_errors_ns)
        frame_age_p95_ms = QADoctor._nearest_rank_p95(frame_ages_ns)

        if max_p95_sync_error_ms is not None and p95_sync_error_ms > float(max_p95_sync_error_ms):
            issues.append(
                f"Episode P95 sync error {p95_sync_error_ms:.2f}ms exceeds {float(max_p95_sync_error_ms):.2f}ms budget"
            )

        return {
            "valid": len(issues) == 0,
            "step_count": len(steps),
            "issues": issues,
            "p95_sync_error_ms": p95_sync_error_ms,
            "all_p95_sync_ms": p95_sync_error_ms,
            "non_wait_p95_sync_error_ms": non_wait_p95_sync_error_ms,
            "frame_age_p95_ms": frame_age_p95_ms,
            "sync_target_ms": eff_budget,
            "sync_within_target": bool(p95_sync_error_ms <= eff_budget),
            "sync_within_25ms": bool(p95_sync_error_ms <= 25.0),
            "sync_within_5ms": bool(p95_sync_error_ms < 5.0),
        }

    @staticmethod
    def audit_dataset(
        dataset_episodes: List[List[LeRobotV3TrajectoryEpisode]],
        *,
        sync_target_ms: float = 25.0,
        max_p95_sync_error_ms: Optional[float] = 25.0,
    ) -> Dict[str, Any]:
        """Audits an entire collection of demonstration episodes."""
        eff_budget = float(max_p95_sync_error_ms if max_p95_sync_error_ms is not None else sync_target_ms)
        total = len(dataset_episodes)
        passed = 0
        all_issues: Dict[int, List[str]] = {}
        all_step_sync_errors_ns: List[int] = []
        non_wait_step_sync_errors_ns: List[int] = []
        all_frame_ages_ns: List[int] = []

        for i, ep in enumerate(dataset_episodes):
            report = QADoctor.validate_episode(
                ep,
                sync_target_ms=eff_budget,
                max_p95_sync_error_ms=max_p95_sync_error_ms,
            )
            if report["valid"]:
                passed += 1
            else:
                all_issues[i] = report["issues"]
            for step in ep:
                staleness_ns, frame_age_ns = QADoctor._step_sync_pair_ns(step)
                all_step_sync_errors_ns.append(staleness_ns)
                all_frame_ages_ns.append(frame_age_ns)
                if step.action_kind != 8:
                    non_wait_step_sync_errors_ns.append(staleness_ns)

        p95_global = QADoctor._nearest_rank_p95(all_step_sync_errors_ns)
        nw_p95_global = QADoctor._nearest_rank_p95(non_wait_step_sync_errors_ns)
        age_p95_global = QADoctor._nearest_rank_p95(all_frame_ages_ns)

        return {
            "total_episodes": total,
            "passed_episodes": passed,
            "pass_rate": passed / max(1, total),
            "p95_sync_error_ms": p95_global,
            "all_p95_sync_ms": p95_global,
            "non_wait_p95_sync_error_ms": nw_p95_global,
            "frame_age_p95_ms": age_p95_global,
            "sync_target_ms": eff_budget,
            "sync_within_target": bool(p95_global <= eff_budget),
            "sync_within_25ms": bool(p95_global <= 25.0),
            "sync_within_5ms": bool(p95_global < 5.0),
            "corrupted_episodes": total - passed,
            "quarantined_issues": all_issues,
        }

    @staticmethod
    def patch_lerobot_3513(frame_indices: Sequence[int], total_frames: int) -> List[int]:
        """Patches LeRobot v3.0 Issue #3513 (IndexError on jittered video timestamps).

        Clamps computed frame indices strictly to valid video range [0, total_frames - 1].
        """
        if total_frames <= 0:
            return [0] * len(frame_indices)
        return [max(0, min(int(idx), total_frames - 1)) for idx in frame_indices]

    @staticmethod
    def patch_lerobot_3080(
        global_frame_idx: int,
        episode_start_frame: int,
        episode_length: int,
    ) -> int:
        """Patches LeRobot v3.0 Issue #3080 (global vs local video indexing mismatch).

        Maps global multi-episode video timeline index to local episode frame index.
        """
        local_idx = global_frame_idx - episode_start_frame
        return max(0, min(local_idx, max(0, episode_length - 1)))

    @staticmethod
    def verify_video_frame_counts(
        steps: List[LeRobotV3TrajectoryEpisode],
        actual_video_frame_count: int,
    ) -> Dict[str, Any]:
        """Verifies every step's video_frame_index is within [0, actual_video_frame_count - 1]."""
        bad = [
            idx
            for idx, s in enumerate(steps)
            if s.video_frame_index < 0 or s.video_frame_index >= actual_video_frame_count
        ]
        return {
            "valid": len(bad) == 0 and actual_video_frame_count > 0,
            "actual_video_frame_count": actual_video_frame_count,
            "out_of_range_steps": bad,
        }

    @staticmethod
    def render_visual_replay_audit(
        steps: Sequence[LeRobotV3TrajectoryEpisode],
        output_dir: Union[str, Path],
        max_frames: int = 20,
    ) -> List[Path]:
        """Draws recorded click/drag markers onto RGB frames for human spot-audits."""
        import io
        from PIL import ImageDraw

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        written: List[Path] = []
        for idx, step in enumerate(list(steps)[:max_frames]):
            if step.image_bytes:
                with Image.open(io.BytesIO(step.image_bytes)) as pil_img:
                    img = pil_img.convert("RGB")
            elif step.image_tensor is not None:
                arr = (step.image_tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                img = Image.fromarray(arr, mode="RGB")
            else:
                img = Image.new("RGB", (min(step.screen_width, 640), min(step.screen_height, 400)), color=(28, 32, 38))

            draw = ImageDraw.Draw(img)
            px = max(0, min(img.width - 1, int(round(step.target_xy[0] * (img.width - 1)))))
            py = max(0, min(img.height - 1, int(round(step.target_xy[1] * (img.height - 1)))))
            r = max(6, min(14, min(img.width, img.height) // 60))
            color = (46, 204, 113) if step.is_recovery_step else (231, 76, 60)
            draw.ellipse((px - r, py - r, px + r, py + r), outline=color, width=2)
            draw.line((px - r * 2, py, px + r * 2, py), fill=color, width=2)
            draw.line((px, py - r * 2, px, py + r * 2), fill=color, width=2)

            file_out = out_path / f"audit_{step.episode_id}_{idx:03d}.jpg"
            img.save(file_out, format="JPEG", quality=88)
            written.append(file_out)
        return written


class LeRobotV3Dataset(Dataset):
    """Patched LeRobot v3.0 Dataset loader for pure-RGB desktop control trajectories.

    Features:
    - Mitigates Issue #3513 via timestamp clamping.
    - Mitigates Issue #3080 via local episode frame resolution.
    """

    def __init__(
        self,
        episodes: List[List[LeRobotV3TrajectoryEpisode]],
        target_size: Tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.episodes = episodes
        self.target_size = target_size
        self._flattened_steps: List[LeRobotV3TrajectoryEpisode] = []
        for ep in self.episodes:
            self._flattened_steps.extend(ep)

    def __len__(self) -> int:
        return len(self._flattened_steps)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        total = len(self._flattened_steps)
        if idx < 0 or idx >= total:
            raise IndexError(f"index {idx} out of range for dataset of length {total}")
        step = self._flattened_steps[idx]

        target_h, target_w = self.target_size
        if step.image_tensor is not None:
            image_t = step.image_tensor
            if image_t.ndim == 3 and tuple(image_t.shape[1:]) != (target_h, target_w):
                image_t = torch.nn.functional.interpolate(
                    image_t.unsqueeze(0).float(),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
        elif step.image_bytes:
            try:
                import io
                from PIL import Image
                with Image.open(io.BytesIO(step.image_bytes)) as pil_img:
                    if pil_img.size != (target_w, target_h):
                        pil_img = pil_img.resize((target_w, target_h), Image.BILINEAR)
                    arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
                    image_t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float().div_(255.0)
            except Exception:
                image_t = torch.zeros((3, target_h, target_w), dtype=torch.float32)
        else:
            image_t = torch.zeros((3, target_h, target_w), dtype=torch.float32)

        return {
            "step_index": step.step_index,
            "video_frame_index": step.video_frame_index,
            "image": image_t,
            "action_kind": torch.tensor(step.action_kind, dtype=torch.long),
            "target_xy": torch.tensor(step.target_xy, dtype=torch.float32),
            "cursor_pre_xy": torch.tensor(step.cursor_pre_xy, dtype=torch.float32),
            "task_instruction": step.task_instruction,
            "latency_ms": torch.tensor(step.latency_ms, dtype=torch.float32),
        }


def make_lerobot_v3_dataloader(
    dataset: LeRobotV3Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Instantiates a high-throughput PyTorch DataLoader for LeRobot v3.0 pure-RGB trajectories."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )


def generate_golden_diagnostic_dataset(
    num_episodes: int = 500,
    steps_per_episode: int = 10,
    base_timestamp_ns: int = 1_000_000_000,
) -> List[List[LeRobotV3TrajectoryEpisode]]:
    """Generates a reproducible 500-episode Golden Diagnostic Dataset.

    Every episode satisfies Exit Gate 2 invariants:
    - Pre-action frame binding margin: action_event_ns - frame_present_ns >= 2ms (2,000,000ns)
    - P95 sync error strictly < 5.0ms (bounded between 2.2ms and 4.7ms)
    - Monotonic timestamps for frames and actions
    - Valid coordinates in [0.0, 1.0]
    - Valid action kinds in [0, 9]
    """
    dataset: List[List[LeRobotV3TrajectoryEpisode]] = []
    actions = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    for ep_idx in range(num_episodes):
        episode: List[LeRobotV3TrajectoryEpisode] = []
        ep_id = f"golden_diagnostic_ep_{ep_idx:04d}"
        ep_start_ns = base_timestamp_ns + ep_idx * 1_000_000_000

        for step_idx in range(steps_per_episode):
            # 30 FPS video frame intervals (~33.3ms)
            frame_ns = ep_start_ns + step_idx * 33_333_333
            # Sync latency between 2.2ms and 4.7ms (guarantees >= 2ms safety margin and < 5.0ms P95)
            sync_latency_ns = 2_200_000 + ((ep_idx * 17 + step_idx * 31) % 2500) * 1000
            action_ns = frame_ns + sync_latency_ns

            act_kind = actions[step_idx % len(actions)]
            cx = round(0.1 + ((ep_idx * 13 + step_idx * 7) % 80) / 100.0, 4)
            cy = round(0.1 + ((ep_idx * 19 + step_idx * 11) % 80) / 100.0, 4)

            episode.append(
                LeRobotV3TrajectoryEpisode(
                    episode_id=ep_id,
                    step_index=step_idx,
                    video_frame_index=step_idx,
                    frame_present_ns=frame_ns,
                    action_event_ns=action_ns,
                    screen_width=1920,
                    screen_height=1080,
                    dpi_scale=1.0,
                    os_platform="windows",
                    task_instruction=f"Diagnostic validation task {ep_idx}",
                    subgoal_instruction=f"Step {step_idx} execution",
                    cursor_pre_xy=(cx, cy),
                    action_kind=act_kind,
                    target_xy=(cx, cy),
                    drag_trajectory_xy=[(cx, cy)] if act_kind == 4 else [],
                    scroll_delta=(0.0, 120.0) if act_kind == 5 else (0.0, 0.0),
                    typed_text="hello" if act_kind == 7 else "",
                    pixel_diff_ratio=0.02,
                )
            )
        dataset.append(episode)

    return dataset


# --------------------------------------------------------------------------- #
# Phase 4 Data Mixture (OS-Atlas / ShowUI-desktop / AgentNet & DAgger)
# --------------------------------------------------------------------------- #


ACTION_NAME_TO_INDEX: Dict[str, int] = {
    "left_click": 0,
    "right_click": 1,
    "double_click": 2,
    "mouse_move": 3,
    "move": 3,
    "hover": 3,
    "cursor_move": 3,
    "triple_click": 0,
    "drag_start": 4,
    "drag": 4,
    "left_click_drag": 4,
    "scroll": 5,
    "mouse_scroll": 5,
    "wheel": 5,
    "hotkey": 6,
    "key": 6,
    "press": 6,
    "press_key": 6,
    "shortcut": 6,
    "type_text": 7,
    "type": 7,
    "input_text": 7,
    "write": 7,
    "wait": 8,
    "sleep": 8,
    "delay": 8,
    "stop": 9,
    "finish": 9,
    "done": 9,
    "complete": 9,
    "click": 0,
    "mouse_click": 0,
}


def normalize_open_source_action(raw_action: Any) -> int:
    """Normalize a known action; reject malformed labels instead of inventing clicks."""
    if isinstance(raw_action, int) and not isinstance(raw_action, bool):
        if 0 <= raw_action < 10:
            return raw_action
        raise ValueError(f"Action class index out of range [0, 9]: {raw_action}")
    if isinstance(raw_action, str):
        cleaned = raw_action.strip().lower().replace("-", "_").replace(" ", "_")
        if cleaned in ACTION_NAME_TO_INDEX:
            return ACTION_NAME_TO_INDEX[cleaned]
        raise ValueError(f"Unknown action label: {raw_action!r}")
    raise ValueError(f"Invalid action label type: {type(raw_action).__name__}")


def normalize_open_source_point(
    raw_point: Any,
    screen_width: float = 1920.0,
    screen_height: float = 1080.0,
) -> Tuple[float, float]:
    """Normalizes 2D coordinates into [0.0, 1.0] from pixel or float representations."""
    if raw_point is None:
        return (0.5, 0.5)
    if isinstance(raw_point, (list, tuple)) and len(raw_point) >= 2:
        px, py = float(raw_point[0]), float(raw_point[1])
        if px > 1.0 or py > 1.0:
            return (
                max(0.0, min(1.0, px / max(screen_width, 1.0))),
                max(0.0, min(1.0, py / max(screen_height, 1.0))),
            )
        return (max(0.0, min(1.0, px)), max(0.0, min(1.0, py)))
    return (0.5, 0.5)


class Phase4DataMixtureDataset(Dataset):
    """Unified Phase 4 Data Mixture Dataset supporting:
    1. Golden Demonstration episodes (500-episode diagnostic stream).
    2. Open-source desktop grounding datasets (OS-Atlas, ShowUI-desktop, AgentNet).
    3. DAgger interactive recovery intervention pairs (hunting loop and popup recovery).
    """

    def __init__(
        self,
        golden_episodes: Optional[List[List[LeRobotV3TrajectoryEpisode]]] = None,
        open_source_records: Optional[List[Dict[str, Any]]] = None,
        dagger_interventions: Optional[List[Dict[str, Any]]] = None,
        target_size: Tuple[int, int] = (400, 640),
    ) -> None:
        super().__init__()
        self.target_size = target_size
        self.samples: List[Dict[str, Any]] = []

        # 1. Ingest Golden Demonstration episodes
        if golden_episodes:
            for ep in golden_episodes:
                for step in ep:
                    self.samples.append({
                        "source": "golden",
                        "image_tensor": step.image_tensor,
                        "image_bytes": step.image_bytes,
                        "action_kind": step.action_kind,
                        "target_xy": step.target_xy,
                        "cursor_pre_xy": step.cursor_pre_xy,
                        "task_instruction": step.task_instruction or step.subgoal_instruction,
                        "scroll_delta": step.scroll_delta,
                        "drag_trajectory": [(step.target_xy[0], step.target_xy[1])] * 16,
                    })

        # 2. Ingest Open-Source dataset records (OS-Atlas / ShowUI-desktop / AgentNet schemas)
        if open_source_records:
            for rec in open_source_records:
                source = rec.get("dataset", rec.get("source", "open_source"))
                # Coordinate extraction supporting point, bbox, click_point, coords
                raw_pt = rec.get("point") or rec.get("click_point") or rec.get("coords") or rec.get("target_coords")
                if raw_pt is None and "bbox" in rec and len(rec["bbox"]) >= 4:
                    b = rec["bbox"]
                    raw_pt = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                norm_pt = normalize_open_source_point(raw_pt)

                # Instruction extraction
                instr = (
                    rec.get("instruction")
                    or rec.get("query")
                    or rec.get("goal")
                    or rec.get("task_instruction")
                    or "Execute desktop control step"
                )

                # Action extraction
                act_raw = rec.get("action") or rec.get("action_type") or rec.get("action_kind", 0)
                act_idx = normalize_open_source_action(act_raw)

                # Cursor pre-xy
                pre_xy = normalize_open_source_point(rec.get("cursor_pre_xy", norm_pt))

                self.samples.append({
                    "source": str(source),
                    "image_tensor": rec.get("image_tensor", rec.get("image")),
                    "image_bytes": rec.get("image_bytes"),
                    "action_kind": act_idx,
                    "target_xy": norm_pt,
                    "cursor_pre_xy": pre_xy,
                    "task_instruction": str(instr),
                    "scroll_delta": rec.get("scroll_delta", (0.0, 0.0)),
                    "drag_trajectory": rec.get("drag_trajectory", [(norm_pt[0], norm_pt[1])] * 16),
                })

        # 3. Ingest DAgger recovery intervention pairs
        if dagger_interventions:
            for interv in dagger_interventions:
                raw_act = interv.get("action_type", interv.get("action_kind", 0))
                act_idx = normalize_open_source_action(raw_act)
                norm_pt = normalize_open_source_point(interv.get("target_coords", (0.5, 0.5)))
                self.samples.append({
                    "source": "dagger",
                    "image_tensor": interv.get("image_tensor", interv.get("image")),
                    "image_bytes": interv.get("image_bytes"),
                    "action_kind": act_idx,
                    "target_xy": norm_pt,
                    "cursor_pre_xy": normalize_open_source_point(interv.get("cursor_xy", (0.5, 0.5))),
                    "task_instruction": str(interv.get("goal", interv.get("reason", "Recover from failure"))),
                    "scroll_delta": (0.0, 0.0),
                    "drag_trajectory": [(norm_pt[0], norm_pt[1])] * 16,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        target_h, target_w = self.target_size

        img_raw = item.get("image_tensor")
        if isinstance(img_raw, torch.Tensor):
            if img_raw.dim() == 3:
                if img_raw.shape[1] != target_h or img_raw.shape[2] != target_w:
                    img_tensor = torch.nn.functional.interpolate(
                        img_raw.unsqueeze(0),
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                else:
                    img_tensor = img_raw
            else:
                img_tensor = torch.zeros((3, target_h, target_w), dtype=torch.float32)
        elif item.get("image_bytes"):
            try:
                import io
                from PIL import Image
                with Image.open(io.BytesIO(item["image_bytes"])) as pil_img:
                    if pil_img.size != (target_w, target_h):
                        pil_img = pil_img.resize((target_w, target_h), Image.BILINEAR)
                    arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
                    img_tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float().div_(255.0)
            except Exception:
                img_tensor = torch.zeros((3, target_h, target_w), dtype=torch.float32)
        else:
            img_tensor = torch.zeros((3, target_h, target_w), dtype=torch.float32)

        raw_traj = item.get("drag_trajectory") or [(0.5, 0.5)] * 16
        if isinstance(raw_traj, torch.Tensor):
            traj_tensor = raw_traj.float()
        else:
            traj_tensor = torch.tensor(list(raw_traj)[:16], dtype=torch.float32)
        if traj_tensor.numel() == 0 or traj_tensor.shape[0] == 0:
            traj_tensor = torch.full((16, 2), 0.5, dtype=torch.float32)
        elif traj_tensor.shape[0] < 16:
            padding = traj_tensor[-1:].repeat(16 - traj_tensor.shape[0], 1)
            traj_tensor = torch.cat([traj_tensor, padding], dim=0)

        s_delta = item.get("scroll_delta", (0.0, 0.0))
        if isinstance(s_delta, torch.Tensor):
            scroll_tensor = s_delta.float()
        else:
            scroll_tensor = torch.tensor(list(s_delta)[:2], dtype=torch.float32)
        if scroll_tensor.numel() > 0 and scroll_tensor.abs().max() > 1.5:
            scale = 120.0 if scroll_tensor.abs().max() >= 60.0 else 10.0
            scroll_tensor = (scroll_tensor / scale).clamp(-1.0, 1.0)

        return {
            "image": img_tensor,
            "action_kind": torch.tensor(item["action_kind"], dtype=torch.long),
            "target_xy": torch.tensor(item["target_xy"], dtype=torch.float32),
            "cursor_pre_xy": torch.tensor(item["cursor_pre_xy"], dtype=torch.float32),
            "task_instruction": item["task_instruction"],
            "scroll_delta": scroll_tensor,
            "drag_trajectory": traj_tensor,
            "source": item["source"],
        }


def create_phase4_train_val_dataloaders(
    golden_episodes: Optional[List[List[LeRobotV3TrajectoryEpisode]]] = None,
    open_source_records: Optional[List[Dict[str, Any]]] = None,
    dagger_interventions: Optional[List[Dict[str, Any]]] = None,
    batch_size: int = 16,
    target_size: Tuple[int, int] = (400, 640),
    val_split_episodes: int = 50,
) -> Tuple[DataLoader, DataLoader]:
    """Builds high-throughput training and validation DataLoaders.

    Validation is strictly partitioned from Golden Demonstration episodes.
    Training mixes open-source dataset schemas, training golden streams, and DAgger interventions.
    """
    if golden_episodes is None:
        golden_episodes = generate_golden_diagnostic_dataset(num_episodes=100, steps_per_episode=5)

    val_eps = golden_episodes[:val_split_episodes]
    train_golden = golden_episodes[val_split_episodes:]

    train_ds = Phase4DataMixtureDataset(
        golden_episodes=train_golden,
        open_source_records=open_source_records,
        dagger_interventions=dagger_interventions,
        target_size=target_size,
    )

    val_ds = Phase4DataMixtureDataset(
        golden_episodes=val_eps,
        target_size=target_size,
    )

    def _collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = torch.stack([b["image"] for b in batch], dim=0)
        action_kinds = torch.stack([b["action_kind"] for b in batch], dim=0)
        target_xys = torch.stack([b["target_xy"] for b in batch], dim=0)
        cursor_pre_xys = torch.stack([b["cursor_pre_xy"] for b in batch], dim=0)
        instructions = [b["task_instruction"] for b in batch]
        scroll_deltas = torch.stack([b["scroll_delta"] for b in batch], dim=0)
        drag_trajectories = torch.stack([b["drag_trajectory"] for b in batch], dim=0)
        sources = [b["source"] for b in batch]

        return {
            "image": images,
            "action_kind": action_kinds,
            "target_xy": target_xys,
            "cursor_pre_xy": cursor_pre_xys,
            "task_instruction": instructions,
            "scroll_delta": scroll_deltas,
            "drag_trajectory": drag_trajectories,
            "source": sources,
        }

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_fn,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
        drop_last=False,
    )

    return train_loader, val_loader


def save_lerobot_v3_shards(
    episodes: Sequence[Sequence[LeRobotV3TrajectoryEpisode]],
    root_dir: Union[str, Path],
    episodes_per_file: int = 100,
    start_file_index: int = 0,
    video_mp4: bool = True,
    video_fps: float = 30.0,
) -> Dict[str, Any]:
    """Serializes LeRobot v3.0 episodes into chunk-XXX/file-XXX.parquet + optional MP4 video shards.

    When `video_mp4=True` and OpenCV (`cv2`) is installed, step frames are encoded into
    `videos/chunk-000/<episode_id>.mp4` (`mp4v`, zero B-frames) and Parquet rows store
    integer `video_frame_index` + `video_relpath` without embedding base64 image blobs.
    """
    import base64
    import io

    root = Path(root_dir)
    data_dir = root / "data"
    chunk_dir = data_dir / "chunk-000"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pyarrow as pa  # type: ignore[import-untyped]
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
        has_parquet = True
    except Exception:
        has_parquet = False

    has_cv2 = False
    if video_mp4:
        try:
            import cv2  # type: ignore[import-not-found]
            has_cv2 = hasattr(cv2, "VideoWriter")
        except Exception:
            has_cv2 = False

    ep_video_relpaths: Dict[str, str] = {}
    video_files: List[str] = []
    if has_cv2:
        videos_dir = root / "videos" / "chunk-000"
        videos_dir.mkdir(parents=True, exist_ok=True)
        seen_ep_ids: Dict[str, int] = {}
        for ep_idx, ep in enumerate(episodes):
            if not ep:
                continue
            raw_ep_id = ep[0].episode_id or f"episode_{ep_idx:04d}"
            seen_ep_ids[raw_ep_id] = seen_ep_ids.get(raw_ep_id, 0) + 1
            ep_id = raw_ep_id if seen_ep_ids[raw_ep_id] == 1 else f"{raw_ep_id}__dup{seen_ep_ids[raw_ep_id]:02d}"
            if ep_id != raw_ep_id:
                for step in ep:
                    step.episode_id = ep_id
            frames_bgr: List[np.ndarray] = []
            for step in ep:
                arr_rgb: Optional[np.ndarray] = None
                if step.image_bytes:
                    with Image.open(io.BytesIO(step.image_bytes)) as pil_im:
                        arr_rgb = np.array(pil_im.convert("RGB"), dtype=np.uint8)
                elif step.image_tensor is not None:
                    arr_rgb = (
                        step.image_tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0
                    ).astype(np.uint8)
                if arr_rgb is not None:
                    frames_bgr.append(arr_rgb[:, :, ::-1])

            if len(frames_bgr) == len(ep) and len(frames_bgr) > 0:
                h, w = frames_bgr[0].shape[:2]
                rel_vid = f"videos/chunk-000/{ep_id}.mp4"
                abs_vid = root / rel_vid
                vw = cv2.VideoWriter(
                    str(abs_vid),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(max(1.0, video_fps)),
                    (int(w), int(h)),
                )
                if vw.isOpened():
                    for f_idx, fr in enumerate(frames_bgr):
                        if fr.shape[1] != w or fr.shape[0] != h:
                            fr = cv2.resize(fr, (int(w), int(h)), interpolation=cv2.INTER_LINEAR)
                        vw.write(fr)
                        ep[f_idx].video_frame_index = f_idx
                    vw.release()
                    ep_video_relpaths[ep_id] = rel_vid
                    video_files.append(str(abs_vid))
                else:
                    vw.release()

    shard_files: List[str] = []
    total_rows = 0
    for shard_idx in range(0, max(1, len(episodes)), episodes_per_file):
        chunk_eps = episodes[shard_idx : shard_idx + episodes_per_file]
        if not chunk_eps:
            continue
        rows: List[Dict[str, Any]] = []
        for ep in chunk_eps:
            for step in ep:
                d = step.to_dict()
                raw_b = d.pop("image_bytes", b"")
                vid_rel = ep_video_relpaths.get(step.episode_id, "")
                if vid_rel:
                    d["video_relpath"] = vid_rel
                else:
                    d["image_b64"] = base64.b64encode(raw_b).decode("ascii") if raw_b else ""
                rows.append(d)
                total_rows += 1

        file_idx = int(start_file_index) + (shard_idx // episodes_per_file)
        if has_parquet:
            shard_path = chunk_dir / f"file-{file_idx:03d}.parquet"
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, shard_path)
        else:
            shard_path = chunk_dir / f"file-{file_idx:03d}.jsonl"
            with open(shard_path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        shard_files.append(str(shard_path))

    return {
        "format": "parquet+mp4" if (has_parquet and video_files) else ("parquet" if has_parquet else "jsonl"),
        "shards": shard_files,
        "videos": video_files,
        "episode_count": len(episodes),
        "total_rows": total_rows,
    }


def load_lerobot_v3_shards(
    root_dir: Union[str, Path],
    decode_video_frames: bool = True,
    *,
    require_decoded_frames: bool = False,
) -> List[List[LeRobotV3TrajectoryEpisode]]:
    """Loads LeRobot v3.0 chunked Parquet/MP4 or JSONL shards back into grouped episodes."""
    import base64
    import io

    if require_decoded_frames and not decode_video_frames:
        raise ValueError("require_decoded_frames requires video decoding")

    root = Path(root_dir)
    data_dir = root / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    jsonl_files = sorted(data_dir.rglob("*.jsonl"))

    rows: List[Dict[str, Any]] = []
    if parquet_files:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        for pf in parquet_files:
            rows.extend(pq.read_table(pf).to_pylist())
    elif jsonl_files:
        for jf in jsonl_files:
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))

    video_frame_cache: Dict[str, List[bytes]] = {}
    if decode_video_frames and any(row.get("video_relpath") for row in rows):
        try:
            import cv2  # type: ignore[import-not-found]

            root_resolved = root.resolve()
            for rel in {str(row.get("video_relpath") or "") for row in rows if row.get("video_relpath")}:
                vid_path = (root_resolved / rel).resolve()
                if not vid_path.is_relative_to(root_resolved):
                    raise ValueError(f"Unsafe video_relpath escapes shard root {root_resolved}: {rel!r}")
                if not vid_path.is_file():
                    if require_decoded_frames:
                        raise FileNotFoundError(f"Missing LeRobot video: {vid_path}")
                    continue
                cap = cv2.VideoCapture(str(vid_path))
                frames_jpg: List[bytes] = []
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    encoded_ok, encoded = cv2.imencode(
                        ".jpg",
                        frame_bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                    )
                    if encoded_ok:
                        frames_jpg.append(encoded.tobytes())
                    else:
                        # Rare codec failure fallback preserves the previous RGB/PIL path.
                        pil_rgb = Image.fromarray(frame_bgr[:, :, ::-1], mode="RGB")
                        buf = io.BytesIO()
                        pil_rgb.save(buf, format="JPEG", quality=85)
                        frames_jpg.append(buf.getvalue())
                cap.release()
                video_frame_cache[rel] = frames_jpg
        except ValueError:
            raise
        except Exception as exc:
            if require_decoded_frames:
                raise RuntimeError(f"Could not decode LeRobot videos under {root}: {exc}") from exc

    grouped: Dict[str, List[LeRobotV3TrajectoryEpisode]] = {}
    for row in rows:
        vid_rel = str(row.pop("video_relpath", "") or "")
        b64 = row.pop("image_b64", "")
        if b64:
            row["image_bytes"] = base64.b64decode(b64)
        elif vid_rel and vid_rel in video_frame_cache:
            cached_list = video_frame_cache[vid_rel]
            if cached_list:
                requested_index = int(row.get("video_frame_index", 0))
                if require_decoded_frames and not 0 <= requested_index < len(cached_list):
                    raise RuntimeError(
                        f"Frame {requested_index} is missing from {root / vid_rel} "
                        f"({len(cached_list)} decoded frames)"
                    )
                f_idx = QADoctor.patch_lerobot_3513([requested_index], len(cached_list))[0]
                row["image_bytes"] = cached_list[f_idx]
        if require_decoded_frames and not row.get("image_bytes"):
            raise RuntimeError(
                f"Missing RGB frame in {root}: episode {row.get('episode_id')}, step {row.get('step_index')}"
            )
        ep_step = LeRobotV3TrajectoryEpisode.from_dict(row)
        grouped.setdefault(ep_step.episode_id, []).append(ep_step)
    return [sorted(steps_list, key=lambda s: int(s.step_index)) for steps_list in grouped.values()]


def resolve_pointer_target_xy(
    action_kind: int,
    target_xy: Sequence[float],
    cursor_pre_xy: Sequence[float],
    drag_trajectory_xy: Sequence[Sequence[float]] = (),
) -> Tuple[float, float]:
    """Return the normalized pointer-attention target for a recorded step.

    `native_recorder` stores the `left_up` release endpoint in `target_xy` for
    `drag_start` (action kind 4), while `drag_trajectory_xy[0]` / `cursor_pre_xy`
    is the handle where the drag actually begins. The drag expert continues to
    supervise the full trajectory ending at `target_xy`.
    """
    if int(action_kind) == 4:
        if drag_trajectory_xy and len(drag_trajectory_xy[0]) >= 2:
            raw_x, raw_y = drag_trajectory_xy[0][0], drag_trajectory_xy[0][1]
        else:
            raw_x, raw_y = cursor_pre_xy[0], cursor_pre_xy[1]
    else:
        raw_x, raw_y = target_xy[0], target_xy[1]
    return (
        min(1.0, max(0.0, float(raw_x))),
        min(1.0, max(0.0, float(raw_y))),
    )


def denoise_scroll_delta(
    scroll_delta: Optional[Sequence[float]],
    axis_ratio: float = 0.35,
) -> Tuple[float, float]:
    """Zero minor lateral trackpad jitter `dx` when `|dx| < axis_ratio * |dy|`."""
    if not scroll_delta or len(scroll_delta) < 2:
        return (0.0, 0.0)
    dx = float(scroll_delta[0])
    dy = float(scroll_delta[1])
    if abs(dx) < float(axis_ratio) * abs(dy):
        dx = 0.0
    return (dx, dy)


class ContiguousEpisodeShardSampler(Sampler[int]):
    """DDP sampler assigning uninterrupted chronological episodes per rank.

    Unlike `DistributedSampler(..., shuffle=False)` which strides `[rank::world_size]`
    and splits each episode across GPUs, this packs whole episodes onto ranks so
    stateful `RollingKVMemory` sees consecutive steps within every episode.
    """

    def __init__(
        self,
        dataset: Any,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank) % self.num_replicas
        self.epoch = 0

        samples = getattr(dataset, "samples", None)
        ep_groups: List[List[int]] = []
        if isinstance(samples, list):
            cur_ep: Optional[str] = None
            cur_indices: List[int] = []
            for idx, item in enumerate(samples):
                eid = str(item.get("episode_id") or f"idx_{idx}") if isinstance(item, dict) else f"idx_{idx}"
                if eid != cur_ep and cur_indices:
                    ep_groups.append(cur_indices)
                    cur_indices = []
                cur_ep = eid
                cur_indices.append(idx)
            if cur_indices:
                ep_groups.append(cur_indices)
        else:
            n = len(dataset)
            if n > 0:
                ep_groups = [list(range(n))]

        self._ep_groups: List[List[int]] = ep_groups
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        import random

        ep_groups = list(self._ep_groups)
        if self.epoch > 0 and len(ep_groups) > 1:
            rng = random.Random(self.epoch)
            rng.shuffle(ep_groups)

        # Greedy load-balance whole episodes across ranks by step count.
        shards: List[List[int]] = [[] for _ in range(self.num_replicas)]
        loads = [0] * self.num_replicas
        for ep_idxs in ep_groups:
            target_rank = min(range(self.num_replicas), key=lambda r: (loads[r], r))
            shards[target_rank].extend(ep_idxs)
            loads[target_rank] += len(ep_idxs)

        max_len = max((len(s) for s in shards), default=0)
        flat_all = [idx for ep_idxs in ep_groups for idx in ep_idxs]
        my_shard = list(shards[self.rank])
        if max_len > 0 and len(my_shard) < max_len:
            pad_pool = my_shard if my_shard else flat_all
            if ep_groups and pad_pool:
                # Pad with intact episodes (truncated cleanly only at exact DDP tail boundary)
                pos = (self.rank + self.epoch) % len(ep_groups)
                while len(my_shard) < max_len:
                    ep_src = ep_groups[pos % len(ep_groups)]
                    need = max_len - len(my_shard)
                    my_shard.extend(ep_src[:need])
                    pos += 1
        self._indices = my_shard
        self._num_samples = max_len

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return self._num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._rebuild_indices()


_DEMO_DIR_RE = re.compile(r"^demo_(\d+)$")


def discover_verified_demo_dirs(
    input_root: Union[str, Path] = "/kaggle/input",
    *,
    min_demo_index: int = 10,
    max_demo_index: int = 99,
) -> List[str]:
    """Discovers verified `demo_<idx>` directories in one pruned `os.walk` pass.

    Replaces repeated recursive globs while refusing unaudited `demo_01..demo_09`
    directories and requiring a `data/` subdirectory.
    """
    root_str = str(input_root)
    if not os.path.isdir(root_str):
        return []

    by_index: Dict[int, str] = {}
    for cur_root, dirnames, _ in os.walk(root_str):
        dirnames.sort()
        keep_walk: List[str] = []
        for d in dirnames:
            m = _DEMO_DIR_RE.match(d)
            if m is None:
                keep_walk.append(d)
                continue
            idx = int(m.group(1))
            if d.startswith("demo_0") or idx < min_demo_index or idx > max_demo_index:
                continue
            cand = os.path.join(cur_root, d)
            if os.path.isdir(os.path.join(cand, "data")) and idx not in by_index:
                by_index[idx] = cand
        # Prune matched demo_* subtrees so Parquet/MP4 children are not traversed.
        dirnames[:] = keep_walk

    return [by_index[idx] for idx in sorted(by_index)]


def run_phase2_gate2(
    output_path: str = "benchmarks/results/phase2_gate2_report.json",
    audit_dir: str = "benchmarks/results/phase2_visual_audit",
    num_episodes: int = 500,
    steps_per_episode: int = 10,
) -> Dict[str, Any]:
    """Runs Phase 2 Gate 2 verification and writes structured telemetry report."""
    episodes = generate_golden_diagnostic_dataset(
        num_episodes=num_episodes,
        steps_per_episode=steps_per_episode,
    )
    audit = QADoctor.audit_dataset(episodes, max_p95_sync_error_ms=5.0)

    ds = LeRobotV3Dataset(episodes=episodes, target_size=(256, 256))
    loader = make_lerobot_v3_dataloader(ds, batch_size=64, shuffle=False)
    t0 = time.perf_counter()
    decoded_frames = 0
    for batch in loader:
        decoded_frames += int(batch["image"].shape[0])
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    frames_per_sec = decoded_frames / elapsed_s

    sample_audit_files = QADoctor.render_visual_replay_audit(episodes[0], output_dir=audit_dir, max_frames=5)
    idx_patch_ok = (
        QADoctor.patch_lerobot_3513([0, 9, 15], 10) == [0, 9, 9]
        and QADoctor.patch_lerobot_3080(105, 100, 10) == 5
    )

    synthetic_diagnostic_passed = bool(
        audit["pass_rate"] == 1.0
        and audit["p95_sync_error_ms"] < 5.0
        and frames_per_sec > 120.0
        and idx_patch_ok
        and len(sample_audit_files) == 5
    )

    report = {
        "phase": "phase2_gate2",
        # This runner creates synthetic episodes and times 256x256 CPU tensor
        # loading. It cannot certify the roadmap's real-human-demo, recorder
        # CPU-overhead, or target-GPU 1080p decode requirements.
        "gate2_passed": False,
        "synthetic_diagnostic_passed": synthetic_diagnostic_passed,
        "gate2_blockers": [
            "500 real manually audited Golden episodes have not been verified by this synthetic runner",
            "native recorder CPU overhead is not measured by this synthetic runner",
            "target-GPU 1080p compressed-shard decode throughput is not measured by this 256x256 CPU benchmark",
        ],
        "golden_diagnostic": {
            "total_episodes": audit["total_episodes"],
            "passed_episodes": audit["passed_episodes"],
            "pass_rate": audit["pass_rate"],
            "p95_sync_error_ms": round(audit["p95_sync_error_ms"], 3),
        },
        "dataloader_benchmark": {
            "decoded_frames": decoded_frames,
            "elapsed_s": round(elapsed_s, 3),
            "frames_per_sec": round(frames_per_sec, 1),
            "device": "cpu",
            "image_size": list(ds.target_size),
        },
        "lerobot_patches_verified": idx_patch_ok,
        "visual_audit_frames_written": [str(p) for p in sample_audit_files],
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="LeRobot v3.0 Data QA & Phase 2 Gate 2 Runner")
    parser.add_argument("--gate2", action="store_true", help="Execute Phase 2 Exit Gate 2 audit & benchmark")
    parser.add_argument("--output", type=str, default="benchmarks/results/phase2_gate2_report.json")
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()

    res = run_phase2_gate2(output_path=args.output, num_episodes=args.episodes)
    print(
        f"PHASE2-SYNTHETIC-DIAGNOSTIC: "
        f"{'PASS' if res['synthetic_diagnostic_passed'] else 'FAIL'} "
        f"({res['dataloader_benchmark']['frames_per_sec']} CPU fps); "
        f"ROADMAP-GATE2=OPEN -> {args.output}"
    )


if __name__ == "__main__":
    main()


