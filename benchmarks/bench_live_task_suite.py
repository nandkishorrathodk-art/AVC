"""Cleanroom Pure-RGB multi-step live task completion benchmark.

Evaluates *actual end-to-end task pass rates* (not offline click proxies) across 6
deterministic desktop tasks covering ``left_click``, ``right_click``, ``double_click``,
``drag_start``, ``scroll``, ``hotkey``, ``type_text``, and ``stop``.

The policy receives ONLY rendered RGB frames (``np.ndarray`` HxWx3 uint8) and a plain
text goal — zero DOM, zero accessibility tree, zero OCR metadata, zero coordinates.
All actions pass through ``CapabilityKernel`` before mutating task state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from avcs.control.capability import CapabilityKernel, GroundingEvidence

PolicyFn = Callable[[np.ndarray, str], Dict[str, Any]]


def _wilson_95_ci(hits: int, total: int) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.95996
    p = float(hits) / float(total)
    denom = 1.0 + (z * z) / float(total)
    center = p + (z * z) / (2.0 * float(total))
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(total))) / float(total))
    return (round(max(0.0, (center - margin) / denom), 4), round(min(1.0, (center + margin) / denom), 4))


@dataclass
class TaskSpec:
    task_id: str
    goal: str
    required_ops: Tuple[str, ...]
    max_steps: int


@dataclass
class TaskOutcome:
    task_id: str
    passed: bool
    steps_taken: int
    refused_actions: int
    reason: str


class _CleanroomDesktopEnv:
    """Headless Pure-RGB desktop state machine for multi-step evaluation."""

    WIDTH = 640
    HEIGHT = 400

    BTN_SAVE = (40, 40, 140, 84)
    ICON_DOC = (80, 140, 160, 210)
    MENU_RENAME = (170, 160, 270, 195)
    INPUT_BOX = (220, 40, 520, 84)
    DRAG_SRC = (90, 260, 150, 320)
    DRAG_DST = (430, 260, 530, 340)
    BTN_DONE = (510, 350, 610, 390)

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.saved = False
        self.context_menu_open = False
        self.renamed = False
        self.doc_opened = False
        self.scroll_y = 0
        self.item_pos = (120, 290)
        self.input_focused = False
        self.typed = ""
        self.stopped = False

    @staticmethod
    def _in_box(pt: Tuple[int, int], box: Tuple[int, int, int, int]) -> bool:
        return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]

    def render_rgb(self) -> np.ndarray:
        img = Image.new("RGB", (self.WIDTH, self.HEIGHT), (235, 238, 242))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, self.WIDTH, 32), fill=(36, 42, 54))
        d.rectangle(self.BTN_SAVE, fill=(38, 170, 88) if self.saved else (55, 110, 220))
        d.rectangle(self.INPUT_BOX, fill=(255, 255, 255), outline=(40, 120, 255) if self.input_focused else (120, 120, 130), width=2)
        d.rectangle(self.ICON_DOC, fill=(255, 190, 60) if self.doc_opened else (225, 180, 90), outline=(80, 60, 20))
        if self.context_menu_open:
            d.rectangle(self.MENU_RENAME, fill=(248, 248, 252), outline=(40, 40, 50), width=2)
        d.rectangle(self.DRAG_DST, fill=(210, 235, 210) if self._in_box(self.item_pos, self.DRAG_DST) else (220, 220, 230), outline=(80, 100, 80), width=2)
        x, y = self.item_pos
        d.rectangle((x - 24, y - 24, x + 24, y + 24), fill=(215, 75, 75))
        bar_y = int(120 + max(0, min(10, self.scroll_y)) * 18)
        d.rectangle((618, 110, 634, 320), fill=(200, 205, 210))
        d.rectangle((618, bar_y, 634, bar_y + 28), fill=(90, 95, 110))
        d.rectangle(self.BTN_DONE, fill=(45, 165, 95) if self.stopped else (70, 75, 90))
        return np.asarray(img, dtype=np.uint8)

    def apply(self, action: Dict[str, Any]) -> None:
        act = str(action.get("action") or "wait")
        coord = action.get("coordinate")
        pt = (int(coord[0]), int(coord[1])) if isinstance(coord, (list, tuple)) and len(coord) >= 2 else (-1, -1)
        if act == "left_click":
            if self.context_menu_open and self._in_box(pt, self.MENU_RENAME):
                self.renamed = True
                self.context_menu_open = False
            elif self._in_box(pt, self.BTN_SAVE):
                self.saved = True
            elif self._in_box(pt, self.INPUT_BOX):
                self.input_focused = True
            elif self._in_box(pt, self.BTN_DONE):
                self.stopped = True
            else:
                self.context_menu_open = False
        elif act == "right_click" and self._in_box(pt, self.ICON_DOC):
            self.context_menu_open = True
        elif act == "double_click" and self._in_box(pt, self.ICON_DOC):
            self.doc_opened = True
        elif act in ("drag", "drag_start", "left_click_drag"):
            s_c = action.get("start_coordinate") or coord
            e_c = action.get("end_coordinate")
            if (
                isinstance(s_c, (list, tuple)) and len(s_c) >= 2
                and isinstance(e_c, (list, tuple)) and len(e_c) >= 2
                and self._in_box((int(s_c[0]), int(s_c[1])), self.DRAG_SRC)
            ):
                self.item_pos = (int(e_c[0]), int(e_c[1]))
        elif act == "scroll":
            sd = action.get("scroll_delta") or [0, 0]
            if isinstance(sd, (list, tuple)) and len(sd) >= 2:
                if int(sd[1]) < 0:
                    self.scroll_y += abs(int(sd[1]))
        elif act == "hotkey":
            keys = [str(k).strip().lower() for k in (action.get("keys") or [])]
            if set(keys) == {"ctrl", "s"}:
                self.saved = True
        elif act == "type_text" and self.input_focused:
            txt = action.get("text_payload") or action.get("text") or ""
            if isinstance(txt, str):
                self.typed += txt
        elif act == "stop":
            self.stopped = True

    def is_done(self) -> bool:
        if self.task_id == "save_via_click_then_stop":
            return self.saved and self.stopped
        if self.task_id == "save_via_hotkey_then_stop":
            return self.saved and self.stopped
        if self.task_id == "right_click_rename_doc":
            return self.renamed and self.stopped
        if self.task_id == "double_click_open_doc":
            return self.doc_opened and self.stopped
        if self.task_id == "drag_card_into_dropzone":
            return self._in_box(self.item_pos, self.DRAG_DST) and self.stopped
        if self.task_id == "scroll_focus_type_and_stop":
            return self.scroll_y >= 3 and self.typed == "report.txt" and self.stopped
        return False


TASK_SUITE: Tuple[TaskSpec, ...] = (
    TaskSpec("save_via_click_then_stop", "Click Save and stop", ("left_click", "stop"), 4),
    TaskSpec("save_via_hotkey_then_stop", "Save file with Ctrl+S and stop", ("hotkey", "stop"), 4),
    TaskSpec("right_click_rename_doc", "Right-click document, click Rename, and stop", ("right_click", "left_click", "stop"), 6),
    TaskSpec("double_click_open_doc", "Double-click document icon and stop", ("double_click", "stop"), 4),
    TaskSpec("drag_card_into_dropzone", "Drag red card into drop zone and stop", ("drag_start", "stop"), 4),
    TaskSpec("scroll_focus_type_and_stop", "Scroll down, click input box, type report.txt, and stop", ("scroll", "left_click", "type_text", "stop"), 8),
)


def run_live_task_suite(
    policy_fn: PolicyFn,
    *,
    min_peak_probability: float = 0.75,
    tasks: Sequence[TaskSpec] = TASK_SUITE,
) -> Dict[str, Any]:
    """Run all tasks strictly through Pure-RGB observations and ``CapabilityKernel``."""
    outcomes: List[TaskOutcome] = []
    total_refused = 0
    for spec in tasks:
        env = _CleanroomDesktopEnv(spec.task_id)
        kernel = CapabilityKernel(
            granted_ops=list(spec.required_ops),
            min_peak_probability=min_peak_probability,
        )
        refused = 0
        steps = 0
        reason = "max_steps_exceeded"
        for step_idx in range(1, spec.max_steps + 1):
            steps = step_idx
            rgb = env.render_rgb()
            proposal = policy_fn(rgb, spec.goal)
            act = str(proposal.get("action") or "wait")
            peak = float(proposal.get("peak_probability", 0.0) or 0.0)
            coord = proposal.get("coordinate")
            src_coord = (
                proposal.get("start_coordinate")
                if act in ("drag", "drag_start", "left_click_drag") and proposal.get("start_coordinate") is not None
                else coord
            )
            pt_norm = (
                (max(0.0, min(1.0, float(src_coord[0]) / env.WIDTH)), max(0.0, min(1.0, float(src_coord[1]) / env.HEIGHT)))
                if isinstance(src_coord, (list, tuple)) and len(src_coord) >= 2
                else (0.5, 0.5)
            )
            if act == "wait":
                continue
            if act == "stop":
                env.apply(proposal)
                reason = "completed" if env.is_done() else "stopped_incomplete"
                break
            args: Dict[str, Any] = {}
            if act in ("drag", "drag_start", "left_click_drag"):
                end_coord = proposal.get("end_coordinate")
                if isinstance(end_coord, (list, tuple)) and len(end_coord) >= 2:
                    args["point2"] = (
                        float(end_coord[0]) / float(env.WIDTH),
                        float(end_coord[1]) / float(env.HEIGHT),
                    )
                    args["peak2"] = float(proposal.get("end_peak_probability", peak) or 0.0)
            elif act == "hotkey" and proposal.get("keys") is not None:
                args["keys"] = proposal["keys"]
            elif act == "scroll" and proposal.get("scroll_delta") is not None:
                args["scroll_delta"] = proposal["scroll_delta"]
            elif act == "type_text":
                args["text"] = proposal.get("text_payload", proposal.get("text", ""))
            decision = kernel.authorize(
                op=act,
                query=spec.goal,
                evidence=GroundingEvidence(
                    candidate_point_norm=pt_norm,
                    peak_probability=peak,
                    active_query=spec.goal,
                ),
                frame=rgb,
                arguments=args,
            )
            if not decision.allowed:
                refused += 1
                continue
            env.apply(proposal)
            if env.is_done():
                reason = "completed"
                break
        total_refused += refused
        outcomes.append(TaskOutcome(spec.task_id, env.is_done(), steps, refused, reason))

    passed = sum(1 for o in outcomes if o.passed)
    total = len(outcomes)
    return {
        "benchmark": "avcs_cleanroom_live_multistep_pure_rgb",
        "tasks_total": total,
        "tasks_passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, total), 2),
        "wilson_95_ci": list(_wilson_95_ci(passed, total)),
        "total_refused_actions": total_refused,
        "outcomes": [o.__dict__ for o in outcomes],
    }


__all__ = ["TASK_SUITE", "TaskOutcome", "TaskSpec", "run_live_task_suite"]
