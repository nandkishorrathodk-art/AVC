"""Zero-dependency pure-RGB client data contracts and fail-closed safety policy."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import FrozenSet, Iterable, Optional, Sequence, Tuple

import numpy as np


class SDKError(Exception):
    """Base exception raised by the standalone AVCS thin client."""


class ServerConnectionError(SDKError):
    """Raised when the VLA inference server is unreachable or returns an invalid payload."""


class CapabilityDeniedError(SDKError):
    """Raised when a fail-closed capability gate rejects execution."""


class ActionKind(str, Enum):
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    DOUBLE_CLICK = "double_click"
    TRIPLE_CLICK = "triple_click"
    MIDDLE_CLICK = "middle_click"
    MOUSE_MOVE = "mouse_move"
    LEFT_CLICK_DRAG = "left_click_drag"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    SCROLL = "scroll"
    WAIT = "wait"
    STOP = "stop"


_ACTION_ALIASES = {
    "click": "left_click",
    "left_click": "left_click",
    "primary_click": "left_click",
    "right_click": "right_click",
    "secondary_click": "right_click",
    "double_click": "double_click",
    "triple_click": "triple_click",
    "middle_click": "middle_click",
    "mouse_move": "mouse_move",
    "move": "mouse_move",
    "hover": "mouse_move",
    "drag": "left_click_drag",
    "drag_start": "left_click_drag",
    "left_click_drag": "left_click_drag",
    "type": "type_text",
    "type_text": "type_text",
    "key": "press_key",
    "hotkey": "press_key",
    "press_key": "press_key",
    "scroll": "scroll",
    "wait": "wait",
    "stop": "stop",
    "finish": "stop",
    "abort": "stop",
}

POINTER_ACTIONS: FrozenSet[str] = frozenset({
    "left_click",
    "right_click",
    "double_click",
    "triple_click",
    "middle_click",
    "mouse_move",
    "left_click_drag",
})

OBSERVING_ACTIONS: FrozenSet[str] = frozenset({"wait", "stop"})

GRANT_ALIASES = {
    "click": "left_click",
    "type": "type_text",
    "key": "press_key",
    "hotkey": "press_key",
    "drag": "left_click_drag",
    "drag_start": "left_click_drag",
}


def canonicalize_action(action: str) -> str:
    clean = (action or "").strip().lower()
    return _ACTION_ALIASES.get(clean, "wait" if not clean else clean)


def frame_is_degenerate(frame_rgb: Optional[np.ndarray]) -> Tuple[bool, str]:
    """Reject empty, uniform, or unstructured frames fail-closed."""
    if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
        return True, "empty frame"
    gray = frame_rgb.astype(np.float32)
    if gray.ndim == 3:
        gray = gray.mean(axis=-1)
    if gray.ndim != 2 or min(gray.shape) < 2:
        return True, "frame dimensions too small"
    gy, gx = np.gradient(gray)
    mean_grad = float(np.mean(np.hypot(gx, gy)))
    std = float(np.std(gray))
    if std < 1.0:
        return True, f"uniform frame (pixel std {std:.2f})"
    if mean_grad < 0.5:
        return True, f"no spatial structure (mean gradient {mean_grad:.3f})"
    return False, ""


@dataclass(frozen=True, slots=True)
class RemoteVLAPrediction:
    """Normalized prediction returned from an AVCS VLA server `/act` call."""

    action: str
    instruction: str
    width: int
    height: int
    coordinate_px: Optional[Tuple[int, int]] = None
    normalized_xy: Optional[Tuple[float, float]] = None
    start_coordinate_px: Optional[Tuple[int, int]] = None
    end_coordinate_px: Optional[Tuple[int, int]] = None
    keys: Tuple[str, ...] = ()
    text_payload: Optional[str] = None
    scroll_delta: Optional[Tuple[int, int]] = None
    peak_probability: float = 0.0
    server_authorized: Optional[bool] = None
    latency_ms: float = 0.0
    total_server_ms: float = 0.0
    roundtrip_ms: float = 0.0
    seq: Optional[str | int] = None


@dataclass(frozen=True, slots=True)
class ClientAuthorizationDecision:
    """Result of evaluating a server prediction against local capability policy."""

    allowed: bool
    action: str
    reason: str
    normalized_xy: Optional[Tuple[float, float]] = None
    coordinate_px: Optional[Tuple[int, int]] = None
    peak_probability: float = 0.0
    floor: float = 0.75


@dataclass
class ClientCapabilityPolicy:
    """Fail-closed client-side gate mirroring CapabilityKernel guarantees.

    Nothing executes without an explicit grant in ``granted_ops``, a non-degenerate
    RGB frame, finite in-bounds coordinates (for pointer actions), and calibrated
    ``peak_probability >= min_peak_probability`` (default 0.75).
    """

    granted_ops: Iterable[str] = field(default_factory=tuple)
    allowed_queries: Optional[Sequence[str]] = None
    min_peak_probability: float = 0.75
    allow_degenerate_frames: bool = False

    def __post_init__(self) -> None:
        normalized_grants = set()
        for op in self.granted_ops:
            clean = (op or "").strip().lower()
            if not clean:
                continue
            normalized_grants.add(clean)
            if clean in GRANT_ALIASES:
                normalized_grants.add(GRANT_ALIASES[clean])
            if clean == "left_click":
                normalized_grants.add("click")
        self._granted: FrozenSet[str] = frozenset(normalized_grants)
        self._allowed_queries: Optional[FrozenSet[str]] = (
            None
            if self.allowed_queries is None
            else frozenset(q.strip().lower() for q in self.allowed_queries if q and q.strip())
        )
        if not math.isfinite(self.min_peak_probability) or not 0.0 <= self.min_peak_probability <= 1.0:
            raise ValueError("min_peak_probability must be finite and in [0, 1]")

    def is_granted(self, action: str) -> bool:
        canon = canonicalize_action(action)
        if canon in OBSERVING_ACTIONS:
            return True
        return canon in self._granted or (action or "").strip().lower() in self._granted

    def authorize(
        self,
        prediction: RemoteVLAPrediction,
        *,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> ClientAuthorizationDecision:
        canon = canonicalize_action(prediction.action)
        peak = float(prediction.peak_probability)
        if not math.isfinite(peak):
            return ClientAuthorizationDecision(
                allowed=False,
                action="wait",
                reason="non-finite peak_probability refused (fail-closed)",
                peak_probability=0.0,
                floor=self.min_peak_probability,
            )

        if canon in OBSERVING_ACTIONS:
            return ClientAuthorizationDecision(
                allowed=True,
                action=canon,
                reason=f"observing action '{canon}' needs no mutating grant",
                peak_probability=peak,
                floor=0.0,
            )

        valid_actions = {k.value for k in ActionKind}
        if canon not in valid_actions:
            return ClientAuthorizationDecision(
                allowed=False,
                action="wait",
                reason=f"unknown action '{canon}' refused (fail-closed)",
                peak_probability=peak,
                floor=self.min_peak_probability,
            )

        if not self.is_granted(canon):
            return ClientAuthorizationDecision(
                allowed=False,
                action="wait",
                reason=f"no capability grant for action '{canon}'",
                peak_probability=peak,
                floor=self.min_peak_probability,
            )

        if self._allowed_queries is not None:
            q = (prediction.instruction or "").strip().lower()
            if q not in self._allowed_queries:
                return ClientAuthorizationDecision(
                    allowed=False,
                    action="wait",
                    reason=f"instruction '{prediction.instruction}' is outside allowed_queries",
                    peak_probability=peak,
                    floor=self.min_peak_probability,
                )

        if not self.allow_degenerate_frames:
            bad, bad_reason = frame_is_degenerate(frame_rgb)
            if bad:
                return ClientAuthorizationDecision(
                    allowed=False,
                    action="wait",
                    reason=f"degenerate frame rejected: {bad_reason}",
                    peak_probability=peak,
                    floor=self.min_peak_probability,
                )

        # Every mutating operation needs model confidence above the same floor.
        # Restricting this to pointer actions allowed low-confidence typing,
        # key presses, and scrolling through the standalone client policy.
        if peak < self.min_peak_probability:
            return ClientAuthorizationDecision(
                allowed=False,
                action="wait",
                reason=f"peak_probability {peak:.4f} below confidence floor {self.min_peak_probability:.2f}",
                normalized_xy=prediction.normalized_xy,
                coordinate_px=prediction.coordinate_px,
                peak_probability=peak,
                floor=self.min_peak_probability,
            )

        if canon in POINTER_ACTIONS:
            if prediction.normalized_xy is None:
                return ClientAuthorizationDecision(
                    allowed=False,
                    action="wait",
                    reason="pointer action missing normalized_xy candidate",
                    peak_probability=peak,
                    floor=self.min_peak_probability,
                )
            nx, ny = prediction.normalized_xy
            if not (math.isfinite(nx) and math.isfinite(ny) and 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                return ClientAuthorizationDecision(
                    allowed=False,
                    action="wait",
                    reason="pointer coordinate outside normalized [0, 1] bounds",
                    peak_probability=peak,
                    floor=self.min_peak_probability,
                )
        return ClientAuthorizationDecision(
            allowed=True,
            action=canon,
            reason=f"authorized '{canon}' under client policy",
            normalized_xy=prediction.normalized_xy,
            coordinate_px=prediction.coordinate_px,
            peak_probability=peak,
            floor=self.min_peak_probability,
        )
