"""Single-Brain Pure-RGB VLA Backend Adapter for AVCSClient.

Connects the provider-neutral async ``AVCSClient`` contract to the active
``FastVLAInferenceEngine`` + fail-closed ``CapabilityKernel`` + pure-RGB
capture/motor path, with zero DOM, a11y tree, OCR, or cloud LLM calls.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import time
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from avcs.capture_adapter import BaseCaptureAdapter, InteractiveSyntheticCaptureAdapter
from avcs.control.capability import CapabilityKernel, GroundingEvidence
from avcs_sdk.errors import BackendActionError, ClientNotConnectedError, DispatchState, StaleTargetError
from avcs_sdk.models import (
    ActionKind,
    ActionRequest,
    ActionResult,
    ActionStatus,
    BoundingBox,
    NormalizedPoint,
    Observation,
    RiskLevel,
    Target,
    TargetProvenance,
    VerificationEvidence,
)
from forge.vision.cortex.motor.driver import VirtualCursorDriver


def _box_around_point(nx: float, ny: float, radius: float = 0.025) -> BoundingBox:
    """Create a normalized [0, 1] BoundingBox centered cleanly around (nx, ny)."""
    cx = min(max(float(nx), 0.0), 1.0)
    cy = min(max(float(ny), 0.0), 1.0)
    x0 = max(0.0, cx - radius)
    y0 = max(0.0, cy - radius)
    x1 = min(1.0, cx + radius)
    y1 = min(1.0, cy + radius)
    w = max(1e-4, x1 - x0)
    h = max(1e-4, y1 - y0)
    if x0 + w > 1.0:
        x0 = max(0.0, 1.0 - w)
    if y0 + h > 1.0:
        y0 = max(0.0, 1.0 - h)
    return BoundingBox(x=x0, y=y0, width=w, height=h)


def _grab_rgb_frame(capture: Any) -> np.ndarray:
    """Read an HxWx3 uint8 RGB frame from a BaseCaptureAdapter or callable."""
    if callable(capture) and not hasattr(capture, "grab"):
        frame = capture()
    elif hasattr(capture, "grab"):
        frame = capture.grab()
    else:
        raise RuntimeError("Capture source must provide grab() or be callable")
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


class VLAExecutionBackend:
    """AVCSBackend implementation backed by FastVLAInferenceEngine + CapabilityKernel."""

    def __init__(
        self,
        *,
        vla_engine: Optional[Any] = None,
        capture: Optional[BaseCaptureAdapter | Callable[[], np.ndarray]] = None,
        driver: Optional[Any] = None,
        granted_ops: Iterable[str] = (),
        allowed_queries: Optional[Sequence[str]] = None,
        min_peak_probability: float = 0.75,
        trusted_auth_tokens: Optional[set[str]] = None,
        session_id: str = "avcs_sdk_vla",
    ) -> None:
        self.vla_engine = vla_engine
        self.capture = capture
        self.driver = driver
        self.capability_kernel = CapabilityKernel(
            granted_ops=granted_ops,
            allowed_queries=allowed_queries,
            min_peak_probability=min_peak_probability,
        )
        self.trusted_auth_tokens = set(trusted_auth_tokens) if trusted_auth_tokens is not None else set()
        self.session_id = session_id

        self._connected = False
        self._owns_capture = False
        self._last_observation: Optional[Observation] = None
        self._last_frame: Optional[np.ndarray] = None
        self._last_target_evidence: dict[str, tuple[str, float]] = {}

    async def connect(self) -> None:
        if self._connected:
            return
        if self.capture is None:
            self.capture = InteractiveSyntheticCaptureAdapter().open()
            self._owns_capture = True
        if self.driver is None:
            self.driver = VirtualCursorDriver(failsafe=False)
        self._connected = True

    async def close(self) -> None:
        if not self._connected:
            return
        if self._owns_capture and self.capture is not None and hasattr(self.capture, "close"):
            try:
                self.capture.close()
            except Exception:
                pass
        self._connected = False
        self._last_observation = None
        self._last_frame = None
        self._last_target_evidence.clear()

    async def observe(self) -> Observation:
        if not self._connected or self.capture is None:
            raise ClientNotConnectedError("VLAExecutionBackend is not connected.")
        frame = await asyncio.to_thread(_grab_rgb_frame, self.capture)
        h, w = int(frame.shape[0]), int(frame.shape[1])
        digest = hashlib.blake2b(frame.tobytes(), digest_size=8).hexdigest()
        obs = Observation(
            observation_id=f"vla-obs-{time.time_ns()}",
            captured_at=time.time(),
            width=w,
            height=h,
            active_window=None,
            coordinate_space="normalized_virtual_desktop",
            frame_fingerprint=f"rgb-{w}x{h}-{digest}",
        )
        self._last_frame = frame
        self._last_observation = obs
        self._last_target_evidence.clear()
        return obs

    async def find_targets(self, description: str, observation: Observation) -> Sequence[Target]:
        if not self._connected:
            raise ClientNotConnectedError("VLAExecutionBackend is not connected.")
        if self._last_observation is None or observation.observation_id != self._last_observation.observation_id:
            raise StaleTargetError("Observation is not the current frame.")
        if self._last_frame is None:
            raise StaleTargetError("Captured RGB frame is no longer available.")
        if self.vla_engine is None or not bool(getattr(self.vla_engine, "checkpoint_loaded", False)):
            return []

        pred = await asyncio.to_thread(
            self.vla_engine.act,
            self._last_frame,
            description,
            observation.width,
            observation.height,
            self.session_id,
        )
        if not isinstance(pred, dict):
            return []

        norm_xy = pred.get("normalized_xy")
        if not isinstance(norm_xy, (list, tuple)) or len(norm_xy) < 2:
            return []
        try:
            nx, ny = float(norm_xy[0]), float(norm_xy[1])
            conf = float(pred.get("peak_probability", pred.get("confidence", 0.0)) or 0.0)
        except (TypeError, ValueError):
            return []
        if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(conf)):
            return []
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0 and 0.0 <= conf <= 1.0):
            return []

        target_id = f"vla-target-{time.time_ns()}"
        self._last_target_evidence[target_id] = (description, conf)
        return [
            Target(
                target_id=target_id,
                observation_id=observation.observation_id,
                label=description,
                bounds=_box_around_point(nx, ny),
                confidence=conf,
                provenance=TargetProvenance.VISION,
            )
        ]

    async def execute(self, request: ActionRequest) -> ActionResult:
        if not self._connected or self.driver is None:
            raise ClientNotConnectedError("VLAExecutionBackend is not connected.")

        op_map = {
            ActionKind.CLICK: "click",
            ActionKind.DOUBLE_CLICK: "double_click",
            ActionKind.TYPE_TEXT: "type_text",
            ActionKind.PRESS_KEY: "press_key",
            ActionKind.SCROLL: "scroll",
        }
        op_name = op_map.get(request.kind)
        if op_name is None:
            return ActionResult(
                action_id=request.action_id,
                status=ActionStatus.BLOCKED,
                duration_ms=0.0,
                error_code="UNSUPPORTED_ACTION",
                message=f"Unsupported action kind: {request.kind.value}",
                attempt_count=0,
            )

        if request.risk == RiskLevel.HIGH:
            if not request.authorization_ref or request.authorization_ref not in self.trusted_auth_tokens:
                return ActionResult(
                    action_id=request.action_id,
                    status=ActionStatus.BLOCKED,
                    duration_ms=0.0,
                    error_code="HIGH_RISK_UNAUTHORIZED",
                    message="High-risk action blocked without trusted authorization_ref.",
                    attempt_count=0,
                )

        point_norm: Optional[tuple[float, float]] = None
        query: Optional[str] = None
        peak_prob = 0.0
        if request.target is not None:
            center = request.target.bounds.center
            point_norm = (center.x, center.y)
            query = request.target.label
            target_evidence = self._last_target_evidence.get(request.target.target_id)
            if target_evidence is not None:
                _, cached_conf = target_evidence
                peak_prob = float(cached_conf)
            else:
                # A caller-created Target is not equivalent to model grounding.
                peak_prob = 0.0
        elif request.point is not None:
            point_norm = (request.point.x, request.point.y)
            query = request.metadata.get("query", "explicit_point")
            # Request metadata is caller-controlled and is not grounding evidence.
            # Explicit coordinates therefore fail closed unless backed by a target
            # produced from this backend's current-frame VLA inference.
            peak_prob = 0.0
        else:
            query = request.metadata.get("query", op_name)

        evidence = GroundingEvidence(
            candidate_point_norm=point_norm,
            peak_probability=peak_prob,
            authorized=False,
            active_query=query,
        )
        decision = self.capability_kernel.authorize(
            op=op_name,
            query=query,
            evidence=evidence,
            frame=self._last_frame,
        )
        if not decision.allowed:
            return ActionResult(
                action_id=request.action_id,
                status=ActionStatus.BLOCKED,
                duration_ms=0.0,
                error_code="CAPABILITY_DENIED",
                message=decision.reason,
                attempt_count=0,
            )

        started = time.perf_counter()
        try:
            await asyncio.to_thread(self._dispatch_to_driver, request, point_norm)
        except Exception as exc:
            raise BackendActionError(
                f"Motor driver raised exception: {exc}",
                dispatch_state=DispatchState.MAY_HAVE_DISPATCHED,
                error_code="DRIVER_EXECUTION_EXCEPTION",
            ) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if request.expected_postcondition:
            return ActionResult(
                action_id=request.action_id,
                status=ActionStatus.AMBIGUOUS,
                duration_ms=elapsed_ms,
                evidence=VerificationEvidence(
                    verified=False,
                    method="vla_capability_kernel_dispatch_only",
                    observed_at=time.time(),
                    details={"requested_postcondition": request.expected_postcondition},
                ),
                message="Dispatched under CapabilityKernel; semantic postcondition requires fresh observe().",
                attempt_count=1,
            )

        return ActionResult(
            action_id=request.action_id,
            # Driver completion proves dispatch only. Without a fresh observation
            # and an evaluated postcondition, the requested UI outcome is unknown.
            status=ActionStatus.AMBIGUOUS,
            duration_ms=elapsed_ms,
            evidence=VerificationEvidence(
                verified=False,
                method="vla_capability_kernel_dispatch_only",
                observed_at=time.time(),
                details={"op": op_name, "peak_probability": f"{peak_prob:.4f}"},
            ),
            message=f"Authorized and dispatched '{op_name}' ({decision.reason}); outcome not verified",
            attempt_count=1,
        )

    def _dispatch_to_driver(
        self,
        request: ActionRequest,
        point_norm: Optional[tuple[float, float]],
    ) -> None:
        if request.kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK):
            assert point_norm is not None
            if hasattr(self.driver, "move_to_normalized"):
                self.driver.move_to_normalized(point_norm[0], point_norm[1])
            if request.kind == ActionKind.CLICK:
                self.driver.click()
            else:
                self.driver.double_click()
        elif request.kind == ActionKind.TYPE_TEXT:
            self.driver.type_text(request.text or "")
        elif request.kind == ActionKind.PRESS_KEY:
            assert request.key is not None
            self.driver.press_key(request.key)
        elif request.kind == ActionKind.SCROLL:
            if hasattr(self.driver, "scroll"):
                self.driver.scroll(int(request.scroll_delta or 0))
            elif hasattr(self.driver, "key_history"):
                self.driver.key_history.append(f"scroll:{int(request.scroll_delta or 0)}")
            else:
                raise RuntimeError("Configured driver does not support scroll")
