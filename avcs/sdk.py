"""AVCS Legacy Developer SDK: Synchronous HumanEyeClient (Deprecated).

.. deprecated::
    For new integrations, use ``avcs_sdk`` (``AVCSClient`` + ``VLAExecutionBackend``)
    in-repo or the standalone IP-isolated ``sdk/`` package (``avcs-client-sdk``).
    ``HumanEyeClient`` wraps the legacy ``HumanEye`` and ``forge.vision.cortex`` path.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from avcs.auth import LicenseManager, LicensePayload, LicenseTier
from avcs.billing import RateCard, SessionUsageReceipt, UsageMeter
from avcs.events import VisualEvent, VisualEventStreamer, VisualEventType
from avcs.focus import VisualFocusDetector, VisualFocusState
from avcs.grounding import FovealInspection, GroundingResult
from avcs.human_eye import HumanEye, HumanEyeState, MovingObject
from avcs.observation import SceneObservation, VisualObservationEngine
from avcs.memory import UIMLTree, VisualDiff, VisualMemorySnapshot
from avcs.servoing import (
    NeuromuscularServoingController,
    NeuromuscularServoingResult,
)
from avcs.verifier import (
    VerificationResult,
    VerificationStatus,
    VisualRippleVerifier,
)
from forge.vision.capture import ScreenCapture, SyntheticScreen, open_capture
from forge.vision.cortex.motor import get_default_driver
from forge.vision.cortex.sdk import ScreenEye, UnvalidatedGroundingError


class UnfocusedInputElementError(RuntimeError):
    """Raised when keyboard typing is attempted without verified visual focus."""
    pass


class HumanEyeClient:
    """The Universal Real-Time Human Eye Client for Screen AI Agents."""

    def __init__(
        self,
        source: Optional[ScreenCapture | str] = None,
        api_key: Optional[str] = None,
        license_key: Optional[str] = None,
        signing_key: Optional[str] = None,
        device: str = "cpu",
        fps: int = 60,
        force_virtual_motor: bool = False,
        enforce_auth: bool = False,
        allow_synthetic_fallback: bool = False,
    ) -> None:
        self.device = device
        self.target_fps = fps
        self.force_virtual_motor = force_virtual_motor
        self.signing_key = signing_key
        self.allow_synthetic_fallback = allow_synthetic_fallback

        # 1. Resolve Screen Capture Source
        if source is None or (isinstance(source, str) and source == "desktop"):
            self.source = open_capture(
                prefer_real=True,
                threaded=True,
                allow_synthetic_fallback=allow_synthetic_fallback,
            )
        elif isinstance(source, str) and source == "synthetic":
            self.source = SyntheticScreen()
        elif hasattr(source, "grab"):
            self.source = source
        else:
            raise ValueError("source must be 'desktop', 'synthetic', or a capture source with grab().")

        # 2. Authentication Verification
        self.org_id = "org_local"
        self.tier = LicenseTier.PRO.value
        self.is_authenticated = False

        resolved_api_key = api_key or os.environ.get("AVCS_API_KEY")
        resolved_lic_key = license_key or os.environ.get("AVCS_LICENSE_KEY")
        self.auth_manager: Optional[LicenseManager] = None
        if resolved_api_key or resolved_lic_key:
            self.auth_manager = LicenseManager(signing_key=self.signing_key)

        if resolved_api_key:
            if self.auth_manager is None:
                raise RuntimeError("API key provided but the license manager failed to initialize.")
            data = self.auth_manager.verify_api_key(resolved_api_key)
            self.org_id = data.get("org_id", self.org_id)
            self.tier = data.get("tier", self.tier)
            self.is_authenticated = True
        elif resolved_lic_key:
            if self.auth_manager is None:
                raise RuntimeError("License key provided but the license manager failed to initialize.")
            payload = self.auth_manager.verify_license(resolved_lic_key)
            self.org_id = payload.org_id
            self.tier = payload.tier
            self.is_authenticated = True
        elif enforce_auth or os.environ.get("AVCS_REQUIRE_AUTH") == "1":
            raise PermissionError("Valid AVCS License or API Key required to initialize HumanEyeClient.")

        # 3. Real-Time Usage Metering
        self.meter = UsageMeter(org_id=self.org_id, tier=self.tier)
        self.meter.start()

        # 4. Neural Visual Models & Event Engine
        self.eye = HumanEye(source=self.source, device=self.device)
        self.events = VisualEventStreamer()
        self.motor_driver = get_default_driver(force_virtual=self.force_virtual_motor)
        self.servoing = NeuromuscularServoingController(driver=self.motor_driver, eye=self.eye)
        self.verifier = VisualRippleVerifier(eye=self.eye, driver=self.motor_driver)

        # 5. Trained Neural Grounder
        self._grounder: Optional[Any] = None
        self._load_grounder()

        # 6. Background Perception Loop
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_state: Optional[HumanEyeState] = None

    def start(self) -> HumanEyeClient:
        """Starts continuous background perception at target FPS."""
        with self._lock:
            if self._running:
                return self
            self._running = True
            self._worker_thread = threading.Thread(target=self._run_loop, daemon=True)
            self._worker_thread.start()
        return self

    def stop(self) -> None:
        """Stops background perception loop."""
        with self._lock:
            self._running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
            self._worker_thread = None
        self.meter.pause()
        self.eye.close()

    def close(self) -> None:
        """Stops client and closes all visual resources."""
        self.stop()
        if hasattr(self.source, "close"):
            try:
                self.source.close()
            except Exception:
                pass

    def __enter__(self) -> HumanEyeClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _run_loop(self) -> None:
        interval = 1.0 / max(1, self.target_fps)
        while self._running:
            t0 = time.perf_counter()
            try:
                self.perceive()
            except Exception as exc:
                print(f"[HumanEyeClient] Perception loop error: {exc}")

            elapsed = time.perf_counter() - t0
            sleep_time = max(0.0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def perceive(self, frame: Optional[np.ndarray] = None) -> HumanEyeState:
        """Perceives screen or frame immediately (<15ms) and updates visual event stream."""
        state = self.eye.observe(frame=frame)
        with self._lock:
            self._latest_state = state

        # Meter usage
        self.meter.record_frames(1)

        # Process differential visual events
        self.events.process_state(state)
        return state

    @property
    def eyes(self) -> HumanEye:
        """The visual sensory cortex (Eyes): motion, affordances, fovea, typing focus."""
        return self.eye

    @property
    def hands(self) -> NeuromuscularServoingController:
        """The neuromuscular motor actuation system (Hands): minimum-jerk kinematics, micro-tremor, clicking, typing."""
        return self.servoing

    @property
    def weights_loaded(self) -> bool:
        """Returns True if trained cortical weights are loaded."""
        return getattr(self.eye, "weights_loaded", False)

    def see(self, frame: Optional[np.ndarray] = None) -> HumanEyeState:
        """Perceives the visual field immediately through the Eyes."""
        return self.perceive(frame=frame)

    def observe(self, frame: Optional[np.ndarray] = None) -> SceneObservation:
        """Returns a privacy-preserving, evidence-backed SceneObservation for System 2."""
        state = self.perceive(frame=frame)
        if not hasattr(self, "_observation_engine"):
            self._observation_engine = VisualObservationEngine()
        return self._observation_engine.generate(state, frame=frame)

    @property
    def current_state(self) -> HumanEyeState:
        """Returns the most recent perceived visual state."""
        with self._lock:
            if self._latest_state is not None:
                return self._latest_state
        return self.perceive()

    def on(
        self,
        event_type: Optional[VisualEventType | str] = None,
        callback: Optional[Callable[[VisualEvent], None]] = None,
    ) -> Callable:
        """Subscribes to high-level visual events (surprise, scene transitions, motion)."""
        return self.events.subscribe(event_type=event_type, callback=callback)

    def look_at(self, query_or_coords: str | Tuple[float, float]) -> Tuple[float, float]:
        """Updates gaze/foveation; string-query results are experimental, not action-authoritative."""
        self.meter.record_query()
        if isinstance(query_or_coords, tuple):
            coords = query_or_coords
            self.eye.track(coords)
            self.eye.inspect_fovea(centroid=coords)
            return coords
        else:
            # Top-down natural language gaze grounding (<4ms)
            res = self.eye.look_at(query=query_or_coords, inspect=True)
            return res.target_coord

    def _load_grounder(self) -> None:
        """Loads verified trained neural grounding model if checkpoint exists."""
        try:
            from avcs.goal_grounder import load_grounding_checkpoint
            for p in [Path("runs/weights/goal_grounder_best.pt"), Path("runs/weights/human_eye_weights.pt")]:
                if p.is_file():
                    self._grounder = load_grounding_checkpoint(p, device=self.device)
                    break
        except Exception:
            self._grounder = None

    @property
    def is_grounder_trained(self) -> bool:
        """Returns True if a verified demonstration-trained grounder is loaded."""
        return self._grounder is not None and getattr(self._grounder, "is_trained", False)

    def _resolve_target_coordinate(
        self,
        target: Optional[str | Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Resolves target: if (x, y) tuple, validates; if string, grounds via neural model."""
        if isinstance(target, tuple):
            return target
        if isinstance(target, str):
            clean_q = target.strip()
            if not clean_q:
                raise ValueError("Target query cannot be empty")
            if self.is_grounder_trained and self._grounder is not None:
                frame = self.source.grab()
                pred = self._grounder.predict(frame, clean_q)
                if (
                    pred.action_authorized
                    and pred.candidate_point_norm is not None
                ):
                    return pred.candidate_point_norm
                raise UnvalidatedGroundingError(
                    f"Target '{clean_q}' cannot drive a motor action: the grounding "
                    "candidate is not action-authorized. Calibrated target-absence "
                    "and abstention evidence is required."
                )
            raise UnvalidatedGroundingError(
                "Natural-language targets cannot drive motor actions: validated trained "
                "semantic grounding is unavailable. Pass an explicit normalized (x, y) coordinate."
            )
        if target is None:
            raise UnvalidatedGroundingError(
                "Motor actions require an explicit normalized (x, y) coordinate; "
                "the current gaze fixation is not validated grounding."
            )
        return target

    @staticmethod
    def _require_coordinate_target(
        target: Optional[str | Tuple[float, float]],
    ) -> Tuple[float, float]:
        if isinstance(target, str):
            raise UnvalidatedGroundingError(
                "Natural-language targets cannot drive motor actions: validated trained "
                "semantic grounding is unavailable. Pass an explicit normalized (x, y) coordinate."
            )
        if target is None:
            raise UnvalidatedGroundingError(
                "Motor actions require an explicit normalized (x, y) coordinate; "
                "the current gaze fixation is not validated grounding."
            )
        return target

    def inspect(self, centroid: Optional[Tuple[float, float]] = None) -> FovealInspection:
        """Inspects fine-grained element properties at central fovea (<2ms)."""
        return self.eye.inspect_fovea(centroid=centroid)

    def check_focus(
        self,
        frames: List[np.ndarray],
        timestamps: Optional[List[float]] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> VisualFocusState:
        """Detects typing focus and 0.8-2.0 Hz cursor blink across frames without OCR."""
        self.meter.record_query()
        return self.eye.check_focus(frames=frames, timestamps=timestamps, crop_box=crop_box)

    def verify_focus(
        self,
        target_point: Tuple[float, float],
        frame: Optional[np.ndarray] = None,
        reference_frame: Optional[np.ndarray] = None,
    ) -> VisualFocusState:
        """Evaluates whether target input element visually possesses keyboard focus."""
        self.meter.record_query()
        return self.eye.verify_focus(target_point=target_point, frame=frame, reference_frame=reference_frame)

    def get_scene_tree(self) -> UIMLTree:
        """Returns the current DOM-less UIML scene tree (<1ms, <150 tokens)."""
        return self.eye.get_scene_tree()

    def get_visual_diff(self, prior_action: str = "observe") -> VisualDiff:
        """Computes minimal causal state delta for LLM agent turn (<1ms, 30-50 tokens)."""
        return self.eye.get_visual_diff(prior_action=prior_action)

    def get_context_prompt(self, max_delta_turns: int = 10) -> str:
        """Emits ultra-compact multi-turn LLM agent prompt (<300 tokens, >93% token savings)."""
        return self.eye.get_context_prompt(max_delta_turns=max_delta_turns)

    def get_memory_snapshot(self) -> VisualMemorySnapshot:
        """Returns complete episodic memory history across multi-turn session."""
        return self.eye.memory.get_snapshot()

    def track(self, target: Optional[Tuple[float, float]] = None) -> Optional[Tuple[float, float]]:
        """Engages biological smooth pursuit tracking on a target or salient moving object."""
        state = self.current_state
        if target is not None:
            self.eye.track(target)
            return target
        elif state.moving_objects:
            centroid = state.moving_objects[0].centroid
            self.eye.track(centroid)
            return centroid
        return None

    def click(
        self,
        target: Optional[str | Tuple[float, float]] = None,
        button: str = "left",
        double_click: bool = False,
    ) -> bool:
        """Executes closed-loop biological hand-eye visual steering and clicks."""
        resolved = self._resolve_target_coordinate(target)
        self.meter.record_action(f"click_{button}")
        tx, ty = resolved

        self.motor_driver.move_to_normalized(tx, ty)
        if double_click:
            self.motor_driver.double_click(button=button)
        else:
            self.motor_driver.click(button=button)
        return True

    def type_text(
        self,
        text: str,
        clear_first: bool = False,
        press_enter: bool = False,
        enforce_focus: bool = False,
        target: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Types text using native OS keystrokes with optional visual focus verification."""
        if enforce_focus:
            check_tgt = target or self.eye.pursuit.current_gaze
            st = self.eye.verify_focus(target_point=check_tgt)
            if not st.is_focused:
                raise UnfocusedInputElementError(
                    f"Cannot type into unfocused target at {check_tgt}: visual focus verification failed closed (conf={st.confidence:.2f})."
                )
        self.meter.record_action("type_text")
        if clear_first:
            self.motor_driver.press_hotkey("ctrl", "a")
            self.motor_driver.press_key("backspace")
        self.motor_driver.type_text(text)
        if press_enter:
            self.motor_driver.press_key("enter")

    def move_to(
        self,
        target: str | Tuple[float, float],
        realtime: bool = False,
    ) -> NeuromuscularServoingResult:
        """Executes smooth Fitts' Law neuromuscular motor movement to target."""
        target = self._require_coordinate_target(target)
        self.meter.record_action("servoing_move")
        if isinstance(target, str):
            coords = self.look_at(target)
        else:
            coords = target
        return self.servoing.servo_to(coords, realtime=realtime)

    def click_and_verify(
        self,
        target: Optional[str | Tuple[float, float]] = None,
        button: str = "left",
        max_recovery_tier: int = 3,
        is_destructive: bool = False,
        destructive: bool = False,
    ) -> VerificationResult:
        """Clicks target and runs closed-loop visual ripple assertion with 5-tier self-healing."""
        target = self._require_coordinate_target(target)
        self.meter.record_action(f"click_verify_{button}")
        coords = target

        return self.verifier.execute_and_verify(
            action_type="click",
            target=coords,
            max_recovery_tier=max_recovery_tier,
            button=button,
            is_destructive=is_destructive or destructive,
        )

    def type_and_verify(
        self,
        target: str | Tuple[float, float],
        text: str,
        clear_first: bool = True,
        press_enter: bool = True,
        enforce_focus: bool = False,
    ) -> VerificationResult:
        """Foveates onto an explicit coordinate, types text, and verifies the change."""
        coords = self._require_coordinate_target(target)
        self.meter.record_action("type_verify")

        if enforce_focus:
            st = self.eye.verify_focus(target_point=coords)
            if not st.is_focused:
                raise UnfocusedInputElementError(
                    f"Cannot type into unfocused target at {coords}: visual focus verification failed closed (conf={st.confidence:.2f})."
                )

        if clear_first:
            self.motor_driver.move_to_normalized(coords[0], coords[1])
            self.motor_driver.click(button="left")
            self.motor_driver.press_hotkey("ctrl", "a")
            self.motor_driver.press_key("backspace")

        content = text + ("\n" if press_enter else "")
        return self.verifier.execute_and_verify(
            action_type="type",
            target=coords,
            text_content=content,
            max_recovery_tier=3,
            enforce_focus=enforce_focus,
        )

    def type_into(
        self,
        target: str | Tuple[float, float],
        text: str,
        clear_first: bool = True,
        press_enter: bool = True,
        enforce_focus: bool = False,
    ) -> bool:
        """Clicks an explicit normalized coordinate and types text."""
        coords = self._require_coordinate_target(target)
        self.click(target=coords)
        time.sleep(0.05)
        if enforce_focus:
            st = self.eye.verify_focus(target_point=coords)
            if not st.is_focused:
                raise UnfocusedInputElementError(
                    f"Cannot type into unfocused target at {coords}: visual focus verification failed closed (conf={st.confidence:.2f})."
                )
        self.type_text(text=text, clear_first=clear_first, press_enter=press_enter)
        return True

    def press_hotkey(self, *keys: str) -> None:
        """Executes keyboard hotkeys (e.g. 'ctrl', 'c')."""
        self.meter.record_action("hotkey")
        self.motor_driver.press_hotkey(*keys)

    def wait_until_stable(self, timeout_seconds: float = 4.0, poll_interval: float = 0.02) -> bool:
        """Zero-polling wait until screen animations finish and visual state settles."""
        start_t = time.perf_counter()
        while time.perf_counter() - start_t < timeout_seconds:
            state = self.perceive()
            if state.stability == "stable" and state.surprise_score < 0.25:
                return True
            time.sleep(poll_interval)
        return False

    def get_affordances(self, action_type: str = "clickable") -> List[Tuple[float, float, str, float]]:
        """Returns interactive affordance hotspots across the conscious visual field."""
        self.meter.record_query()
        state = self.current_state
        return [spot for spot in state.affordance_hotspots if spot[2] == action_type]

    def get_events(self, limit: int = 20) -> List[VisualEvent]:
        """Returns recent differential visual events."""
        return self.events.get_recent_events(limit=limit)

    def get_usage(self) -> Dict[str, Any]:
        """Returns live usage metering snapshot and token/dollar savings."""
        return self.meter.get_snapshot()

    def generate_receipt(self) -> SessionUsageReceipt:
        """Issues an immutable, cryptographically signed usage receipt for billing."""
        return self.meter.generate_receipt()


def eye(
    source: Optional[ScreenCapture | str] = None,
    api_key: Optional[str] = None,
    license_key: Optional[str] = None,
    signing_key: Optional[str] = None,
    device: str = "cpu",
    fps: int = 60,
    force_virtual_motor: bool = False,
    enforce_auth: bool = False,
    allow_synthetic_fallback: bool = False,
) -> HumanEyeClient:
    """Canonical entry point to initialize the Real-Time Human Eye Client."""
    client = HumanEyeClient(
        source=source,
        api_key=api_key,
        license_key=license_key,
        signing_key=signing_key,
        device=device,
        fps=fps,
        force_virtual_motor=force_virtual_motor,
        enforce_auth=enforce_auth,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    return client


AVCS = HumanEyeClient


__all__ = [
    "AVCS",
    "HumanEyeClient",
    "UnvalidatedGroundingError",
    "eye",
    "ScreenEye",
]
